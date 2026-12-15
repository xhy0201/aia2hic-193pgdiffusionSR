#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
calibrate_scale_factor_vqgan.py  （新物理归一化版：AIA 48x48 → Hi-C 192x192）

标定接入 ResShift 的 VQGAN（VQModelTorch 带 codebook / VQModelTorchNoCodebook 连续版均可）的
隐空间缩放因子 diffusion.params.scale_factor。

为什么要标定
------------
扩散过程工作在 encode_first_stage() 的输出上：
    z_gt = encoder(gt) * scale_factor                          # gt: 192x192 HR
    z_lq = encoder(bicubic_x4(lq)) * scale_factor              # lq: 48x48 LR → 双三次 ×4 → 192x192
ResShift 的 _scale_input 假设隐变量方差≈1。VQGAN 在新归一化数据上微调过之后，
隐变量方差一定变了，必须重新标定。

与旧版的区别
-----------
旧版：逐图百分位 + np.clip + β=0.55，依赖 test_vqgan_baseline_sun.py。
新版：
  1. 归一化与 datapipe 新数据集完全一致（k·raw/t_exp+b → 全局 lo/hi，不 clip → asinh(β) → (y-mean)/std），
     全部参数直接读取 yaml 的 data.<section>.params（可选 stats_json 兜底），不再有单图百分位。
  2. 同时编码 HR（gt 路径）和 LR 双三次×4（lq 路径，与 encode_first_stage(up_sample=True) 一致）。
     推荐值默认取 HR 的 1/std（--basis hr），LR 路径的统计作为一致性体检一并报告。
  3. 本脚本自包含，不再依赖 test_vqgan_baseline_sun.py。

用法示例
--------
    python calibrate_scale_factor_vqgan.py \\
        --cfg_path configs/sun_aia2hic_phys.yaml \\
        --vae_ckpt vqgan_phys_out/vqgan_full_best.pth \\
        --outdir scale_factor_calib_phys \\
        --device cuda

    # --vae_ckpt 省略时读取 yaml 里的 autoencoder.ckpt_path
    # --hr_dir / --lr_dir 省略时读取 yaml 里 data.val.params（--section train 则读 data.train.params）

输出
----
    outdir/
      ├── per_image_latent_stats.csv       每张图 HR / LR↑ 两路 latent 的 mean/std
      ├── latent_hist_overall.png/.npy     HR 与 LR↑ 的 latent 分布（npy 为 HR 路径抽样）
      ├── scale_factor_calibration.txt     标定报告
      └── scale_factor_calibration.json    机器可读结果（含 recommended_scale_factor）
"""
import os
import sys
import csv
import json
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import util_common   # noqa: E402
from utils import util_net      # noqa: E402

FITS_EXTS = (".fits", ".fit", ".fts")
DEFAULT_BETA = 0.12


# ═════════════════════════════════════════════════════════════════════════════
# 1. FITS I/O
# ═════════════════════════════════════════════════════════════════════════════

def read_fits(path, with_header=False):
    """返回第一个含二维图像数据的 HDU（float64）；3D 数据取第 0 面。"""
    try:
        from astropy.io import fits
    except ImportError as e:
        raise ImportError("需要 astropy：pip install astropy") from e
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is None:
                continue
            data = np.asarray(hdu.data, dtype=np.float64)
            if data.ndim == 3:
                data = data[0]
            if data.ndim != 2:
                raise ValueError(f"不支持的 FITS 维度 {data.ndim}D: {path}")
            return (data, hdu.header.copy()) if with_header else data
    raise ValueError(f"FITS 中没有图像数据: {path}")


def list_fits(folder, recursive=False):
    p = Path(folder)
    if p.is_file():
        return [str(p)]
    if not p.is_dir():
        raise FileNotFoundError(f"路径不存在: {folder}")
    it = p.rglob("*") if recursive else p.glob("*")
    files = sorted(str(f) for f in it if f.suffix.lower() in FITS_EXTS)
    if not files:
        raise FileNotFoundError(f"目录中没有 FITS 文件: {folder}")
    return files


def find_partner(name, folder):
    """在 folder 中找与 name 同名（或同 stem 不同扩展名）的文件。"""
    cand = Path(folder) / name
    if cand.exists():
        return str(cand)
    stem = Path(name).stem
    for ext in FITS_EXTS:
        c = Path(folder) / (stem + ext)
        if c.exists():
            return str(c)
    raise FileNotFoundError(f"在 {folder} 中找不到与 {name} 配对的文件（要求 LR/HR 同名）")


# ═════════════════════════════════════════════════════════════════════════════
# 2. 曝光时间 + 物理归一化（与新数据集同一套公式，float64）
# ═════════════════════════════════════════════════════════════════════════════

class ExposureTable:
    """优先级：CSV 逐文件 > 手动常数 > （可选）FITS 头 EXPTIME。CSV 列：name,lr_exptime,hr_exptime。"""

    def __init__(self, lr_exptime=None, hr_exptime=None, csv_path=None, use_header=False):
        self.default = {"lr": lr_exptime, "hr": hr_exptime}
        self.use_header = bool(use_header)
        self.table = {}
        if csv_path:
            with open(csv_path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    name = row["name"].strip()
                    entry = {}
                    for which in ("lr", "hr"):
                        v = row.get(f"{which}_exptime", "")
                        if v is not None and str(v).strip() != "":
                            entry[which] = float(v)
                    self.table[name] = entry
                    self.table[Path(name).stem] = entry

    def get(self, name, which, header=None):
        entry = self.table.get(name) or self.table.get(Path(name).stem)
        if entry and which in entry:
            t = entry[which]
        elif self.default[which] is not None:
            t = float(self.default[which])
        elif self.use_header and header is not None and "EXPTIME" in header:
            t = float(header["EXPTIME"])
        else:
            raise ValueError(f"没有 {name} 的 {which} 曝光时间：请在 yaml 给 {which}_exptime / exptime_csv，"
                             f"或打开 use_header_exptime")
        if not (t > 0 and np.isfinite(t)):
            raise ValueError(f"{name} 的 {which} 曝光时间非法: {t}")
        return t


class PhysNorm:
    def __init__(self, lo, hi, beta=DEFAULT_BETA, net_mean=0.5, net_std=0.5):
        if not hi > lo:
            raise ValueError(f"需要 hi > lo，当前 lo={lo}, hi={hi}")
        if beta <= 0:
            raise ValueError("beta 必须 > 0")
        self.lo, self.hi, self.beta = float(lo), float(hi), float(beta)
        self.denom = float(np.arcsinh(1.0 / self.beta))
        self.net_mean, self.net_std = float(net_mean), float(net_std)

    def forward(self, x_raw, t_exp, k=1.0, b=0.0):
        """raw DN → 网络输入 y_net（float64；无任何截断）"""
        x_rate = k * (np.asarray(x_raw, np.float64) / float(t_exp)) + b
        x_s = (x_rate - self.lo) / (self.hi - self.lo)
        y = np.arcsinh(x_s / self.beta) / self.denom
        return (y - self.net_mean) / self.net_std


# ═════════════════════════════════════════════════════════════════════════════
# 3. 从 yaml / stats_json / 命令行解析归一化参数
# ═════════════════════════════════════════════════════════════════════════════

def _first(*vals, default=None):
    for v in vals:
        if v is not None:
            return v
    return default


def resolve_data_settings(args, cfg):
    """优先级：命令行 > yaml data.<section>.params > stats_json > 默认值。"""
    p = {}
    sec = cfg.get("data", {}).get(args.section, None)
    if sec is not None and sec.get("params", None) is not None:
        p = OmegaConf.to_container(sec.params, resolve=True)

    stats_path = _first(args.stats_json, p.get("stats_json"))
    st = {}
    if stats_path:
        with open(stats_path, "r", encoding="utf-8") as f:
            st = json.load(f)

    def g(key, cli=None, stat_key=None, default=None):
        return _first(cli, p.get(key), st.get(stat_key or key), default=default)

    s = dict(
        hr_dir=_first(args.hr_dir, p.get("hr_dir")),
        lr_dir=_first(args.lr_dir, p.get("lr_dir")),
        recursive=bool(p.get("recursive", False)),
        sf=int(g("sf", args.sf, default=4)),
        lo=g("lo", args.lo),
        hi=g("hi", args.hi),
        beta=float(_first(args.beta, p.get("asinh_beta"), p.get("beta"), st.get("beta"), default=DEFAULT_BETA)),
        net_mean=float(_first(p.get("mean"), st.get("net_mean"), default=0.5)),
        net_std=float(_first(p.get("std"), st.get("net_std"), default=0.5)),
        lr_k=float(g("lr_k", default=1.0)), lr_b=float(g("lr_b", default=0.0)),
        hr_k=float(g("hr_k", default=1.0)), hr_b=float(g("hr_b", default=0.0)),
        lr_exptime=g("lr_exptime"), hr_exptime=g("hr_exptime"),
        exptime_csv=g("exptime_csv"),
        use_header_exptime=bool(g("use_header_exptime", default=False)),
        length=p.get("length"),
        stats_json=stats_path,
    )
    if s["hr_dir"] is None or s["lr_dir"] is None:
        raise ValueError("缺少 hr_dir / lr_dir：请在 yaml 的 data.%s.params 里给出，或用 --hr_dir/--lr_dir 指定"
                         % args.section)
    if s["lo"] is None or s["hi"] is None:
        raise ValueError("缺少全局 lo/hi：请在 yaml 的 data.%s.params 里给出 lo/hi，或提供 stats_json"
                         "（--stats_json / yaml 里的 stats_json），或用 --lo/--hi 指定" % args.section)
    s["lo"], s["hi"] = float(s["lo"]), float(s["hi"])
    for key in ("lr_exptime", "hr_exptime"):
        if s[key] is not None:
            s[key] = float(s[key])
    return s


# ═════════════════════════════════════════════════════════════════════════════
# 4. 模型加载（与 sampler.build_model 中 autoencoder 部分一致）
# ═════════════════════════════════════════════════════════════════════════════

def load_vqgan_model(cfg, vae_ckpt, device):
    params = cfg.autoencoder.get("params", dict())
    autoencoder = util_common.get_obj_from_str(cfg.autoencoder.target)(**params)
    autoencoder.to(device)
    state = torch.load(vae_ckpt, map_location=device)
    if "state_dict" in state:
        state = state["state_dict"]
    util_net.reload_model(autoencoder, state)
    autoencoder.eval()
    has_codebook = hasattr(autoencoder, "quantize")
    n_embed = int(params.get("n_embed")) if (has_codebook and params.get("n_embed") is not None) else None
    return autoencoder, n_embed


# ═════════════════════════════════════════════════════════════════════════════
# 5. 在线统计
# ═════════════════════════════════════════════════════════════════════════════

class LatentAccumulator:
    """在线累积 latent 的总体与逐通道均值/方差（float64）。"""

    def __init__(self, n_ch=3):
        self.n = 0
        self.s = 0.0
        self.ss = 0.0
        self.ch_n = np.zeros(n_ch)
        self.ch_s = np.zeros(n_ch)
        self.ch_ss = np.zeros(n_ch)

    def update(self, z):                      # z: (1,C,H,W) numpy
        z = z.astype(np.float64)
        self.n += z.size
        self.s += z.sum()
        self.ss += (z ** 2).sum()
        for c in range(z.shape[1]):
            zc = z[:, c]
            self.ch_n[c] += zc.size
            self.ch_s[c] += zc.sum()
            self.ch_ss[c] += (zc ** 2).sum()

    def finalize(self):
        if self.n == 0:
            return None
        mean = self.s / self.n
        std = float(np.sqrt(max(self.ss / self.n - mean ** 2, 1e-12)))
        ch_mean = self.ch_s / np.maximum(self.ch_n, 1)
        ch_std = np.sqrt(np.maximum(self.ch_ss / np.maximum(self.ch_n, 1) - ch_mean ** 2, 1e-12))
        return dict(latent_mean=float(mean), latent_std=std,
                    recommended_scale_factor=1.0 / std,
                    channel_mean=[float(v) for v in ch_mean],
                    channel_std=[float(v) for v in ch_std],
                    n_elements=int(self.n))


def try_read_configured_scale_factor(cfg):
    for label, getter in [
        ("diffusion.params.scale_factor", lambda c: c.get("diffusion", {}).get("params", {}).get("scale_factor")),
        ("autoencoder.params.scale_factor", lambda c: c.get("autoencoder", {}).get("params", {}).get("scale_factor")),
        ("autoencoder.scale_factor", lambda c: c.get("autoencoder", {}).get("scale_factor")),
        ("model.params.scale_factor", lambda c: c.get("model", {}).get("params", {}).get("scale_factor")),
        ("scale_factor", lambda c: c.get("scale_factor")),
    ]:
        try:
            val = getter(cfg)
        except Exception:
            val = None
        if val is not None:
            return float(val), label
    return None, None


# ═════════════════════════════════════════════════════════════════════════════
# 6. 报告 / 图
# ═════════════════════════════════════════════════════════════════════════════

def save_histogram(z_hr, z_lr, out_path):
    fig, ax = plt.subplots(figsize=(8, 4))
    pool = [z for z in (z_hr, z_lr) if z is not None and z.size]
    allv = np.concatenate(pool)
    lo, hi = np.percentile(allv, [0.05, 99.95])
    bins = np.linspace(lo, hi, 120)
    if z_hr is not None and z_hr.size:
        ax.hist(z_hr, bins=bins, alpha=0.55, density=True, label="HR (gt path)", color="steelblue")
    if z_lr is not None and z_lr.size:
        ax.hist(z_lr, bins=bins, alpha=0.55, density=True, label="LR bicubic x4 (lq path)", color="darkorange")
    ax.axvline(0, color="k", linewidth=0.8, linestyle="--")
    ax.set_xlabel("latent value (before scale_factor)")
    ax.set_ylabel("density")
    ax.set_title("Latent distribution (range = P0.05..P99.95)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_report(res, basis, configured_sf, configured_src, has_codebook, cfg_path,
                 vae_ckpt, data_info, out_path):
    L = []
    L.append("=" * 64)
    L.append("VQGAN 隐空间缩放因子（scale_factor）标定报告（新物理归一化）")
    L.append("=" * 64)
    L.append(f"配置文件: {cfg_path}")
    L.append(f"VQGAN 权重: {vae_ckpt}")
    L.append(f"是否含 codebook: {'是（VQModelTorch）' if has_codebook else '否（连续版 VQModelTorchNoCodebook）'}")
    L.append(f"数据: hr_dir={data_info['hr_dir']}  lr_dir={data_info['lr_dir']}  图像数={data_info['n_images']}")
    L.append(f"归一化: lo={data_info['lo']:.6g}  hi={data_info['hi']:.6g}  beta={data_info['beta']}  "
             f"net_mean/std={data_info['net_mean']}/{data_info['net_std']}")
    L.append(f"       lr_k={data_info['lr_k']}  lr_b={data_info['lr_b']}  hr_k={data_info['hr_k']}  hr_b={data_info['hr_b']}")
    L.append(f"网络输入(HR) 范围 [{data_info['hr_min']:.3f}, {data_info['hr_max']:.3f}]，>1 占比 {data_info['hr_gt1'] * 100:.4f}%")
    L.append(f"网络输入(LR) 范围 [{data_info['lr_min']:.3f}, {data_info['lr_max']:.3f}]，>1 占比 {data_info['lr_gt1'] * 100:.4f}%")
    L.append("")

    for tag, key in (("HR  路径 (encode gt)", "hr"), ("LR↑ 路径 (encode bicubic_x4(lq))", "lr_up")):
        r = res.get(key)
        if r is None:
            continue
        L.append(f"[{tag}]  元素数 {r['n_elements']}")
        L.append(f"    mean = {r['latent_mean']:.6f}    std = {r['latent_std']:.6f}    1/std = {r['recommended_scale_factor']:.6f}")
        L.append("    逐通道 std: " + ", ".join(f"{v:.4f}" for v in r["channel_std"])
                 + "    逐通道 mean: " + ", ".join(f"{v:.4f}" for v in r["channel_mean"]))
    L.append("")

    rec = res["recommended"]
    L.append(f"推荐 scale_factor（基准 = {basis}）: {rec:.6f}")
    if res.get("hr") and res.get("lr_up"):
        ratio = res["lr_up"]["latent_std"] / res["hr"]["latent_std"]
        L.append(f"LR↑ std / HR std = {ratio:.4f}")
        if 0.8 <= ratio <= 1.25:
            L.append("  → 两条路径方差接近，条件端与目标端共用同一个 scale_factor 合理。")
        else:
            L.append("  ⚠ 两条路径方差相差超过 ±25%：LR 双三次上采样图的 latent 与 HR 的 latent 尺度不一致。")
            L.append("    检查 lr_k/lr_b 标定、LR/HR 曝光时间，以及 VQGAN 微调时是否混入了 LR↑ 样本。")
    if abs(res["hr"]["latent_mean"]) > 0.5 * res["hr"]["latent_std"] if res.get("hr") else False:
        L.append("  ⚠ HR latent 均值偏离 0 较多（|mean| > 0.5·std）；scale_factor 只缩放不平移，")
        L.append("    若均值很大，ResShift 的噪声调度与信号会有系统性偏差，建议检查 VQGAN 微调是否正常。")
    L.append("")

    if configured_sf is not None:
        ratio = rec / configured_sf
        L.append(f"当前配置的 scale_factor: {configured_sf:.6f}  (读取自 {configured_src})")
        L.append(f"推荐值 / 配置值 = {ratio:.4f}")
        if 0.8 <= ratio <= 1.25:
            L.append("结论: 差异不大（±25% 以内），当前 scale_factor 可继续使用。")
        else:
            L.append("结论: 差异较大，请把 yaml 中 diffusion.params.scale_factor 改为")
            L.append(f"      {rec:.6f}")
    else:
        L.append("未能从 yaml 读到当前 scale_factor，请直接采用推荐值:")
        L.append(f"      diffusion.params.scale_factor: {rec:.6f}")
    L.append("=" * 64)

    text = "\n".join(L)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)


# ═════════════════════════════════════════════════════════════════════════════
# 7. main
# ═════════════════════════════════════════════════════════════════════════════

def get_args():
    ap = argparse.ArgumentParser(description="标定 VQGAN 接入 ResShift 的 scale_factor（新物理归一化，AIA 48→Hi-C 192）")
    ap.add_argument("--cfg_path", type=str, required=True, help="扩散训练 yaml，例如 configs/sun_aia2hic_phys.yaml")
    ap.add_argument("--vae_ckpt", type=str, default=None, help="VQGAN 权重；省略则用 yaml 的 autoencoder.ckpt_path")
    ap.add_argument("--section", type=str, default="val", choices=["val", "train"],
                    help="读取 yaml 的 data.<section>.params（默认 val，标定应使用验证集）")
    ap.add_argument("--hr_dir", type=str, default=None, help="覆盖 yaml 里的 hr_dir")
    ap.add_argument("--lr_dir", type=str, default=None, help="覆盖 yaml 里的 lr_dir")
    ap.add_argument("--stats_json", type=str, default=None, help="norm_stats.json（yaml 里没写 lo/hi 时兜底）")
    ap.add_argument("--lo", type=float, default=None, help="覆盖全局 lo（DN/s）")
    ap.add_argument("--hi", type=float, default=None, help="覆盖全局 hi（DN/s）")
    ap.add_argument("--beta", type=float, default=None, help="覆盖 asinh β（默认 yaml / 0.12）")
    ap.add_argument("--sf", type=int, default=None, help="超分倍数（默认 yaml / 4）")
    ap.add_argument("--basis", type=str, default="hr", choices=["hr", "lr_up", "both"],
                    help="推荐 scale_factor 的基准：hr（默认，=1/std(z_gt)）、lr_up、both（两路合并统计）")
    ap.add_argument("--max_images", type=int, default=None, help="最多处理多少对（调试用）")
    ap.add_argument("--hist_cap", type=int, default=2_000_000, help="直方图/npy 最多保留多少个 latent 元素")
    ap.add_argument("--configured_scale_factor", type=float, default=None,
                    help="手动指定当前 scale_factor 用于对比；默认从 yaml 读取")
    ap.add_argument("--update_stats_json", action="store_true",
                    help="把推荐值写回 stats_json 的 latent_scale_factor 字段（需要有 stats_json）")
    ap.add_argument("--outdir", type=str, default="./scale_factor_calib_phys")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


@torch.no_grad()
def main():
    args = get_args()
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    cfg = OmegaConf.load(args.cfg_path)
    s = resolve_data_settings(args, cfg)
    vae_ckpt = args.vae_ckpt or cfg.autoencoder.get("ckpt_path", None)
    if not vae_ckpt:
        raise ValueError("未指定 --vae_ckpt，且 yaml 的 autoencoder.ckpt_path 为空")

    norm = PhysNorm(s["lo"], s["hi"], s["beta"], s["net_mean"], s["net_std"])
    exp = ExposureTable(s["lr_exptime"], s["hr_exptime"], s["exptime_csv"], s["use_header_exptime"])
    sf = s["sf"]
    fill = (0.0 - norm.net_mean) / norm.net_std     # 坏像素 → y=0 对应的网络值

    hr_files = list_fits(s["hr_dir"], s["recursive"])
    if s["length"] is not None:
        hr_files = hr_files[:int(s["length"])]
    if args.max_images is not None:
        hr_files = hr_files[:args.max_images]
    print(f"共 {len(hr_files)} 对 HR/LR；sf={sf}；lo={s['lo']:.6g}, hi={s['hi']:.6g}, beta={s['beta']}")

    print(f"加载 VQGAN: ckpt={vae_ckpt}, device={args.device}")
    model, n_embed = load_vqgan_model(cfg, vae_ckpt, args.device)
    has_codebook = n_embed is not None
    print(f"该权重{'含' if has_codebook else '不含'} codebook")

    acc = {"hr": LatentAccumulator(), "lr_up": LatentAccumulator(), "both": LatentAccumulator()}
    rows, hist_hr, hist_lr = [], [], []
    mm = dict(hr_min=np.inf, hr_max=-np.inf, lr_min=np.inf, lr_max=-np.inf)
    gt1 = dict(hr=0, lr=0)
    npx = dict(hr=0, lr=0)
    cap_per_img = max(64, args.hist_cap // max(len(hr_files), 1))

    for i, hp in enumerate(hr_files):
        name = Path(hp).name
        hr_raw, hr_hdr = read_fits(hp, with_header=True)
        lr_raw, lr_hdr = read_fits(find_partner(name, s["lr_dir"]), with_header=True)
        if hr_raw.shape[0] != lr_raw.shape[0] * sf or hr_raw.shape[1] != lr_raw.shape[1] * sf:
            raise ValueError(f"{name}: HR {hr_raw.shape} 不是 LR {lr_raw.shape} 的 {sf} 倍")

        y_hr = norm.forward(hr_raw, exp.get(name, "hr", hr_hdr), s["hr_k"], s["hr_b"])
        y_lr = norm.forward(lr_raw, exp.get(name, "lr", lr_hdr), s["lr_k"], s["lr_b"])
        y_hr[~np.isfinite(y_hr)] = fill
        y_lr[~np.isfinite(y_lr)] = fill

        mm["hr_min"], mm["hr_max"] = min(mm["hr_min"], y_hr.min()), max(mm["hr_max"], y_hr.max())
        mm["lr_min"], mm["lr_max"] = min(mm["lr_min"], y_lr.min()), max(mm["lr_max"], y_lr.max())
        gt1["hr"] += int((y_hr > 1).sum()); npx["hr"] += y_hr.size
        gt1["lr"] += int((y_lr > 1).sum()); npx["lr"] += y_lr.size

        # gt 路径：直接编码 HR
        x_hr = torch.from_numpy(y_hr.astype(np.float32))[None, None].repeat(1, 3, 1, 1).to(args.device)
        # lq 路径：与 encode_first_stage(up_sample=True) 一致 —— 双三次 ×sf（不 clamp），再编码
        x_lr = torch.from_numpy(y_lr.astype(np.float32))[None, None].repeat(1, 3, 1, 1).to(args.device)
        x_lr_up = F.interpolate(x_lr, scale_factor=sf, mode="bicubic")

        z_hr = model.encode(x_hr).float().cpu().numpy()
        z_lr = model.encode(x_lr_up).float().cpu().numpy()

        acc["hr"].update(z_hr)
        acc["lr_up"].update(z_lr)
        acc["both"].update(z_hr)
        acc["both"].update(z_lr)

        rows.append(dict(file=name,
                         hr_mean=float(z_hr.mean()), hr_std=float(z_hr.std()),
                         lrup_mean=float(z_lr.mean()), lrup_std=float(z_lr.std()),
                         n_elements_each=int(z_hr.size)))
        for z, store in ((z_hr, hist_hr), (z_lr, hist_lr)):
            flat = z.ravel()
            if flat.size > cap_per_img:
                flat = rng.choice(flat, cap_per_img, replace=False)
            store.append(flat.astype(np.float32))

        if (i + 1) % 50 == 0 or i + 1 == len(hr_files):
            print(f"  已处理 {i + 1}/{len(hr_files)}   "
                  f"HR std={acc['hr'].finalize()['latent_std']:.4f}   "
                  f"LR↑ std={acc['lr_up'].finalize()['latent_std']:.4f}")

    # 逐图 CSV
    csv_path = os.path.join(args.outdir, "per_image_latent_stats.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n逐图隐变量统计: {csv_path}")

    # 直方图
    all_hr, all_lr = np.concatenate(hist_hr), np.concatenate(hist_lr)
    hist_path = os.path.join(args.outdir, "latent_hist_overall.png")
    save_histogram(all_hr, all_lr, hist_path)
    np.save(os.path.join(args.outdir, "latent_hist_overall.npy"), all_hr)
    print(f"整体隐变量分布图: {hist_path}")

    # 汇总
    res = {"hr": acc["hr"].finalize(), "lr_up": acc["lr_up"].finalize(), "both": acc["both"].finalize()}
    key = {"hr": "hr", "lr_up": "lr_up", "both": "both"}[args.basis]
    res["recommended"] = res[key]["recommended_scale_factor"]

    data_info = dict(
        hr_dir=s["hr_dir"], lr_dir=s["lr_dir"], n_images=len(hr_files),
        lo=s["lo"], hi=s["hi"], beta=s["beta"], net_mean=s["net_mean"], net_std=s["net_std"],
        lr_k=s["lr_k"], lr_b=s["lr_b"], hr_k=s["hr_k"], hr_b=s["hr_b"],
        hr_min=float(mm["hr_min"]), hr_max=float(mm["hr_max"]),
        lr_min=float(mm["lr_min"]), lr_max=float(mm["lr_max"]),
        hr_gt1=gt1["hr"] / max(npx["hr"], 1), lr_gt1=gt1["lr"] / max(npx["lr"], 1),
    )

    configured_sf, configured_src = args.configured_scale_factor, None
    if configured_sf is None:
        configured_sf, configured_src = try_read_configured_scale_factor(cfg)
    else:
        configured_src = "命令行 --configured_scale_factor"

    write_report(res, args.basis, configured_sf, configured_src, has_codebook,
                 args.cfg_path, vae_ckpt, data_info,
                 os.path.join(args.outdir, "scale_factor_calibration.txt"))

    with open(os.path.join(args.outdir, "scale_factor_calibration.json"), "w", encoding="utf-8") as f:
        json.dump(dict(basis=args.basis, recommended_scale_factor=res["recommended"],
                       hr=res["hr"], lr_up=res["lr_up"], both=res["both"],
                       configured_scale_factor=configured_sf, vae_ckpt=str(vae_ckpt),
                       data=data_info), f, indent=2, ensure_ascii=False)

    if args.update_stats_json:
        if not s["stats_json"]:
            print("[警告] 没有 stats_json，跳过 --update_stats_json")
        else:
            with open(s["stats_json"], "r", encoding="utf-8") as f:
                st = json.load(f)
            st["latent_scale_factor"] = float(res["recommended"])
            with open(s["stats_json"], "w", encoding="utf-8") as f:
                json.dump(st, f, indent=2, ensure_ascii=False)
            print(f"已把 latent_scale_factor 写回 {s['stats_json']}")

    print(f"\n>>> diffusion.params.scale_factor: {res['recommended']:.6f}")


if __name__ == "__main__":
    main()
