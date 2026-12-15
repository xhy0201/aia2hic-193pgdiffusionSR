#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""
ResShift 推理脚本（2024 数据专用版，含 AIA 灵敏度衰减修正）—— AIA 0.6" → Hi-C 0.15"（×4），物理归一化、全程不截断。

所有参数来自训练 yaml（configs/sun_aia2hic_phys.yaml）：
  - 归一化：data.train.params（lo/hi/asinh_beta/mean/std/lr_k/lr_b/hr_k/hr_b/曝光），与训练完全同一份
  - 推理：yaml 顶层 inference 块（patch_size/stride/window_floor/batch_size/steps/seed/noise_repeat/use_amp/out_unit）
命令行只有：-i 输入、-o 输出目录、--ckpt_path 扩散权重、--cfg_path yaml、--vqgan_ckpt（可选覆盖）。

归一化链路（与 FITSPairedDataSRPhys 一致，float64，无任何 clip）
  正向：raw → k·(raw/t_exp)+b → (x-lo)/(hi-lo) → asinh(x_s/β)/asinh(1/β) → (y-mean)/std
  逆向：y_net → y·std+mean → sinh(y·asinh(1/β))·β → ·(hi-lo)+lo  = 共享标度（AIA 标度）DN/s
        out_unit=hic_dn_per_s：再 (x-hr_b)/hr_k → Hi-C 原生 DN/s
        out_unit=dn：再 ·hr_exptime → Hi-C 原始 DN

衰减修正（相对训练期 2012-07-11 的灵敏度）
  s(t) = F_TRAIN / D(t)，其中 D(t) 为推理帧的 AIA 193 Å 衰减因子（aiapy），F_TRAIN 为训练集 D(t) 中位数（写死在 yaml）
  作用在 DN/s 上、k/lo/hi/β 之前：  rate = (raw / t_exp) · s(t)
  这样 2024 年的帧被拉回到训练期的灵敏度标度，冻结的 lo/hi/β/k 才仍然适用。
  inference.degradation.restore_on_output=true 时，输出共享标度再 ÷ s(t)，还原为"2024 当时灵敏度"的标度。

不截断说明
  - 输入：不 clip 到 [lo, hi]；超过 hi 的亮核归一化后 > 1 直接进网络。
  - 输出：sampler 不再 clamp(-1,1)；逆归一化前不 clip。
  - 融合窗的 window_floor 只是权重下限（防止边界权重为 0），不改变像素值。
  - use_amp 默认 false：fp16 自动混合精度只有约 3 位有效数字，会损害亮核定量精度。
"""

import csv
import math
import argparse
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

try:
    from astropy.io import fits as astropy_fits
    ASTROPY_AVAILABLE = True
except ImportError:
    ASTROPY_AVAILABLE = False

from sampler import ResShiftSampler


# ═════════════════════════════════════════════════════════════════════════════
# 物理归一化（与 datapipe.datasets.FITSPairedDataSRPhys 同一套公式）
# ═════════════════════════════════════════════════════════════════════════════

class PhysNorm:
    def __init__(self, p: dict):
        for key in ('lo', 'hi'):
            if p.get(key) is None:
                raise ValueError(f"yaml data.train.params.{key} 未填写")
        self.lo, self.hi = float(p['lo']), float(p['hi'])
        if not self.hi > self.lo:
            raise ValueError(f"需要 hi > lo，当前 lo={self.lo}, hi={self.hi}")
        self.beta = float(p.get('asinh_beta', 0.12))
        self.mean = float(p.get('mean', 0.5))
        self.std = float(p.get('std', 0.5))
        self.lr_k, self.lr_b = float(p.get('lr_k', 1.0)), float(p.get('lr_b', 0.0))
        self.hr_k, self.hr_b = float(p.get('hr_k', 1.0)), float(p.get('hr_b', 0.0))
        if self.lr_k == 0 or self.hr_k == 0:
            raise ValueError("k 不能为 0")
        self.denom = float(np.arcsinh(1.0 / self.beta))
        self.fill = (0.0 - self.mean) / self.std            # y=0 对应的网络值（坏像素）

        self.default_exp = {'lr': p.get('lr_exptime'), 'hr': p.get('hr_exptime')}
        self.use_header = bool(p.get('use_header_exptime', False))
        self.exp_table = {}
        if p.get('exptime_csv'):
            with open(p['exptime_csv'], newline='', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    name = row['name'].strip()
                    entry = {}
                    for which in ('lr', 'hr'):
                        v = row.get(f'{which}_exptime', '')
                        if v is not None and str(v).strip() != '':
                            entry[which] = float(v)
                    self.exp_table[name] = entry
                    self.exp_table[Path(name).stem] = entry

    def exptime(self, name, which, header=None, allow_header=True):
        """优先级：CSV 逐文件 > yaml 常数 > FITS 头 EXPTIME"""
        entry = self.exp_table.get(name) or self.exp_table.get(Path(name).stem)
        if entry and which in entry:
            t = entry[which]
        elif self.default_exp[which] is not None:
            t = float(self.default_exp[which])
        elif allow_header and self.use_header and header is not None and 'EXPTIME' in header:
            t = float(header['EXPTIME'])
        else:
            raise ValueError(f"没有 {name} 的 {which} 曝光时间（yaml 的 {which}_exptime / exptime_csv"
                             f"{' / use_header_exptime' if allow_header else ''}）")
        if not (t > 0 and np.isfinite(t)):
            raise ValueError(f"{name} 的 {which} 曝光时间非法: {t}")
        return t

    def forward(self, raw, t_exp, deg_scale=1.0):
        """AIA raw DN → 网络输入（float64，无截断）；deg_scale = F_TRAIN/D(t)，先于 k/lo/hi 作用在 DN/s 上"""
        x_rate = self.lr_k * (np.asarray(raw, np.float64) / t_exp * float(deg_scale)) + self.lr_b
        x_s = (x_rate - self.lo) / (self.hi - self.lo)
        y = np.arcsinh(x_s / self.beta) / self.denom
        y = (y - self.mean) / self.std
        y[~np.isfinite(y)] = self.fill
        return y

    def inverse_rate(self, y_net):
        """网络输出 → 共享标度（AIA 标度）DN/s（float64，无截断）"""
        y = np.asarray(y_net, np.float64) * self.std + self.mean
        x_s = np.sinh(y * self.denom) * self.beta
        return x_s * (self.hi - self.lo) + self.lo

    def rate_to_dn(self, rate, hr_exptime):
        """DN/s → Hi-C 原始 DN"""
        return (rate - self.hr_b) / self.hr_k * hr_exptime


# ═════════════════════════════════════════════════════════════════════════════
# AIA 灵敏度衰减修正：deg_scale = F_TRAIN / D(t)
# ═════════════════════════════════════════════════════════════════════════════

class DegradationCorrector:
    """
    yaml: inference.degradation
      enabled        : true/false（false 时 deg_scale 恒为 1）
      f_train        : 训练集 D(t) 中位数（写死，来自 report.txt 的 F_TRAIN）
      mode           : fixed | aiapy | csv
        fixed : 所有帧用同一个 d_fixed（单日数据最省事、可复现、不联网）
        aiapy : 逐帧读 DATE-OBS/T_OBS，调 aiapy.calibrate.degradation 计算 D(t)
        csv   : 逐文件读 d_csv（列: name,d），d 即该帧 D(t)
      d_fixed        : fixed 模式的 D(t)（建议填 aiapy 算出的完整精度值）
      d_csv          : csv 模式路径
      channel        : 通道波长 Å，默认 193
      correction_table : aiapy 模式下可选，本地校正表路径/None 则从 JSOC 取
      calibration_version : aiapy 模式下可选，传给 aiapy.calibrate.degradation
      restore_on_output   : true 时输出再 ÷ deg_scale（还原到观测当时灵敏度的标度）
    """

    def __init__(self, cfg):
        cfg = cfg or {}
        self.enabled = bool(cfg.get('enabled', True))
        self.mode = str(cfg.get('mode', 'fixed')).lower()
        self.restore = bool(cfg.get('restore_on_output', False))
        self.f_train = cfg.get('f_train')
        self.d_fixed = cfg.get('d_fixed')
        self.channel = float(cfg.get('channel', 193))
        self.table_path = cfg.get('correction_table')
        self.calib_version = cfg.get('calibration_version')
        self.d_csv = {}
        self._table = None
        self._cache = {}
        if not self.enabled:
            return
        if self.mode not in ('fixed', 'aiapy', 'csv'):
            raise ValueError("inference.degradation.mode 只能是 fixed / aiapy / csv")
        if self.f_train is None or not float(self.f_train) > 0:
            raise ValueError("inference.degradation.f_train 必须填写（训练集 D(t) 中位数，report.txt 里的 F_TRAIN）")
        self.f_train = float(self.f_train)
        if self.mode == 'fixed':
            if self.d_fixed is None or not float(self.d_fixed) > 0:
                raise ValueError("fixed 模式需要 inference.degradation.d_fixed > 0")
            self.d_fixed = float(self.d_fixed)
        elif self.mode == 'csv':
            if not cfg.get('d_csv'):
                raise ValueError("csv 模式需要 inference.degradation.d_csv")
            with open(cfg['d_csv'], newline='', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    name = row['name'].strip()
                    d = float(row['d'])
                    self.d_csv[name] = d
                    self.d_csv[Path(name).stem] = d
        else:
            try:
                import aiapy
                import astropy.units as u
                from aiapy.calibrate import degradation, get_correction_table
            except ImportError as e:
                raise ImportError("aiapy 模式需要 pip install aiapy（并能访问 JSOC 或提供 correction_table）") from e
            self._degradation = degradation
            self._u = u
            self.aiapy_version = getattr(aiapy, '__version__', 'unknown')
            self._table = get_correction_table(self.table_path) if self.table_path else get_correction_table()
            print(f"[degradation] aiapy {self.aiapy_version}，校正表已加载 "
                  f"({'本地 ' + str(self.table_path) if self.table_path else 'JSOC'})")

    @staticmethod
    def _obs_time(header):
        for key in ('DATE-OBS', 'T_OBS'):
            if header is not None and key in header and str(header[key]).strip():
                return str(header[key]).strip().rstrip('Z')
        raise ValueError("FITS 头里没有 DATE-OBS / T_OBS，无法用 aiapy 计算 D(t)")

    def get(self, name, header):
        """返回 dict(scale, d, f_train, source)"""
        if not self.enabled:
            return dict(scale=1.0, d=None, f_train=None, source='off')
        if self.mode == 'fixed':
            d, src = self.d_fixed, 'fixed'
        elif self.mode == 'csv':
            d = self.d_csv.get(name, self.d_csv.get(Path(name).stem))
            if d is None:
                raise ValueError(f"d_csv 中没有 {name}")
            src = 'csv'
        else:
            from astropy.time import Time
            t_str = self._obs_time(header)
            if t_str not in self._cache:
                kw = {'correction_table': self._table}
                if self.calib_version is not None:
                    kw['calibration_version'] = int(self.calib_version)
                val = self._degradation(self.channel * self._u.angstrom, Time(t_str, scale='utc'), **kw)
                self._cache[t_str] = float(np.asarray(getattr(val, 'value', val)).ravel()[0])
            d, src = self._cache[t_str], f'aiapy@{t_str}'
        if not (np.isfinite(d) and d > 0):
            raise ValueError(f"{name} 的 D(t) 非法: {d}")
        return dict(scale=self.f_train / d, d=float(d), f_train=self.f_train, source=src)


# ═════════════════════════════════════════════════════════════════════════════
# 余弦平方权重窗（消缝核心）
# ═════════════════════════════════════════════════════════════════════════════

def make_cosine_window(sr_patch_size: int,
                       clip_margin: float,
                       device: torch.device) -> torch.Tensor:
    """
    生成 sr_patch_size × sr_patch_size 的二维余弦平方权重窗。

    公式
    ----
    t_i = (i + 0.5) / N            ∈ (0, 1)
    w_i = cos²(π * (t_i - 0.5))   = cos²(π/2 * (2*t_i - 1))
        ∈ [0, 1]，边缘=0，中心=1

    window_floor（参数名 clip_margin）：融合窗权重下限（只防边界权重为 0，与数据值无关，不截断像素），
                 建议 0.01～0.05。

    二维窗 = w_row ⊗ w_col（外积）
    """
    N  = sr_patch_size
    i  = torch.arange(N, dtype=torch.float32, device=device)
    t  = (i + 0.5) / N                          # (0, 1)
    w1d = torch.cos(math.pi * (t - 0.5)) ** 2   # [N]，边缘≈0，中心=1
    w1d = w1d.clamp(min=clip_margin)             # 保证最小权重
    w2d = w1d.unsqueeze(0) * w1d.unsqueeze(1)    # [N, N]
    return w2d


# ═════════════════════════════════════════════════════════════════════════════
# 滑动窗口切块推理 + 加权融合
# ═════════════════════════════════════════════════════════════════════════════

def sliding_window_infer(
    sampler   : ResShiftSampler,
    im_norm   : np.ndarray,       # float32 [H, W]，网络输入域（不截断）
    patch_size: int  = 48,        # LQ patch 大小（与训练 lq_size 一致）
    stride    : int  = 24,        # LQ 滑动步长（< patch_size 产生重叠）
    clip_margin: float = 0.02,    # 余弦窗最小权重截断值
    noise_repeat: bool = False,
    batch_size: int  = 4,         # 每次送入 GPU 的 patch 数量，显存不足时调小
) -> np.ndarray:
    """
    滑动窗口推理 + 余弦平方加权融合，输出无拼接缝超分图像。

    流程
    ----
    1. Reflect-pad 输入图，使任意位置都能取到完整 patch
    2. 按 stride 滑动，枚举所有 LQ patch 起始坐标
    3. 每个 LQ patch → 3ch 伪 RGB → sample_func → SR patch
    4. SR patch 乘以余弦平方权重，累加到画布
    5. 权重归一化（画布 / 权重图）
    6. 裁回原始 SR 尺寸

    返回
    ----
    sr_norm : float32 [H*sf, W*sf]，网络输出域（不截断，亮核可 > 1）
    """
    sf     = sampler.sf
    device = torch.device(f'cuda:{sampler.rank}')
    H, W   = im_norm.shape
    H_sr   = H * sf
    W_sr   = W * sf

    # ── 1. Reflect-pad（LQ 空间）使边缘 patch 有完整上下文 ─────────────────
    # 需要的最小 pad：保证最后一个 patch 右/下边界恰好触及图像边缘
    def calc_pad(size):
        if size <= patch_size:
            return patch_size - size          # 图小于 patch，补到 patch 大小
        remainder = (size - patch_size) % stride
        return (stride - remainder) % stride  # 补到整数个 stride

    pad_h = calc_pad(H)
    pad_w = calc_pad(W)

    im_t = torch.from_numpy(im_norm).unsqueeze(0).unsqueeze(0).float().to(device)
    if pad_h > 0 or pad_w > 0:
        # reflect padding：边缘像素镜像填充，比 zero-pad 更符合太阳图像连续性
        im_t = F.pad(im_t, (0, pad_w, 0, pad_h),
                     mode='reflect' if (pad_h < H and pad_w < W) else 'replicate')

    im_pad = im_t[0, 0]              # [H_pad, W_pad]
    H_pad, W_pad = im_pad.shape

    # ── 2. 枚举所有 patch 起始坐标（LQ 空间）──────────────────────────────
    ys = list(range(0, H_pad - patch_size + 1, stride))
    xs = list(range(0, W_pad - patch_size + 1, stride))
    # 确保最后一行/列被覆盖（处理不能整除的情况）
    if ys[-1] + patch_size < H_pad:
        ys.append(H_pad - patch_size)
    if xs[-1] + patch_size < W_pad:
        xs.append(W_pad - patch_size)

    total  = len(ys) * len(xs)
    sr_psize = patch_size * sf       # SR 空间 patch 边长

    # ── 3. 余弦平方权重窗（SR 空间） ───────────────────────────────────────
    win = make_cosine_window(sr_psize, clip_margin, device)  # [sr_psize, sr_psize]

    # ── 4. 输出画布和权重累积图（SR 空间，含 padding） ──────────────────────
    canvas  = torch.zeros(H_pad * sf, W_pad * sf, device=device, dtype=torch.float32)
    acc_w   = torch.zeros(H_pad * sf, W_pad * sf, device=device, dtype=torch.float32)

    context = torch.cuda.amp.autocast if sampler.use_amp else nullcontext

    # ── 收集所有 patch 坐标 ────────────────────────────────────────────────
    coords  = [(y, x) for y in ys for x in xs]
    total   = len(coords)
    n_batch = math.ceil(total / batch_size)
    print(f"  滑动窗口: {len(ys)}行 × {len(xs)}列 = {total} 个 patch")
    print(f"  batch_size={batch_size}，共 {n_batch} 个 batch")

    # ── batch 推理循环 ─────────────────────────────────────────────────────
    for batch_idx, batch_start in enumerate(range(0, total, batch_size)):
        batch_coords = coords[batch_start : batch_start + batch_size]

        # 拼成 [B, 3, patch_size, patch_size]
        patches = torch.stack([
            im_pad[y : y + patch_size, x : x + patch_size]
            .unsqueeze(0).expand(3, -1, -1).contiguous()
            for y, x in batch_coords
        ])  # [B, 3, patch_size, patch_size]

        # 批量推理（显存不足时减小 batch_size）
        with torch.no_grad(), context():
            sr_batch = sampler.sample_func(patches, noise_repeat=noise_repeat, mask=None)
        # sr_batch: [B, 3, sr_psize, sr_psize]

        # 加权融合回画布
        for i, (y, x) in enumerate(batch_coords):
            sr_pch = sr_batch[i, 0]   # 取第一通道 [sr_psize, sr_psize]
            y_sr   = y * sf
            x_sr   = x * sf
            canvas[y_sr : y_sr + sr_psize,
                   x_sr : x_sr + sr_psize] += sr_pch * win
            acc_w [y_sr : y_sr + sr_psize,
                   x_sr : x_sr + sr_psize] += win

        done = min(batch_start + batch_size, total)
        print(f"  patch [{done:>4}/{total}]  "
              f"batch {batch_idx+1}/{n_batch}",
              end='\r', flush=True)

    print(f"\n  融合完成")

    # ── 5. 加权平均 ─────────────────────────────────────────────────────────
    acc_w  = acc_w.clamp(min=1e-6)   # 防除零（clip_margin 已保证不为 0，双重保险）
    result = canvas / acc_w          # 网络输出域，不截断

    # ── 6. 裁回原始 SR 尺寸（去除 padding 区域） ───────────────────────────
    result = result[:H_sr, :W_sr]

    return result.cpu().numpy()      # float32 [H_sr, W_sr]，不截断


# ═════════════════════════════════════════════════════════════════════════════
# FITS I/O
# ═════════════════════════════════════════════════════════════════════════════

def load_fits(path: str):
    """读取 FITS 返回 float64 [H,W] 原始数组 + header"""
    with astropy_fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None:
                data = np.asarray(hdu.data, dtype=np.float64)
                header = hdu.header.copy()
                if data.ndim == 3:
                    data = data[0]
                elif data.ndim != 2:
                    raise ValueError(f"不支持的 FITS 维度 {data.ndim}D: {path}")
                return data, header
    raise ValueError(f"FITS 文件中未找到图像数据: {path}")


def save_fits(out_path, sr, orig_header, norm: PhysNorm, sf, patch_size, stride, unit, lr_t, hr_t, deg=None, restored=False):
    """写出超分 FITS（float32），更新 WCS，追加溯源信息"""
    hdr = orig_header.copy() if orig_header is not None else astropy_fits.Header()

    # 像素尺度 ÷ sf
    for key in ('CDELT1', 'CDELT2', 'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2'):
        if key in hdr:
            hdr[key] = hdr[key] / sf
    # 参考像素（FITS 像素中心为整数，像素边缘在 ±0.5）：crpix' = sf*(crpix-0.5)+0.5
    for key in ('CRPIX1', 'CRPIX2'):
        if key in hdr:
            hdr[key] = sf * (hdr[key] - 0.5) + 0.5

    hdr['NAXIS1'] = sr.shape[1]
    hdr['NAXIS2'] = sr.shape[0]
    hdr['BITPIX'] = -32
    hdr['BUNIT'] = ('DN' if unit == 'dn' else 'DN/s',
                    {'dn_per_s': 'shared (AIA-calibrated) scale', 'hic_dn_per_s': 'Hi-C native scale',
                     'dn': 'Hi-C raw DN'}[unit])
    hdr['SR_SCALE'] = (sf, 'Super-resolution scale factor')
    hdr['SR_BETA'] = (norm.beta, 'asinh softening parameter')
    hdr['SR_LO'] = (norm.lo, 'global lo (DN/s), no clipping')
    hdr['SR_HI'] = (norm.hi, 'global hi (DN/s), no clipping')
    hdr['SR_LRK'] = (norm.lr_k, 'LR radiometric scale k')
    hdr['SR_LRB'] = (norm.lr_b, 'LR radiometric offset b')
    hdr['SR_LRT'] = (lr_t, 'LR exposure time used (s)')
    if hr_t is not None:
        hdr['SR_HRT'] = (hr_t, 'HR exposure time used (s)')
    if deg is not None:
        hdr['DEG_SC'] = (deg['scale'], 'degradation scale F_TRAIN/D(t) applied to input')
        if deg['d'] is not None:
            hdr['DEG_D'] = (deg['d'], 'AIA degradation factor D(t) of this frame')
            hdr['DEG_FTR'] = (deg['f_train'], 'F_TRAIN: median D(t) of training set')
        hdr['DEG_SRC'] = (str(deg['source'])[:60], 'D(t) source')
        hdr['DEG_RST'] = (bool(restored), 'output divided by DEG_SC (restored to observed sensitivity)')
    hdr['SR_PATCH'] = (patch_size, 'LQ patch size for sliding window')
    hdr['SR_STRID'] = (stride, 'LQ stride for sliding window')
    hdr['HISTORY'] = (f'ResShift SR sf={sf} patch={patch_size} stride={stride} '
                      f'beta={norm.beta} global lo/hi, no clipping, cosine-window fusion')

    astropy_fits.PrimaryHDU(data=sr.astype(np.float32), header=hdr).writeto(out_path, overwrite=True)
    print(f"  → {out_path}")
    print(f"     shape={sr.shape}  [{sr.min():.4g}, {sr.max():.4g}] {hdr['BUNIT']}")


# ═════════════════════════════════════════════════════════════════════════════
# 命令行（只保留路径类参数，其余全部来自 yaml）
# ═════════════════════════════════════════════════════════════════════════════

def get_parser():
    parser = argparse.ArgumentParser(description="ResShift AIA→Hi-C FITS 超分（物理归一化，不截断）")
    parser.add_argument("-i", "--in_path", type=str, required=True,
                        help="输入：AIA FITS 文件 或 包含 FITS 的文件夹（0.6\"，任意尺寸）")
    parser.add_argument("-o", "--out_path", type=str, default="./results", help="输出目录")
    parser.add_argument("--cfg_path", type=str, default="./configs/sun_aia2hic_phys.yaml")
    parser.add_argument("--ckpt_path", type=str, required=True, help="扩散模型权重（建议 EMA）")
    parser.add_argument("--vqgan_ckpt", type=str, default=None,
                        help="覆盖 yaml 的 autoencoder.ckpt_path（可选）")
    return parser.parse_args()


def collect_fits_files(in_path: str):
    exts = ('.fits', '.fit', '.fts')
    p = Path(in_path)
    if p.is_file():
        if p.suffix.lower() in exts:
            return [str(p)]
        raise ValueError(f"不是 FITS 文件: {in_path}")
    if p.is_dir():
        files = sorted(str(f) for f in p.rglob('*') if f.suffix.lower() in exts)
        if not files:
            raise FileNotFoundError(f"目录中无 FITS 文件: {in_path}")
        return files
    raise FileNotFoundError(f"路径不存在: {in_path}")


# ═════════════════════════════════════════════════════════════════════════════
# 主流程
# ═════════════════════════════════════════════════════════════════════════════

def main():
    args = get_parser()
    if not ASTROPY_AVAILABLE:
        raise ImportError("请安装 astropy：pip install astropy")

    print(f"Config  : {args.cfg_path}")
    configs = OmegaConf.load(args.cfg_path)

    # ---- 参数：归一化来自 data.train.params，推理来自 inference 块 ----
    norm = PhysNorm(OmegaConf.to_container(configs.data.train.params, resolve=True))
    inf = OmegaConf.to_container(configs.get('inference', {}), resolve=True) or {}
    patch_size = int(inf.get('patch_size', 48))
    stride = int(inf.get('stride', patch_size // 2))
    window_floor = float(inf.get('window_floor', 0.01))
    batch_size = int(inf.get('batch_size', 16))
    steps = inf.get('steps', None)
    seed = int(inf.get('seed', 12345))
    noise_repeat = bool(inf.get('noise_repeat', False))
    use_amp = bool(inf.get('use_amp', False))
    unit = str(inf.get('out_unit', 'hic_dn_per_s'))
    corrector = DegradationCorrector(inf.get('degradation', {}))
    if unit not in ('dn_per_s', 'hic_dn_per_s', 'dn'):
        raise ValueError("inference.out_unit 只能是 dn_per_s / hic_dn_per_s / dn")
    sf = int(configs.diffusion.params.sf)
    lq_size = int(configs.model.params.get('lq_size', 48))
    if patch_size % lq_size != 0:
        raise ValueError(f"inference.patch_size={patch_size} 必须是训练 lq_size={lq_size} 的整数倍")
    if patch_size != lq_size:
        print(f"[警告] patch_size={patch_size} != 训练 lq_size={lq_size}，与训练分布不一致")
    if not 0 < stride <= patch_size:
        raise ValueError("inference.stride 需满足 0 < stride <= patch_size")

    # ---- 权重 ----
    ckpt_path = Path(args.ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    configs.model.ckpt_path = str(ckpt_path)
    if args.vqgan_ckpt is not None:
        configs.autoencoder.ckpt_path = str(Path(args.vqgan_ckpt))
    vqgan_path = Path(configs.autoencoder.ckpt_path)
    if not vqgan_path.exists():
        raise FileNotFoundError(f"Autoencoder 权重不存在: {vqgan_path}")
    print(f"Autoencoder : {configs.autoencoder.get('target', '')}  ckpt={vqgan_path}")
    if steps is not None:
        configs.diffusion.params.steps = int(steps)
        print(f"Steps   : {steps}（覆盖 yaml）")

    print("Initializing ResShift Sampler...")
    sampler = ResShiftSampler(
        configs,
        sf=sf,
        chop_size=99999,        # 禁用 sampler 内部 chop，由本脚本滑窗接管
        chop_stride=99999,
        chop_bs=1,
        use_amp=use_amp,
        seed=seed,
        padding_offset=lq_size,
    )

    out_path = Path(args.out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"\n{'─'*60}")
    print(f"  超分倍数   : ×{sf}")
    print(f"  归一化     : lo={norm.lo:.6g} hi={norm.hi:.6g} β={norm.beta}  无截断")
    print(f"  LR 标度    : k={norm.lr_k} b={norm.lr_b}    HR 标度: k={norm.hr_k} b={norm.hr_b}")
    print(f"  patch/stride: {patch_size}/{stride}  amp={use_amp}  输出单位={unit}")
    if corrector.enabled:
        print(f"  衰减修正   : mode={corrector.mode}  F_TRAIN={corrector.f_train}  "
              f"restore_on_output={corrector.restore}")
    else:
        print("  衰减修正   : 关闭")
    print(f"{'─'*60}\n")

    fits_files = collect_fits_files(args.in_path)
    print(f"共 {len(fits_files)} 个 FITS 文件\n")

    for i, fits_path in enumerate(fits_files):
        name = Path(fits_path).name
        print(f"[{i+1}/{len(fits_files)}] {fits_path}")

        raw, orig_header = load_fits(fits_path)
        H, W = raw.shape
        lr_t = norm.exptime(name, 'lr', orig_header, allow_header=True)
        print(f"  input  : {H}×{W}  raw=[{np.nanmin(raw):.4g}, {np.nanmax(raw):.4g}]  t_exp={lr_t}s")

        deg = corrector.get(name, orig_header)
        if deg['d'] is not None:
            print(f"  degrad : D(t)={deg['d']:.6f}  F_TRAIN={deg['f_train']:.6f}  "
                  f"deg_scale={deg['scale']:.6f}  ({deg['source']})")
        y_in = norm.forward(raw, lr_t, deg['scale'])
        print(f"  net in : [{y_in.min():.3f}, {y_in.max():.3f}]  (>1: {(y_in > 1).mean() * 100:.4f}%)")

        sr_net = sliding_window_infer(
            sampler, y_in.astype(np.float32),
            patch_size=patch_size, stride=stride, clip_margin=window_floor,
            noise_repeat=noise_repeat, batch_size=batch_size,
        )
        print(f"  net out: [{sr_net.min():.3f}, {sr_net.max():.3f}]  (>1: {(sr_net > 1).mean() * 100:.4f}%)")

        sr = norm.inverse_rate(sr_net)                   # 共享（AIA）标度 DN/s（float64，无截断）
        restored = bool(corrector.enabled and corrector.restore)
        if restored:
            sr = sr / deg['scale']                       # 还原到观测当时灵敏度的标度
        hr_t = None
        if unit == 'hic_dn_per_s':
            sr = (sr - norm.hr_b) / norm.hr_k            # 还原到 Hi-C 原生 DN/s
        elif unit == 'dn':
            hr_t = norm.exptime(name, 'hr', None, allow_header=False)
            sr = norm.rate_to_dn(sr, hr_t)

        stem = Path(fits_path).stem
        save_fits(str(out_path / f"{stem}_sr{sf}x.fits"), sr, orig_header, norm,
                  sf, patch_size, stride, unit, lr_t, hr_t, deg=deg, restored=restored)

    print(f"\n完成！结果在: {out_path}")


if __name__ == '__main__':
    main()
