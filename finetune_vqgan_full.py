# -*- coding: utf-8 -*-
"""
同时微调 VQGAN 的 encoder 和 decoder（判别式学习率），适配新的物理归一化数据。
AIA 0.6" 48x48 (LR) / Hi-C 0.15" 192x192 (HR)。

【全部配置来自 yaml】
  - 数据：yaml 的 data.train / data.val（经 datapipe.datasets.create_dataset 构造，
          与扩散训练完全同一份归一化代码；不需要 stats_json）
  - 微调超参：yaml 顶层的 vqgan_finetune 块（可选，缺省用下面 DEFAULTS）
  - 起点权重：vqgan_finetune.init_ckpt，缺省回落到 autoencoder.ckpt_path

用法：
    python finetune_vqgan_full.py --config configs/sun_aia2hic_phys.yaml --out_dir vqgan_phys_out

命令行只允许覆盖：--out_dir / --init_ckpt / --device / --seed
输出：<out_dir>/vqgan_full_best.pth 和 recon_compare.png
      （四排：HR 原图 / HR 重建 / LR 上采样图 / LR 上采样重建）
"""
import argparse
import os
import random

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from vqgan_codec import VQGANCodec
from datapipe.datasets import create_dataset

DEFAULTS = dict(
    init_ckpt=None,          # None -> autoencoder.ckpt_path
    batch_size=8,
    lr=3e-5,                 # decoder 学习率
    encoder_lr_ratio=0.1,    # encoder 学习率 = lr * ratio
    max_epochs=150,
    patience=12,
    lr_mix_prob=0.3,         # 训练时把输入换成 LR 双三次上采样图的概率
    grad_weight=0.0,         # 梯度 L1 权重，0 关闭；建议 0.05~0.2
    num_workers=4,
    use_quantizer=False,     # False -> 连续权重，配 VQModelTorchNoCodebook
    freeze_codebook=False,
    vq_loss_weight=1.0,
    codebook_lr_ratio=0.01,
)


# ---------------------------------------------------------------------------
def to_single_channel(x):
    return x.mean(dim=1, keepdim=True)


def grad_l1(a, b):
    dxa, dxb = a[..., :, 1:] - a[..., :, :-1], b[..., :, 1:] - b[..., :, :-1]
    dya, dyb = a[..., 1:, :] - a[..., :-1, :], b[..., 1:, :] - b[..., :-1, :]
    return F.l1_loss(dxa, dxb) + F.l1_loss(dya, dyb)


def upsample_lr(lq, sf):
    """与 gaussian_diffusion.encode_first_stage(up_sample=True) 相同（不 clamp）。"""
    return F.interpolate(lq, scale_factor=sf, mode='bicubic')


def recon_loss(rec, x, grad_weight):
    l1 = F.l1_loss(rec, x)
    if grad_weight > 0:
        return l1 + grad_weight * grad_l1(rec, x), l1
    return l1, l1


def build_optimizer(model, lr_decoder, encoder_lr_ratio=0.1,
                    freeze_codebook=False, codebook_lr_ratio=0.01):
    for p in model.parameters():
        p.requires_grad = True
    groups = [
        {"params": model.decoder.parameters(), "lr": lr_decoder},
        {"params": model.post_quant_conv.parameters(), "lr": lr_decoder},
        {"params": model.quant_conv.parameters(), "lr": lr_decoder * encoder_lr_ratio},
        {"params": model.encoder.parameters(), "lr": lr_decoder * encoder_lr_ratio},
    ]
    if model.use_quantizer:
        if freeze_codebook:
            model.freeze_quantizer()
            print("[Codebook] 已冻结 codebook，只微调 encoder/decoder。")
        else:
            groups.append({"params": model.quantize.parameters(),
                           "lr": lr_decoder * codebook_lr_ratio})
            print(f"[Codebook] codebook 参与微调，lr={lr_decoder * codebook_lr_ratio}")
    elif freeze_codebook:
        print("[Codebook] 警告：freeze_codebook 已设置，但 use_quantizer=false，此选项不生效。")

    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[全解冻] 可训练参数 {n_tr/1e6:.2f}M / {n_all/1e6:.2f}M  "
          f"(decoder lr={lr_decoder}, encoder lr={lr_decoder*encoder_lr_ratio})")
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=1e-4)


def build_dataset(cfg, section):
    sec = OmegaConf.to_container(cfg.data[section], resolve=True)
    return create_dataset(sec)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="扩散训练 yaml（数据与微调超参都在里面）")
    ap.add_argument("--out_dir", type=str, default="./vqgan_phys_out")
    ap.add_argument("--init_ckpt", type=str, default=None, help="覆盖 yaml 的 vqgan_finetune.init_ckpt")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    hp = dict(DEFAULTS)
    if cfg.get("vqgan_finetune", None) is not None:
        user = OmegaConf.to_container(cfg.vqgan_finetune, resolve=True)
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"vqgan_finetune 里有未知字段: {sorted(unknown)}")
        hp.update(user)
    if args.init_ckpt:
        hp["init_ckpt"] = args.init_ckpt
    assert 0.0 <= hp["lr_mix_prob"] <= 1.0, "lr_mix_prob 必须在 [0, 1]"
    p_mix = float(hp["lr_mix_prob"])

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    # ---------- 数据（与扩散训练同一份 yaml / 同一份代码） ----------
    train_ds = build_dataset(cfg, "train")
    val_ds = build_dataset(cfg, "val")
    sf = int(train_ds.sf)
    print(f"train={len(train_ds)}  val={len(val_ds)}  sf={sf}  "
          f"lo={train_ds.lo:.6g} hi={train_ds.hi:.6g} beta={train_ds.beta}  "
          f"lr_mix_prob={p_mix} grad_weight={hp['grad_weight']}")
    if (val_ds.lo, val_ds.hi, val_ds.beta, val_ds.lr_k, val_ds.lr_b, val_ds.hr_k, val_ds.hr_b) != \
       (train_ds.lo, train_ds.hi, train_ds.beta, train_ds.lr_k, train_ds.lr_b, train_ds.hr_k, train_ds.hr_b):
        raise ValueError("data.train 与 data.val 的归一化参数（lo/hi/asinh_beta/k/b）不一致，请检查 yaml")

    train_loader = DataLoader(train_ds, batch_size=int(hp["batch_size"]), shuffle=True,
                              num_workers=int(hp["num_workers"]), drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=int(hp["batch_size"]), shuffle=False,
                            num_workers=max(1, int(hp["num_workers"]) // 2))

    # ---------- 模型 ----------
    model, cfg_ckpt = VQGANCodec.from_config(args.config, use_quantizer=bool(hp["use_quantizer"]))
    ckpt_path = hp["init_ckpt"] or cfg_ckpt
    model.load_pretrained(ckpt_path, strict=False)
    model = model.to(device)
    print(f"[起点权重] {ckpt_path}")
    print(f"[Quantizer] {'开启' if model.use_quantizer else '未开启（纯连续 encoder-decoder 重建微调）'}")

    optimizer = build_optimizer(model, float(hp["lr"]), float(hp["encoder_lr_ratio"]),
                                freeze_codebook=bool(hp["freeze_codebook"]),
                                codebook_lr_ratio=float(hp["codebook_lr_ratio"]))

    # ---------- 训练 + 早停 ----------
    best_val, bad_epochs = float("inf"), 0
    best_ckpt_path = os.path.join(args.out_dir, "vqgan_full_best.pth")
    gw, vqw = float(hp["grad_weight"]), float(hp["vq_loss_weight"])

    for epoch in range(1, int(hp["max_epochs"]) + 1):
        model.train()
        tr_sum, n_tr = 0.0, 0
        for batch in train_loader:
            lq, gt = batch['lq'].to(device), batch['gt'].to(device)
            if p_mix > 0:
                up = upsample_lr(lq, sf)
                use_lr = (torch.rand(gt.size(0), device=device) < p_mix).view(-1, 1, 1, 1)
                x = torch.where(use_lr, up, gt)
            else:
                x = gt

            rec, vq_loss = model(x)
            loss, l1 = recon_loss(rec, x, gw)
            if model.use_quantizer:
                loss = loss + vqw * vq_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_sum += l1.item() * x.size(0)
            n_tr += x.size(0)
        train_l1 = tr_sum / n_tr

        model.eval()
        hr_sum, lr_sum, vq_sum, n_val = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                lq, gt = batch['lq'].to(device), batch['gt'].to(device)
                up = upsample_lr(lq, sf)
                rec_hr, vq_hr = model(gt)
                rec_lr, _ = model(up)
                hr_sum += F.l1_loss(rec_hr, gt).item() * gt.size(0)
                lr_sum += F.l1_loss(rec_lr, up).item() * gt.size(0)
                if model.use_quantizer:
                    vq_sum += vq_hr.item() * gt.size(0)
                n_val += gt.size(0)

        val_hr, val_lr = hr_sum / n_val, lr_sum / n_val
        val_total = (1.0 - p_mix) * val_hr + p_mix * val_lr
        if model.use_quantizer:
            val_total += vqw * (vq_sum / n_val)

        print(f"[epoch {epoch}/{hp['max_epochs']}] train_l1={train_l1:.5f}  "
              f"val_hr_l1={val_hr:.5f} val_lrup_l1={val_lr:.5f} val_total={val_total:.5f}")

        if val_total < best_val - 1e-5:
            best_val, bad_epochs = val_total, 0
            model.save_checkpoint(best_ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= int(hp["patience"]):
                print(f"验证集 {hp['patience']} 轮未提升，早停。最优 val_total={best_val:.5f}")
                break

    # ---------- 重建对比图 ----------
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    model.eval()
    with torch.no_grad():
        batch = next(iter(val_loader))
        lq, gt = batch['lq'].to(device)[:4], batch['gt'].to(device)[:4]
        up = upsample_lr(lq, sf)
        rec_hr, _ = model(gt)
        rec_lr, _ = model(up)
    grid = torch.cat([to_single_channel(t) for t in (gt, rec_hr, up, rec_lr)], dim=0)
    save_image((grid * 0.5 + 0.5).clamp(0, 1),
               os.path.join(args.out_dir, "recon_compare.png"), nrow=gt.size(0))
    print(f"\n完成。最优权重: {best_ckpt_path}")
    print("recon_compare.png 仅为可视化（已 clamp 到 [0,1]，亮核会被截平）")

    is_continuous, codebook_keys, all_keys = VQGANCodec.audit_checkpoint(best_ckpt_path)
    if model.use_quantizer:
        print("权重含 codebook，autoencoder.target 保持 ldm.models.autoencoder.VQModelTorch。")
    else:
        assert is_continuous, "use_quantizer=false 但导出权重里仍有 codebook 键，请检查！"
        print(f"导出纯连续权重：张量 {len(all_keys)} 个，quantize.* 键 {len(codebook_keys)} 个（预期 0）")
        print("下一步：1) yaml 里 autoencoder.ckpt_path 改为上述路径；")
        print("        2) python calibrate_scale_factor_vqgan.py --cfg_path <yaml> 标定 scale_factor 并写回 yaml。")


if __name__ == "__main__":
    main()
