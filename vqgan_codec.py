# -*- coding: utf-8 -*-
"""
独立的 VQGAN 编解码器（Encoder + Decoder）。

从 ResShift 项目中把 encoder / decoder 剥离出来，去掉了 trainer / UNet / diffusion
等无关部分。放在 resshift 项目根目录下即可使用（依赖它自带的 ldm 包）：

    resshift/
      ├── ldm/                     <- 复用，不用改
      ├── vqgan_codec.py           <- 本文件
      └── finetune_vqgan_codec.py  <- 微调脚本

设计要点
--------
1. 代码 (Encoder/Decoder 结构) 和参数 (.pth 权重) 依然是分离的：
   结构由 ddconfig 决定，权重通过 load_pretrained() 单独加载。
2. quant_conv / post_quant_conv 是 encoder 输出通道 <-> decoder 输入通道
   之间的 1x1 卷积桥接层，二者形状必须和预训练权重一致，所以默认保留。
3. 是否保留 codebook 量化 (VectorQuantizer) 由 use_quantizer 控制：
   - True  : 完整 VQGAN 行为（编码后过 codebook 再解码），效果和原始一致。
   - False : 只用连续隐向量（encoder 输出 -> decoder 输入），
             相当于把它当成普通的卷积自编码器用，不受 codebook 离散化的限制，
             更适合迁移到"其他地方"做特征提取/图像重建。
   两种模式加载权重时都不影响 encoder/decoder 本身的参数。
"""
import torch
import torch.nn as nn

from ldm.modules.diffusionmodules.model import Encoder, Decoder
from ldm.modules.vqvae.quantize import VectorQuantizer2 as VectorQuantizer


class VQGANCodec(nn.Module):
    def __init__(self, ddconfig, n_embed=8192, embed_dim=3, use_quantizer=True):
        super().__init__()
        self.use_quantizer = use_quantizer

        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        if use_quantizer:
            self.quantize = VectorQuantizer(n_embed, embed_dim, beta=0.25)

    # ---------- 前向 ----------
    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if self.use_quantizer:
            quant, vq_loss, info = self.quantize(h)
            return quant, vq_loss
        return h, x.new_zeros(())

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        return self.decoder(quant)

    def forward(self, x):
        quant, vq_loss = self.encode(x)
        dec = self.decode(quant)
        return dec, vq_loss

    # ---------- 冻结控制 ----------
    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False

    def freeze_decoder(self):
        for p in self.decoder.parameters():
            p.requires_grad = False

    def freeze_quantizer(self):
        if self.use_quantizer:
            for p in self.quantize.parameters():
                p.requires_grad = False

    # ---------- 加载预训练权重（只取需要的部分） ----------
    def load_pretrained(self, ckpt_path, strict=False, map_location="cpu"):
        """
        原始 ResShift 的 autoencoder ckpt 是 VQModelTorch.state_dict()，
        键名形如 encoder.xxx / decoder.xxx / quant_conv.xxx /
        post_quant_conv.xxx / quantize.xxx。

        剔除 Codebook 的关键就在这里：当 use_quantizer=False 时，本模块根本
        没有 self.quantize 子模块，keep_prefixes 里也不含 "quantize."，所以
        预训练权重里的 quantize.embedding.weight 等所有 codebook / 离散化
        量化层参数会被显式过滤掉、既不加载也不会出现在之后 save_checkpoint()
        导出的连续权重里 —— encoder/decoder/quant_conv/post_quant_conv 的
        参数则 100% 精确加载，不受影响。
        """
        ckpt = torch.load(ckpt_path, map_location=map_location)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]

        # 兼容 DDP 保存时的 "module." 前缀
        if len(ckpt) and next(iter(ckpt)).startswith("module."):
            ckpt = {k[len("module."):]: v for k, v in ckpt.items()}

        keep_prefixes = ("encoder.", "decoder.", "quant_conv.", "post_quant_conv.")
        if self.use_quantizer:
            keep_prefixes += ("quantize.",)

        codebook_keys = [k for k in ckpt if k.startswith("quantize.")]
        filtered = {k: v for k, v in ckpt.items() if k.startswith(keep_prefixes)}
        missing, unexpected = self.load_state_dict(filtered, strict=strict)

        print(f"[VQGANCodec] 从 {ckpt_path} 加载了 {len(filtered)} 个张量；"
              f"missing={len(missing)}, unexpected={len(unexpected)}")
        if len(missing):
            print("  missing keys 示例:", missing[:5])
        if len(unexpected):
            print("  unexpected keys 示例:", unexpected[:5])

        if not self.use_quantizer:
            print(f"[VQGANCodec] use_quantizer=False：已从预训练权重中剔除 Codebook / "
                  f"离散化量化层，共丢弃 {len(codebook_keys)} 个 quantize.* 张量"
                  f"（不加载，也不会写入之后导出的连续权重）。")
            if len(codebook_keys):
                print("  被剔除的 codebook 键示例:", codebook_keys[:3])
        return missing, unexpected

    # ---------- 保存微调后的权重 ----------
    def save_checkpoint(self, save_path):
        state = self.state_dict()
        torch.save(state, save_path)
        n_quant = sum(1 for k in state if k.startswith("quantize."))
        print(f"[VQGANCodec] 已保存到 {save_path}（共 {len(state)} 个张量，"
              f"其中 quantize.* 张量 {n_quant} 个）")
        return save_path

    # ---------- 审计一个 ckpt 是否已经是"无 codebook"的连续权重 ----------
    @staticmethod
    def audit_checkpoint(ckpt_path, map_location="cpu"):
        """
        供微调脚本收尾时 / 独立测试脚本调用：检查一个 .pth 文件里是否还残留
        quantize.* (codebook) 键，返回 (is_continuous, codebook_keys, all_keys)。
        """
        ckpt = torch.load(ckpt_path, map_location=map_location)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        codebook_keys = [k for k in ckpt if k.startswith("quantize.")]
        is_continuous = len(codebook_keys) == 0
        print(f"[VQGANCodec.audit_checkpoint] {ckpt_path}: 共 {len(ckpt)} 个张量，"
              f"quantize.* 键 {len(codebook_keys)} 个 -> "
              f"{'已是连续权重（无 codebook）' if is_continuous else '仍包含 codebook，不是纯连续权重'}")
        return is_continuous, codebook_keys, list(ckpt.keys())

    # ---------- 便捷构造：直接从原始 yaml 读取 ddconfig ----------
    @classmethod
    def from_config(cls, config_path, use_quantizer=True):
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(config_path)
        ae_params = cfg.autoencoder.params
        model = cls(
            ddconfig=ae_params.ddconfig,
            n_embed=ae_params.n_embed,
            embed_dim=ae_params.embed_dim,
            use_quantizer=use_quantizer,
        )
        ckpt_path = cfg.autoencoder.ckpt_path
        return model, ckpt_path


if __name__ == "__main__":
    # 用法示例：直接复用项目里已有的 config，拿到 ddconfig 和权重路径
    model, ckpt_path = VQGANCodec.from_config(
        "configs/sun_aia2hic_vqgan.yaml", use_quantizer=True
    )
    model.load_pretrained(ckpt_path, strict=False)
    model.eval()

    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        rec, vq_loss = model(x)
    print("输入:", x.shape, "重建输出:", rec.shape, "vq_loss:", vq_loss.item())
