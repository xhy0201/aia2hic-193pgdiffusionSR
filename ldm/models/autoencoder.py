import torch.nn as nn

from functools import partial

import loralib as lora

from ldm.modules.diffusionmodules.model import Encoder, Decoder
from ldm.modules.vqvae.quantize import VectorQuantizer2 as VectorQuantizer


class VQModelTorch(nn.Module):
    def __init__(self,
                 ddconfig,
                 n_embed,
                 embed_dim,
                 remap=None,
                 rank=8,
                 lora_alpha=1.0,
                 lora_tune_decoder=False,
                 sane_index_shape=False,
                 ):
        super().__init__()
        if lora_tune_decoder:
            conv_layer = partial(lora.Conv2d, r=rank, lora_alpha=lora_alpha)
        else:
            conv_layer = nn.Conv2d

        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(rank=rank, lora_alpha=lora_alpha, lora_tune=lora_tune_decoder, **ddconfig)
        self.quantize = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = conv_layer(embed_dim, ddconfig["z_channels"], 1)

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        return h

    def decode(self, h, force_not_quantize=False):
        if not force_not_quantize:
            quant, emb_loss, info = self.quantize(h)
        else:
            quant = h
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec


    def forward(self, input, force_not_quantize=False):
        h = self.encode(input)
        dec = self.decode(h, force_not_quantize)
        return dec

class VQModelTorchNoCodebook(nn.Module):
    """
    去 Codebook 版本的 VQModelTorch，供"剔除 codebook 微调"后接入 ResShift 使用。

    与 VQModelTorch 的区别：
      - 不创建 self.quantize（VectorQuantizer），forward 全程走连续隐向量，
        不经过任何离散化 / 最近邻查表操作。
      - encode()/decode() 的输入输出 shape、含义与原始 VQModelTorch 完全一致
        （z_channels -> embed_dim -> z_channels），因此可以直接替换到
        ResShift 的 GaussianDiffusion.encode_first_stage / decode_first_stage
        里使用，不需要改动 trainer.py / sampler.py 任何代码。
      - state_dict 只包含 encoder. / decoder. / quant_conv. / post_quant_conv.
        四类前缀的键，与"剔除 codebook 后微调保存"的连续权重文件的键完全对齐，
        因此可以被 ResShift 自带的 utils.util_net.reload_model 严格加载
        （reload_model 要求 model.state_dict() 里的每个 key 都能在 ckpt 里找到，
        这里不会再要求 ckpt 里存在 quantize.* ，因为本类根本没有这个子模块）。

    使用方式：把 config 里 autoencoder.target 从
        ldm.models.autoencoder.VQModelTorch
    换成
        ldm.models.autoencoder.VQModelTorchNoCodebook
    并把 autoencoder.ckpt_path 指向剔除 codebook 后微调得到的连续权重即可，
    ddconfig / embed_dim 等其余字段不用改（n_embed / remap / sane_index_shape
    这几个只跟 codebook 有关的参数会被接收但忽略，是为了兼容旧 yaml 不用删字段）。
    """
    def __init__(self,
                 ddconfig,
                 n_embed=None,          # 兼容旧 yaml 字段，本类不使用
                 embed_dim=3,
                 remap=None,            # 兼容旧 yaml 字段，本类不使用
                 rank=8,
                 lora_alpha=1.0,
                 lora_tune_decoder=False,
                 sane_index_shape=False,  # 兼容旧 yaml 字段，本类不使用
                 ):
        super().__init__()
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(rank=rank, lora_alpha=lora_alpha, lora_tune=lora_tune_decoder, **ddconfig)
        self.quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        return h

    def decode(self, h, force_not_quantize=True):
        if not force_not_quantize:
            # 本类没有 codebook，不存在"量化"这回事，收到 False 也按连续路径处理，
            # 只是提示一下，避免调用方以为真的做了离散化。
            print("[VQModelTorchNoCodebook] 警告：该模型不含 codebook，"
                  "force_not_quantize=False 不会生效，仍按连续隐向量处理。")
        quant = self.post_quant_conv(h)
        dec = self.decoder(quant)
        return dec


    def forward(self, input, force_not_quantize=True):
        h = self.encode(input)
        dec = self.decode(h, force_not_quantize)
        return dec
