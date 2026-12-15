# PGDiffusion：AIA → Hi-C 超分辨率（×4）

## 环境

```bash
pip install -r requirements.txt
```

## 主要文件

| 文件 | 用途 |
| --- | --- |
| `finetune_vqgan_full.py` | 微调 VQGAN |
| `calibrate_scale_factor_vqgan.py` | 标定 `scale_factor` |
| `main.py` | 训练扩散模型 |
| `inference_switchfitsp.py` / `inference_switchfitsp_2024.py` | FITS 推理 |
| `configs/` | 配置文件 |

## 致谢与许可

本项目基于 [ResShift](https://github.com/zsyOAOA/ResShift)（Yue et al., NeurIPS 2023）修改，
遵循 S-Lab License 1.0（仅限非商业用途），见 [LICENSE](LICENSE)。
部分代码来自 [improved-diffusion](https://github.com/openai/improved-diffusion)、
[latent-diffusion](https://github.com/CompVis/latent-diffusion) 和 [BasicSR](https://github.com/XPixelGroup/BasicSR)。
