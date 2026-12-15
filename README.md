# PGDiffusion：AIA → Hi-C 超分辨率（×4）

输入 AIA 193 Å（0.6″），输出 Hi-C 分辨率（0.15″）。训练块大小为 LR 48×48、HR 192×192。

## 1. 环境

```bash
conda create -n pgdiffusion python=3.10
conda activate pgdiffusion
pip install -r requirements.txt
pip install aiapy          # 仅当 inference.degradation.mode=aiapy 时需要
```

以下命令均在项目根目录执行。

## 2. 数据与权重准备

```
data/
├── train/
│   ├── hic_192/    # Hi-C 192×192 FITS
│   └── aia_48/     # AIA 48×48 FITS，与 HR 同名
└── val/
    ├── hic_192/
    └── aia_48/
weights/
└── autoencoder_vq_f4.pth    # VQGAN 微调起点权重
```

起点权重可从 [ResShift Releases](https://github.com/zsyOAOA/ResShift/releases) 下载。

## 3. 运行前必须填写的 TODO

配置中的 `TODO` 是占位符，不替换会报错。

| 参数（yaml 路径） | 含义 | 如何确定 |
| --- | --- | --- |
| `data.train.params.lo` | 归一化下界（AIA 标度，DN/s） | 由训练数据统计 |
| `data.train.params.hi` | 归一化上界（AIA 标度，DN/s），须大于 `lo` | 由训练数据统计 |
| `data.train.params.hr_k` | Hi-C → AIA 标度的缩放系数，不能为 0 | 由配对数据交叉定标 |
| `data.train.params.lr_exptime` | AIA 曝光时间 | 输入为 DN/s 填 `1`，输入为 DN 填曝光时间（秒） |
| `data.train.params.hr_exptime` | Hi-C 曝光时间 | 输入为 DN/s 填 `1`，输入为 DN 填曝光时间（秒） |
| `diffusion.params.scale_factor` | VQGAN 隐变量缩放因子 | 第 4.2 步的 `recommended_scale_factor` |

仓库**不包含** `lo`、`hi`、`hr_k` 的统计脚本，需自行计算。

各配置文件需要填写的项：

| 配置文件 | 用途 | `lo` `hi` `hr_k` | 曝光时间 | `scale_factor` |
| --- | --- | :---: | :---: | :---: |
| `configs/sun_aia2hic_vqgan.yaml` | VQGAN 微调、标定 | 需填 | 需填 | 无此项 |
| `configs/sun_aia2hic_phys.yaml` | 扩散训练、常规推理 | 需填 | 需填 | 需填 |
| `configs/sun_aia2hic_phys_2024.yaml` | 2024 数据推理 | 需填 | 需填 | 需填 |

三个文件中的 `lo`、`hi`、`hr_k`、`asinh_beta`、`mean`、`std` 必须**完全一致**。曝光时间按各自实际处理的数据填写：`vqgan` 与 `phys` 配置使用同一批训练数据，应保持一致；`2024` 配置按 2024 年输入数据填写。`data.val` 通过 `${data.train.params.*}` 引用训练集参数，无需重复填写。

### 曝光时间怎么填

代码按 `raw / t` 把输入换算为 DN/s，AIA 和 Hi-C 分别判断：

| FITS 像素单位 | 填写值 |
| --- | --- |
| DN/s | `1` |
| DN | 该数据的曝光时间（秒） |

同一目录内各文件曝光时间不同时，不能只填一个常数，可任选一种方式：

- 提供 `exptime_csv`（列名 `name,lr_exptime,hr_exptime`），CSV 中的值优先于常数。
- 设 `use_header_exptime: true`，并把对应的曝光时间设为 `null`，从 FITS 头 `EXPTIME` 读取。仅用于 DN 数据；推理输出为 `dn` 时，Hi-C 曝光时间不会从文件头读取。

归一化公式（`t` 为曝光时间）：

```
x = k · (raw / t)                # AIA 固定 k=1；Hi-C 用 hr_k
s = (x - lo) / (hi - lo)
y = asinh(s / β) / asinh(1 / β)  # β = asinh_beta
网络输入 = (y - mean) / std
```

## 4. 运行步骤

### 4.1 微调 VQGAN

```bash
python finetune_vqgan_full.py \
    --config configs/sun_aia2hic_vqgan.yaml \
    --out_dir vqgan_phys_out
```

输出 `vqgan_phys_out/vqgan_full_best.pth` 和重建对比图 `recon_compare.png`。
可选参数：`--init_ckpt`、`--device`、`--seed`。

### 4.2 标定 scale_factor

```bash
python calibrate_scale_factor_vqgan.py \
    --cfg_path configs/sun_aia2hic_vqgan.yaml \
    --vae_ckpt vqgan_phys_out/vqgan_full_best.pth \
    --outdir scale_factor_calib_phys
```

默认使用验证集。将 `scale_factor_calib_phys/scale_factor_calibration.json` 中的
`recommended_scale_factor` 填入两个 `phys` 配置。

### 4.3 训练扩散模型

单卡：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --cfg_path configs/sun_aia2hic_phys.yaml \
    --save_dir experiments/sun_aia2hic_phys
```

多卡（示例为 4 卡）：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 main.py \
    --cfg_path configs/sun_aia2hic_phys.yaml \
    --save_dir experiments/sun_aia2hic_phys
```

机器上有多张卡时，直接用 `python main.py` 会因缺少 `LOCAL_RANK` 报错，请指定单卡或使用 `torchrun`。

结果保存在 `experiments/sun_aia2hic_phys/<启动时间>/`，其中 `ckpts/` 为模型权重，`ema_ckpts/` 为 EMA 权重。

断点续训时，`--resume` 后须给出 `ckpts/` 中的 `.pth` 路径：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --cfg_path configs/sun_aia2hic_phys.yaml \
    --resume experiments/sun_aia2hic_phys/<启动时间>/ckpts/model_5000.pth
```

### 4.4 常规推理

```bash
python inference_switchfitsp.py \
    -i <AIA FITS 文件或文件夹> \
    -o results \
    --cfg_path configs/sun_aia2hic_phys.yaml \
    --ckpt_path experiments/sun_aia2hic_phys/<启动时间>/ema_ckpts/ema_model_60000.pth
```

### 4.5 2024 数据推理（含灵敏度衰减修正）

```bash
python inference_switchfitsp_2024.py \
    -i <2024 年 AIA FITS 文件或文件夹> \
    -o results_2024 \
    --cfg_path configs/sun_aia2hic_phys_2024.yaml \
    --ckpt_path experiments/sun_aia2hic_phys/<启动时间>/ema_ckpts/ema_model_60000.pth
```

必须显式指定 `--cfg_path`，因为该脚本默认读取的是不含衰减参数的 `sun_aia2hic_phys.yaml`。

两个推理脚本都可用 `--vqgan_ckpt` 覆盖配置中的 VQGAN 权重。

## 5. 其他需要按实际情况检查的参数

这些参数已有默认值，但与数据或硬件有关。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `hr_dir` / `lr_dir` | `data/...` | 示例路径，改为实际数据目录 |
| `vqgan_finetune.init_ckpt` | `weights/autoencoder_vq_f4.pth` | 微调起点权重 |
| `autoencoder.ckpt_path` | `vqgan_phys_out/vqgan_full_best.pth` | 更改 `--out_dir` 后需同步修改 |
| `train.batch` | `[32, 4]` | 训练总 batch、验证 batch |
| `train.microbatch` | 16 | 单卡单次前向的样本数，显存不足时调小 |
| `inference.batch_size` | 128 | 显存不足时调小 |
| `inference.stride` | 8 | 滑窗步长，越小越平滑但越慢 |
| `inference.out_unit` | 见配置 | `dn_per_s`（AIA 标度）、`hic_dn_per_s`（Hi-C 原生 DN/s）或 `dn` |

2024 配置的 `inference.degradation` 中，`f_train` 和 `d_fixed` 需自行填写：

| 参数 | 配置值 | 说明 |
| --- | --- | --- |
| `f_train` | `TODO` | 训练期 D(t) 中位数；启用修正时必填 |
| `mode` | `fixed` | `fixed`、`aiapy` 或 `csv` |
| `d_fixed` | `TODO` | 目标帧的 D(t)；仅 `fixed` 模式需要 |
| `d_csv` | `null` | `csv` 模式的逐文件表，列名为 `name,d` |
| `restore_on_output` | `true` | 输出还原到观测当时的灵敏度 |

## 致谢与许可

本项目基于 [ResShift](https://github.com/zsyOAOA/ResShift)（Yue et al., NeurIPS 2023）修改，
遵循 S-Lab License 1.0（仅限非商业用途），见 [LICENSE](LICENSE)。
部分代码来自 [improved-diffusion](https://github.com/openai/improved-diffusion)、
[latent-diffusion](https://github.com/CompVis/latent-diffusion) 和 [BasicSR](https://github.com/XPixelGroup/BasicSR)。
