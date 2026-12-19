# PGDiffusion: AIA → Hi-C Super-Resolution (×4)

Input: AIA 193 Å (0.6″). Output: Hi-C resolution (0.15″). Training patch sizes are 48×48 (LR) and 192×192 (HR).

## 1. Environment

```bash
conda create -n pgdiffusion python=3.10
conda activate pgdiffusion
pip install -r requirements.txt
pip install aiapy          # Required only when inference.degradation.mode=aiapy
```

Execute all commands below from the project root directory.

## 2. Data and Weights Preparation

```
data/
├── train/
│   ├── hic_192/    # Hi-C 192×192 FITS
│   └── aia_48/     # AIA 48×48 FITS, with filenames matching HR
└── val/
    ├── hic_192/
    └── aia_48/
weights/
└── autoencoder_vq_f4.pth    # Initial checkpoint for VQGAN fine-tuning
```

## 3. Required TODOs Before Running

The `TODO` entries in the configuration files are placeholders and will raise errors if not replaced.

| Parameter (YAML path) | Description | How to determine |
| --- | --- | --- |
| `data.train.params.lo` | Lower normalization bound (AIA scale, DN/s) | Computed from training data statistics |
| `data.train.params.hi` | Upper normalization bound (AIA scale, DN/s); must be greater than `lo` | Computed from training data statistics |
| `data.train.params.hr_k` | Scaling factor from Hi-C to AIA scale; cannot be 0 | Determined by cross-calibration of paired data |
| `data.train.params.lr_exptime` | AIA exposure time | Set to `1` for DN/s inputs, or the exposure time (s) for DN inputs |
| `data.train.params.hr_exptime` | Hi-C exposure time | Set to `1` for DN/s inputs, or the exposure time (s) for DN inputs |
| `diffusion.params.scale_factor` | VQGAN latent scaling factor | `recommended_scale_factor` from Step 4.2 |

This repository **does not** include scripts to compute `lo`, `hi`, or `hr_k`; these values must be calculated separately.

Required fields for each configuration file:

| Configuration file | Purpose | `lo` `hi` `hr_k` | Exposure time | `scale_factor` |
| --- | --- | :---: | :---: | :---: |
| `configs/sun_aia2hic_vqgan.yaml` | VQGAN fine-tuning and calibration | Required | Required | N/A |
| `configs/sun_aia2hic_phys.yaml` | Diffusion training and standard inference | Required | Required | Required |
| `configs/sun_aia2hic_phys_2024.yaml` | 2024 data inference | Required | Required | Required |

The values of `lo`, `hi`, `hr_k`, `asinh_beta`, `mean`, and `std` must be **identical** across all three files. Set exposure times according to the data processed by each configuration: the `vqgan` and `phys` configs share the same training data and should match, whereas the `2024` config should match the 2024 input data. `data.val` references the training parameters via `${data.train.params.*}`, so no duplicate entries are needed.

### Setting Exposure Times

The code converts inputs to DN/s using `raw / t`, evaluated separately for AIA and Hi-C:

| FITS pixel unit | Value to set |
| --- | --- |
| DN/s | `1` |
| DN | Exposure time of the data (in seconds) |

If files within the same directory have varying exposure times, a single constant cannot be used. Choose one of the following options:

- Provide `exptime_csv` (columns: `name,lr_exptime,hr_exptime`). Values in the CSV take precedence over constants.
- Set `use_header_exptime: true` and set the corresponding exposure time to `null` to read from the FITS header keyword `EXPTIME`. This applies only to DN data; when the inference output unit is `dn`, the Hi-C exposure time is not read from the header.

Normalization formula (`t` denotes exposure time):

```
x = k · (raw / t)                # Fixed k=1 for AIA; hr_k for Hi-C
s = (x - lo) / (hi - lo)
y = asinh(s / β) / asinh(1 / β)  # β = asinh_beta
network_input = (y - mean) / std
```

## 4. Workflow

### 4.1 Fine-tune VQGAN

```bash
python finetune_vqgan_full.py \
    --config configs/sun_aia2hic_vqgan.yaml \
    --out_dir vqgan_phys_out
```

This outputs `vqgan_phys_out/vqgan_full_best.pth` and a reconstruction comparison plot `recon_compare.png`.
Optional arguments: `--init_ckpt`, `--device`, `--seed`.

### 4.2 Calibrate `scale_factor`

```bash
python calibrate_scale_factor_vqgan.py \
    --cfg_path configs/sun_aia2hic_vqgan.yaml \
    --vae_ckpt vqgan_phys_out/vqgan_full_best.pth \
    --outdir scale_factor_calib_phys
```

The validation set is used by default. Copy `recommended_scale_factor` from `scale_factor_calib_phys/scale_factor_calibration.json` into both `phys` configuration files.

### 4.3 Train the Diffusion Model

Single GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --cfg_path configs/sun_aia2hic_phys.yaml \
    --save_dir experiments/sun_aia2hic_phys
```

Multi-GPU (example with 4 GPUs):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 main.py \
    --cfg_path configs/sun_aia2hic_phys.yaml \
    --save_dir experiments/sun_aia2hic_phys
```

On multi-GPU machines, running `python main.py` directly will fail with a missing `LOCAL_RANK` error. Please specify a single GPU or use `torchrun`.

Outputs are saved under `experiments/sun_aia2hic_phys/<timestamp>/`, where `ckpts/` stores model checkpoints and `ema_ckpts/` stores EMA checkpoints.

To resume training, pass the path to a `.pth` file in `ckpts/` via `--resume`:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --cfg_path configs/sun_aia2hic_phys.yaml \
    --resume experiments/sun_aia2hic_phys/<timestamp>/ckpts/model_5000.pth
```

### 4.4 Standard Inference

```bash
python inference_switchfitsp.py \
    -i <AIA FITS file or directory> \
    -o results \
    --cfg_path configs/sun_aia2hic_phys.yaml \
    --ckpt_path experiments/sun_aia2hic_phys/<timestamp>/ema_ckpts/ema_model_60000.pth
```

### 4.5 2024 Data Inference (with Sensitivity Degradation Correction)

```bash
python inference_switchfitsp_2024.py \
    -i <2024 AIA FITS file or directory> \
    -o results_2024 \
    --cfg_path configs/sun_aia2hic_phys_2024.yaml \
    --ckpt_path experiments/sun_aia2hic_phys/<timestamp>/ema_ckpts/ema_model_60000.pth
```

`--cfg_path` must be specified explicitly because this script defaults to `sun_aia2hic_phys.yaml`, which does not contain degradation parameters.

Both inference scripts support `--vqgan_ckpt` to override the VQGAN checkpoint path in the configuration file.

## 5. Other Parameters to Verify

These parameters have default values, but depend on your specific data or hardware.

| Parameter | Default | Notes |
| --- | --- | --- |
| `hr_dir` / `lr_dir` | `data/...` | Example paths; replace with your actual data directories |
| `vqgan_finetune.init_ckpt` | `weights/autoencoder_vq_f4.pth` | Initial checkpoint for fine-tuning |
| `autoencoder.ckpt_path` | `vqgan_phys_out/vqgan_full_best.pth` | Update if `--out_dir` is changed |
| `train.batch` | `[32, 4]` | Total training batch size and validation batch size |
| `train.microbatch` | 16 | Samples per forward pass per GPU; reduce if out of memory |
| `inference.batch_size` | 128 | Reduce if out of memory |
| `inference.stride` | 8 | Sliding-window stride; smaller values are smoother but slower |
| `inference.out_unit` | See config | `dn_per_s` (AIA scale), `hic_dn_per_s` (native Hi-C DN/s), or `dn` |

Under `inference.degradation` in the 2024 config, `f_train` and `d_fixed` must be filled in manually:

| Parameter | Config value | Notes |
| --- | --- | --- |
| `f_train` | `TODO` | Median D(t) over the training period; required when correction is enabled |
| `mode` | `fixed` | `fixed`, `aiapy`, or `csv` |
| `d_fixed` | `TODO` | Target frame D(t); required only in `fixed` mode |
| `d_csv` | `null` | Per-file table for `csv` mode, with columns `name,d` |
| `restore_on_output` | `true` | Restores outputs to the sensitivity at the time of observation |

## Acknowledgments and License

This study is supported by the National Natural Science Foundation of China (NSFC) under grant Nos. 12673123 and 12163004, and the Yunnan Fundamental Research Projects under grant No. 202501AT070299. The SDO/AIA data are courtesy of NASA/SDO and the AIA science team. We acknowledge the High-Resolution Coronal Imager (Hi-C) instrument team for making the flight data publicly available; MSFC/NASA led the mission with partners including the Smithsonian Astrophysical Observatory, the University of Central Lancashire, and the Lockheed Martin Solar and Astrophysics Laboratory.

Code and data are available at <https://github.com/xhy0201/aia2hic-193pgdiffusionSR> under a CC0 1.0 License.
