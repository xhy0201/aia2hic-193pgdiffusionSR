# -*- coding:utf-8 -*-
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from astropy.io import fits as astrofits
    HAS_ASTROPY = True
except ImportError:
    HAS_ASTROPY = False


def create_dataset(dataset_config):
    if dataset_config['type'] == 'fits_paired_sr_phys':
        dataset = FITSPairedDataSRPhys(**dataset_config['params'])
    elif dataset_config['type'] == 'fits_paired_sr_phys_val':
        dataset = FITSPairedDataSRPhysVal(**dataset_config['params'])
    else:
        raise NotImplementedError(dataset_config['type'])

    return dataset


_PHYS_FITS_EXTS = ('.fits', '.fit', '.fts')


def _read_fits_phys(path):
    if not HAS_ASTROPY:
        raise ImportError("astropy is required to read FITS files. pip install astropy")
    with astrofits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is None:
                continue
            data = np.asarray(hdu.data, dtype=np.float64)
            if data.ndim == 3:
                data = data[0]
            if data.ndim != 2:
                raise ValueError(f"Unsupported FITS dimensionality {data.ndim}D: {path}")
            return data, hdu.header.copy()
    raise ValueError(f"No image data found in FITS file: {path}")


def _list_fits_phys(folder, im_exts, recursive):
    exts = set()
    for e in ([im_exts] if isinstance(im_exts, str) else im_exts):
        e = str(e).lower()
        exts.add(e if e.startswith('.') else '.' + e)
    p = Path(folder)
    if not p.is_dir():
        raise FileNotFoundError(f"Directory not found: {folder}")
    it = p.rglob('*') if recursive else p.glob('*')
    files = sorted(str(f) for f in it if f.suffix.lower() in exts)
    if len(files) == 0:
        raise RuntimeError(f"No FITS files found in {folder} with extensions {sorted(exts)}")
    return files


def _find_partner_phys(name, folder):
    cand = Path(folder) / name
    if cand.exists():
        return str(cand)
    stem = Path(name).stem
    for ext in _PHYS_FITS_EXTS:
        c = Path(folder) / (stem + ext)
        if c.exists():
            return str(c)
    raise FileNotFoundError(f"No partner for {name} in {folder} (LR/HR must share file names)")


class FITSPairedDataSRPhys(Dataset):
    is_train = True

    def __init__(
            self,
            hr_dir: str,
            lr_dir: str,
            sf: int                 = None,
            stats_json: str         = None,
            lo: float               = None,
            hi: float               = None,
            asinh_beta: float       = None,
            mean: float             = None,
            std: float              = None,
            lr_exptime: float       = None,
            hr_exptime: float       = None,
            exptime_csv: str        = None,
            use_header_exptime: bool = None,
            lr_k: float             = None,
            hr_k: float             = None,
            use_aug: bool           = False,
            im_exts                 = ('fits', 'fit', 'fts'),
            hr_size: int            = None,
            lr_size: int            = None,
            length: int             = None,
            need_path: bool         = False,
            recursive: bool         = False,
            ):
        super().__init__()

        st = {}
        if stats_json:
            with open(stats_json, 'r', encoding='utf-8') as f:
                st = json.load(f)

        def pick(v, key, default=None):
            if v is not None:
                return v
            return st.get(key, default)

        self.lo   = pick(lo, 'lo')
        self.hi   = pick(hi, 'hi')
        if self.lo is None or self.hi is None:
            raise ValueError("lo/hi are required: give them in yaml or via stats_json")
        self.lo, self.hi = float(self.lo), float(self.hi)
        if not self.hi > self.lo:
            raise ValueError(f"Need hi > lo, got lo={self.lo}, hi={self.hi}")
        self.beta = float(pick(asinh_beta, 'beta', 0.12))
        if self.beta <= 0:
            raise ValueError("asinh_beta must be > 0")
        self.net_mean = float(pick(mean, 'net_mean', 0.5))
        self.net_std  = float(pick(std,  'net_std',  0.5))
        self.sf   = int(pick(sf, 'sf', 4))
        self.lr_k = float(pick(lr_k, 'lr_k', 1.0))
        self.hr_k = float(pick(hr_k, 'hr_k', 1.0))
        if self.lr_k == 0 or self.hr_k == 0:
            raise ValueError("k must be non-zero")
        self._denom = float(np.arcsinh(1.0 / self.beta))
        self._fill  = (0.0 - self.net_mean) / self.net_std

        self.exp_default = {
            'lr': pick(lr_exptime, 'lr_exptime'),
            'hr': pick(hr_exptime, 'hr_exptime'),
        }
        self.use_header_exptime = bool(pick(use_header_exptime, 'use_header_exptime', False))
        csv_path = pick(exptime_csv, 'exptime_csv')
        self.exp_table = {}
        if csv_path:
            with open(csv_path, newline='', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    name = row['name'].strip()
                    entry = {}
                    for which in ('lr', 'hr'):
                        v = row.get(f'{which}_exptime', '')
                        if v is not None and str(v).strip() != '':
                            entry[which] = float(v)
                    self.exp_table[name] = entry
                    self.exp_table[Path(name).stem] = entry

        file_paths_all = _list_fits_phys(hr_dir, im_exts, recursive)
        self.file_paths_all = file_paths_all
        self.length = length
        self.file_paths = self._select(file_paths_all, length)

        self.hr_dir, self.lr_dir = hr_dir, lr_dir
        self.hr_size, self.lr_size = hr_size, lr_size
        self.use_aug = bool(use_aug) and self.is_train
        self.need_path = need_path

    def _select(self, files, length):
        if length is None:
            return files
        return random.sample(files, min(int(length), len(files)))


    def __len__(self):
        return len(self.file_paths)

    def _exptime(self, name, which, header):
        entry = self.exp_table.get(name) or self.exp_table.get(Path(name).stem)
        if entry and which in entry:
            t = entry[which]
        elif self.exp_default[which] is not None:
            t = float(self.exp_default[which])
        elif self.use_header_exptime and header is not None and 'EXPTIME' in header:
            t = float(header['EXPTIME'])
        else:
            raise ValueError(
                f"No {which} exposure time for {name}: set {which}_exptime in yaml, "
                f"give exptime_csv, or enable use_header_exptime")
        if not (t > 0 and np.isfinite(t)):
            raise ValueError(f"Invalid {which} exposure time for {name}: {t}")
        return t

    def _normalize(self, x_raw, t_exp, k):
        x_rate = k * (x_raw / t_exp)
        x_s = (x_rate - self.lo) / (self.hi - self.lo)
        y = np.arcsinh(x_s / self.beta) / self._denom
        y = (y - self.net_mean) / self.net_std
        y[~np.isfinite(y)] = self._fill
        return y

    def _load_pair(self, index):
        hr_path = self.file_paths[index]
        name = Path(hr_path).name
        lr_path = _find_partner_phys(name, self.lr_dir)
        hr_raw, hr_hdr = _read_fits_phys(hr_path)
        lr_raw, lr_hdr = _read_fits_phys(lr_path)
        sf = self.sf
        if hr_raw.shape[0] != lr_raw.shape[0] * sf or hr_raw.shape[1] != lr_raw.shape[1] * sf:
            raise ValueError(f"{name}: HR {hr_raw.shape} is not {sf}x LR {lr_raw.shape}")
        if self.hr_size is not None and hr_raw.shape != (self.hr_size, self.hr_size):
            raise ValueError(f"{name}: HR shape {hr_raw.shape}, expected {self.hr_size}")
        if self.lr_size is not None and lr_raw.shape != (self.lr_size, self.lr_size):
            raise ValueError(f"{name}: LR shape {lr_raw.shape}, expected {self.lr_size}")
        t_hr = self._exptime(name, 'hr', hr_hdr)
        t_lr = self._exptime(name, 'lr', lr_hdr)
        y_hr = self._normalize(hr_raw, t_hr, self.hr_k)
        y_lr = self._normalize(lr_raw, t_lr, self.lr_k)
        return y_lr, y_hr, hr_path

    def __getitem__(self, index):
        y_lr, y_hr, hr_path = self._load_pair(index)

        if self.use_aug:
            kk = random.randint(0, 3)
            y_lr, y_hr = np.rot90(y_lr, kk), np.rot90(y_hr, kk)
            if random.random() < 0.5:
                y_lr, y_hr = y_lr[:, ::-1], y_hr[:, ::-1]

        lq = torch.from_numpy(np.ascontiguousarray(y_lr, dtype=np.float32))[None].repeat(3, 1, 1)
        gt = torch.from_numpy(np.ascontiguousarray(y_hr, dtype=np.float32))[None].repeat(3, 1, 1)
        out = {'lq': lq, 'gt': gt}
        if self.need_path:
            out['path'] = hr_path
        return out


class FITSPairedDataSRPhysVal(FITSPairedDataSRPhys):
    is_train = False

    def _select(self, files, length):
        return files if length is None else files[:int(length)]
