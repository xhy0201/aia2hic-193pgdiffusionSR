"""
Pixel-space losses for the physics-constrained training scheme (paper Sec. 3.2).

All three functions take (B, C, H, W) tensors already decoded to pixel space
(same value range as ``micro_data['gt']``, i.e. asinh-normalized then
mean/std-normalized to roughly [-1, 1]) and return a per-sample tensor of shape
(B,), consistent with ``mean_flat`` used elsewhere in this codebase (so
per-timestep logging in ``log_step_train`` keeps working unchanged).

Paper correspondence
--------------------
3.2.1  charbonnier_loss              L_charb = 1/|Omega| sum rho(x0_hat - x_H),
                                     rho(e) = sqrt(e^2 + eps_I^2) - eps_I
3.2.2  gradient_consistency_loss     L_grad  = sum_s a_s * 1/|Omega_s| sum_p e_s,p,
                                     Gaussian(sigma_s) -> Sobel -> 2-D gradient
                                     magnitude error, valid region only
3.2.3  power_spectrum_loss           L_spec  = 1/(b_max-b_min+1) *
                                     sum_{b=b_min..b_max} | log(P_x(b)+eps_log)
                                                          - log(P_H(b)+eps_log) |

Notes / assumptions that the paper does not pin down
----------------------------------------------------
* Multi-channel inputs (the VQ decoder outputs 3 identical-ish channels for a
  single-band image) are averaged to one channel for the gradient and spectrum
  losses, i.e. the single-band intensity map the paper describes.
* Valid region (gradient loss): Gaussian smoothing and Sobel are applied with
  *no padding*, so the region contaminated by convolution edges is removed
  exactly. ``|Omega_valid^(s)|`` is then simply the number of remaining pixels.
* Valid region (Charbonnier): the dataset pipeline does not currently return a
  validity mask; pass ``mask`` (B,1,H,W or B,C,H,W, 1 = valid) if available.
  With ``mask=None`` the whole patch is used.
* Frequency axis: normalized cycles/pixel of the HR patch, 0..0.5 split into
  ``n_bins`` equal bins (0-indexed). With a 0.15"/px HR grid and a 0.6"/px AIA
  grid, bin 8 of 32 starts exactly at the AIA Nyquist frequency
  (0.833 cycles/arcsec). Pixels with radius > 0.5 cycles/pixel (square-grid
  corners) are excluded from the radial average.
* All losses are evaluated in float32 with autocast disabled (FFT / conv in
  fp16 would be inaccurate for eps ~ 1e-3 .. 1e-8).
"""

import math

import torch as th
import torch.nn.functional as F

try:  # inside the project
    from ldm.modules.diffusionmodules.util import mean_flat
except ImportError:  # standalone use / unit tests
    def mean_flat(tensor):
        return tensor.mean(dim=list(range(1, tensor.ndim)))


def _no_autocast(x):
    return th.autocast(device_type=x.device.type, enabled=False)


# ----------------------------------------------------------------------
# 1. Charbonnier intensity loss  (paper 3.2.1)
# ----------------------------------------------------------------------
def charbonnier_loss(pred, target, eps=1e-3, mask=None):
    """
    rho(e) = sqrt(e^2 + eps^2) - eps  (zero at e = 0), averaged over the valid
    region. ``eps`` is the paper's eps_I.
    """
    with _no_autocast(pred):
        e = pred.float() - target.float()
        rho = th.sqrt(e * e + eps * eps) - eps
        if mask is None:
            return mean_flat(rho)
        m = mask.to(rho.dtype).expand_as(rho)
        return (rho * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp(min=1.0)


# ----------------------------------------------------------------------
# 2. Multi-scale Gaussian-Sobel gradient consistency loss  (paper 3.2.2)
# ----------------------------------------------------------------------
_SOBEL_X = th.tensor([[-1., 0., 1.],
                      [-2., 0., 2.],
                      [-1., 0., 1.]])
_SOBEL_Y = _SOBEL_X.t().contiguous()


def _gaussian_kernel1d(sigma, device, dtype, truncate=3.0):
    radius = max(1, int(math.ceil(truncate * sigma)))
    x = th.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = th.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _gaussian_blur_valid(x, sigma):
    """Separable Gaussian smoothing, no padding (output shrinks by the radius)."""
    if sigma <= 0:
        return x
    c = x.shape[1]
    k = _gaussian_kernel1d(float(sigma), x.device, x.dtype)
    kh = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    kv = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.conv2d(x, kh, groups=c)
    return F.conv2d(x, kv, groups=c)


def _sobel_grad_valid(x):
    """Per-channel Sobel gradients, no padding (output shrinks by 1 px/side)."""
    c = x.shape[1]
    kx = _SOBEL_X.to(device=x.device, dtype=x.dtype).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    ky = _SOBEL_Y.to(device=x.device, dtype=x.dtype).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    return F.conv2d(x, kx, groups=c), F.conv2d(x, ky, groups=c)


def gradient_consistency_loss(pred, target, sigmas=(0.0, 1.0, 2.0), weights=None, eps=1e-3):
    """
    L_grad = sum_s a_s * mean_{p in Omega_valid^(s)} e_s,p

    e_s,p = sqrt( (gx - gHx)^2 + (gy - gHy)^2 + eps^2 ) - eps

    sigmas : Gaussian std of each scale (0 = no smoothing).
    weights: a_s, one per scale. None -> equal weights 1/S.
    eps    : the paper's eps_grad.
    """
    sigmas = list(sigmas)
    if weights is None:
        weights = [1.0 / len(sigmas)] * len(sigmas)
    weights = list(weights)
    assert len(weights) == len(sigmas), "gradient weights must match sigmas"

    with _no_autocast(pred):
        p = pred.float().mean(dim=1, keepdim=True)
        t = target.float().mean(dim=1, keepdim=True)
        total = 0.0
        for sigma, a_s in zip(sigmas, weights):
            p_s = _gaussian_blur_valid(p, sigma)
            t_s = _gaussian_blur_valid(t, sigma)
            gpx, gpy = _sobel_grad_valid(p_s)
            gtx, gty = _sobel_grad_valid(t_s)
            e = th.sqrt((gpx - gtx) ** 2 + (gpy - gty) ** 2 + eps ** 2) - eps
            total = total + a_s * mean_flat(e)
        return total


# ----------------------------------------------------------------------
# 3. Radial frequency consistency loss  (paper 3.2.3)
# ----------------------------------------------------------------------
_RADIAL_BIN_CACHE = {}
_R_MAX = 0.5  # cycles/pixel, axis Nyquist of the HR patch


def _radial_bins(h, w, n_bins, device):
    key = (h, w, n_bins, str(device))
    if key not in _RADIAL_BIN_CACHE:
        fy = th.fft.fftfreq(h, device=device)
        fx = th.fft.fftfreq(w, device=device)
        yy, xx = th.meshgrid(fy, fx, indexing='ij')
        r = th.sqrt(yy ** 2 + xx ** 2)
        valid = (r <= _R_MAX + 1e-6).reshape(-1)
        idx = th.clamp((r / _R_MAX * n_bins).long(), max=n_bins - 1).reshape(-1)
        counts = th.zeros(n_bins, device=device).scatter_add(
            0, idx, valid.to(th.float32)).clamp(min=1.0)
        _RADIAL_BIN_CACHE[key] = (idx, valid.to(th.float32), counts)
    return _RADIAL_BIN_CACHE[key]


def _hann_window_2d(h, w, device, dtype):
    wy = th.hann_window(h, periodic=False, device=device, dtype=dtype)
    wx = th.hann_window(w, periodic=False, device=device, dtype=dtype)
    return th.outer(wy, wx)


def _radial_power_profile(img, n_bins):
    """img: (B,H,W) float32 -> (B, n_bins) azimuthally averaged power (|F|^2 / HW)."""
    b, h, w = img.shape
    idx, valid, counts = _radial_bins(h, w, n_bins, img.device)
    img = img - img.mean(dim=(1, 2), keepdim=True)
    img = img * _hann_window_2d(h, w, img.device, img.dtype)
    spec = th.fft.fft2(img)
    power = (spec.real ** 2 + spec.imag ** 2) / float(h * w)      # (B,H,W)
    flat = power.reshape(b, -1) * valid.unsqueeze(0)
    prof = th.zeros(b, n_bins, device=img.device, dtype=img.dtype).scatter_add(
        1, idx.unsqueeze(0).expand(b, -1), flat)
    return prof / counts.unsqueeze(0)


def power_spectrum_loss(pred, target, n_bins=32, band=(8, 24), eps_log=1e-8):
    """
    Mean absolute difference of the log radial power spectra over the effective
    band [b_min, b_max] (inclusive, 0-indexed bins).

    n_bins : B, number of radial bins over 0..0.5 cycles/pixel.
    band   : (b_min, b_max); None -> all bins.
    eps_log: the paper's eps_log (numerical floor inside the logarithm).
    """
    if band is None:
        b0, b1 = 0, n_bins - 1
    else:
        b0, b1 = int(band[0]), int(band[1])
    if not (0 <= b0 <= b1 < n_bins):
        raise ValueError(f"invalid band {band} for n_bins={n_bins}")

    with _no_autocast(pred):
        p = _radial_power_profile(pred.float().mean(dim=1), n_bins)[:, b0:b1 + 1]
        t = _radial_power_profile(target.float().mean(dim=1), n_bins)[:, b0:b1 + 1]
        return (th.log(p + eps_log) - th.log(t + eps_log)).abs().mean(dim=1)
