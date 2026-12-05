"""Spectral grids, broadening, resampling, physics-informed augmentation and region masks.

All spectra in this package live on an explicit wavenumber axis (cm^-1). Nothing downstream
assumes that index i means the same wavenumber in two different datasets; the axis travels
with the data. This is what makes the physical positional encoding (models.PhysicalPE)
meaningful and testable.
"""
from __future__ import annotations

import numpy as np

# Canonical working grid: 500-4000 cm^-1 in 4 cm^-1 bins (875 bin centres).
GRID_LO, GRID_HI, GRID_STEP = 500.0, 4000.0, 4.0

# Physically motivated spectral regions used for band-resolved error analysis.
#   R1: fingerprint, delocalised skeletal modes (needs global topology)
#   R2: multiple-bond stretches (C=O, C=C, C=N, C#N, C#C): local group frequencies
#   R3: X-H stretches (C-H, N-H, O-H): the most local modes
REGIONS = {
    "R1_fingerprint": (500.0, 1500.0),
    "R2_multiple_bond": (1500.0, 2500.0),
    "R3_XH_stretch": (2500.0, 4000.0),
}


def make_grid(lo: float = GRID_LO, hi: float = GRID_HI, step: float = GRID_STEP) -> np.ndarray:
    """Bin centres lo+step/2 ... hi-step/2."""
    return np.arange(lo + step / 2.0, hi, step, dtype=np.float64)


def grid_edges(grid: np.ndarray) -> np.ndarray:
    step = np.diff(grid)
    if not np.allclose(step, step[0]):
        mid = (grid[1:] + grid[:-1]) / 2
        return np.concatenate([[grid[0] - step[0] / 2], mid, [grid[-1] + step[-1] / 2]])
    s = step[0]
    return np.concatenate([grid - s / 2.0, [grid[-1] + s / 2.0]])


def region_mask(grid: np.ndarray, region: str) -> np.ndarray:
    lo, hi = REGIONS[region]
    return (grid >= lo) & (grid < hi)


def lorentzian_broaden(freqs: np.ndarray, intens: np.ndarray, grid: np.ndarray,
                       fwhm: float = 10.0, scale: float = 1.0) -> np.ndarray:
    """Stick spectrum -> continuous spectrum on `grid` (area-normalised Lorentzians).

    freqs in cm^-1 (harmonic), intens >= 0 (IR intensity or Raman activity),
    `scale` multiplies the frequencies (empirical scaling factor)."""
    freqs = np.asarray(freqs, dtype=np.float64) * scale
    intens = np.clip(np.asarray(intens, dtype=np.float64), 0.0, None)
    keep = (freqs > grid[0] - 10 * fwhm) & (freqs < grid[-1] + 10 * fwhm) & (intens > 0)
    freqs, intens = freqs[keep], intens[keep]
    if freqs.size == 0:
        return np.zeros_like(grid)
    g = fwhm / 2.0
    lor = (g / np.pi) / ((grid[None, :] - freqs[:, None]) ** 2 + g ** 2)
    return (intens[:, None] * lor).sum(0)


def bin_average(spec: np.ndarray, src_grid: np.ndarray, dst_grid: np.ndarray) -> np.ndarray:
    """Area-preserving down-sampling: mean of source points inside each destination bin.
    Works on (..., n_src) arrays. Destination bins with no source point are linearly
    interpolated (only happens when dst is finer than src)."""
    from scipy import sparse
    spec = np.asarray(spec, dtype=np.float64)
    shape = spec.shape
    flat = spec.reshape(-1, shape[-1])
    edges = grid_edges(dst_grid)
    idx = np.searchsorted(edges, src_grid, side="right") - 1
    valid = (idx >= 0) & (idx < len(dst_grid))
    cnt = np.bincount(idx[valid], minlength=len(dst_grid)).astype(np.float64)
    rows = np.nonzero(valid)[0]
    w = 1.0 / np.maximum(cnt[idx[valid]], 1.0)
    A = sparse.csr_matrix((w, (rows, idx[valid])), shape=(len(src_grid), len(dst_grid)))
    o = np.asarray(flat @ A)
    empty = cnt == 0
    if empty.any():
        inside = empty & (dst_grid >= src_grid.min()) & (dst_grid <= src_grid.max())
        if inside.any():
            for j in range(o.shape[0]):
                o[j, inside] = np.interp(dst_grid[inside], src_grid, flat[j])
    return o.reshape(shape[:-1] + (len(dst_grid),))


def normalize_area(spec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    s = np.clip(spec, 0, None)
    return s / (s.sum(-1, keepdims=True) + eps)


def normalize_max(spec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    s = np.clip(spec, 0, None)
    return s / (s.max(-1, keepdims=True) + eps)


# ----------------------------------------------------------------------------------------
# Physics-informed augmentation (used to make DFT-trained encoders robust to experiment).
# Each transform maps a max-normalised spectrum on `grid` to another one on the same grid.
# ----------------------------------------------------------------------------------------
class PhysicsAugment:
    """Random, physically interpretable perturbations of a computed spectrum.

    * frequency scaling   nu -> s*nu, s ~ U(s_lo, s_hi)   (harmonic DFT overestimates
                          frequencies; B3LYP scale factors are typically ~0.96-0.97)
    * extra broadening    Lorentzian kernel, FWHM ~ U(0, w_max) cm^-1 (condensed phase)
    * intensity jitter    multiplicative smooth random field exp(N(0, sigma) smoothed)
    * baseline            Raman fluorescence-like smooth background (Raman only)
    * noise               additive Gaussian, SNR ~ U(snr_lo, snr_hi)
    """

    def __init__(self, grid: np.ndarray, p: float = 0.8, s_lo: float = 0.95, s_hi: float = 1.0,
                 w_max: float = 15.0, jitter_sigma: float = 0.25, baseline_amp: float = 0.3,
                 snr_lo: float = 20.0, snr_hi: float = 200.0, raman: bool = True, seed: int | None = None):
        self.grid = grid
        self.p = p
        self.s_lo, self.s_hi, self.w_max = s_lo, s_hi, w_max
        self.jitter_sigma, self.baseline_amp = jitter_sigma, baseline_amp
        self.snr_lo, self.snr_hi, self.raman = snr_lo, snr_hi, raman
        self.rng = np.random.default_rng(seed)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.rng.random() > self.p:
            return x
        g, rng = self.grid, self.rng
        y = x.astype(np.float64)
        # 1) frequency scaling: y_new(nu) = y(nu / s)
        s = rng.uniform(self.s_lo, self.s_hi)
        y = np.interp(g / s, g, y, left=0.0, right=0.0)
        # 2) extra Lorentzian broadening
        w = rng.uniform(0.0, self.w_max)
        if w > 1.0:
            step = g[1] - g[0]
            half = int(np.ceil(5 * w / step))
            k = np.arange(-half, half + 1) * step
            ker = (w / 2) / np.pi / (k ** 2 + (w / 2) ** 2)
            y = np.convolve(y, ker / ker.sum(), mode="same")
        # 3) smooth multiplicative intensity jitter
        if self.jitter_sigma > 0:
            z = rng.normal(0, self.jitter_sigma, size=len(g))
            ker = np.exp(-0.5 * (np.arange(-60, 61) / 20.0) ** 2)
            z = np.convolve(z, ker / ker.sum() * np.sqrt(len(ker) / 3.0), mode="same")
            y = y * np.exp(z)
        y = normalize_max(y)
        # 4) fluorescence-like baseline (Raman)
        if self.raman and self.baseline_amp > 0:
            t = (g - g[0]) / (g[-1] - g[0])
            a = rng.uniform(0, self.baseline_amp)
            c = rng.uniform(-1, 1, size=3)
            base = a * np.clip(1 + c[0] * t + c[1] * t ** 2 + c[2] * t ** 3, 0, None)
            y = y + base
        # 5) additive noise
        snr = rng.uniform(self.snr_lo, self.snr_hi)
        y = y + rng.normal(0, 1.0 / snr, size=len(g))
        return normalize_max(np.clip(y, 0, None)).astype(np.float32)


# ----------------------------------------------------------------------------------------
# Tokenisation into fixed-width wavenumber windows with explicit physical centres.
# ----------------------------------------------------------------------------------------
def tokenize_spectrum(spec: np.ndarray, src_grid: np.ndarray, window: float = 20.0,
                      points_per_window: int = 5, lo: float = GRID_LO, hi: float = GRID_HI,
                      drop_unmeasured: bool = True):
    """Split a spectrum into windows of `window` cm^-1 between lo and hi.

    Returns (values [n_tok, ppw] float32, centres [n_tok] float32, measured [n_tok] bool).
    Each window is resampled onto `points_per_window` equally spaced points by linear
    interpolation, so spectra recorded on any grid share one token definition.
    A window is 'measured' only if it lies fully inside [src_grid.min(), src_grid.max()].
    With drop_unmeasured=True, unmeasured windows are removed (set-based input; requires a
    position encoding that knows the physical wavenumber). With False they are zero-filled,
    which is what an index-based encoding has to do."""
    starts = np.arange(lo, hi - 1e-9, window)
    centres = starts + window / 2.0
    offs = (np.arange(points_per_window) + 0.5) / points_per_window * window
    pts = starts[:, None] + offs[None, :]
    tol = 0.25 * window      # bin-centre grids start/end half a bin inside the nominal range
    measured = (starts >= src_grid.min() - tol) & (starts + window <= src_grid.max() + tol)
    vals = np.interp(pts.ravel(), src_grid, spec, left=0.0, right=0.0).reshape(pts.shape)
    vals[~measured] = 0.0
    if drop_unmeasured:
        return vals[measured].astype(np.float32), centres[measured].astype(np.float32), measured[measured]
    return vals.astype(np.float32), centres.astype(np.float32), measured
