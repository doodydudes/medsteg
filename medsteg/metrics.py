"""
Security and quality metrics named in the thesis.

  Encryption strength : NPCR, UACI, Shannon entropy, adjacent-pixel correlation
  Stego quality       : SNR (stego vs cover speech)
  Lossless recovery   : MSE, PSNR, SHA-256 match

Target values from the thesis conceptual framework:
  NPCR ~ 99.6%,  entropy ~ 8.0 bits/pixel,  SNR >= 84 dB,  MSE = 0,  PSNR = inf.
"""

import hashlib

import numpy as np


def npcr(c1: np.ndarray, c2: np.ndarray) -> float:
    """Number of Pixels Change Rate (%) between two cipher images."""
    return float(np.mean(c1 != c2) * 100.0)


def uaci(c1: np.ndarray, c2: np.ndarray) -> float:
    """Unified Average Changing Intensity (%)."""
    d = np.abs(c1.astype(np.int32) - c2.astype(np.int32))
    return float(np.mean(d) / 255.0 * 100.0)


def shannon_entropy(img: np.ndarray) -> float:
    """Global Shannon entropy (bits/pixel); 8.0 is ideal for 8-bit data."""
    hist = np.bincount(img.reshape(-1), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    nz = p[p > 0]
    return float(-np.sum(nz * np.log2(nz)))


def adjacent_correlation(img: np.ndarray, n=2000, seed=0) -> float:
    """Mean horizontal adjacent-pixel correlation (near 0 for good ciphers)."""
    rng = np.random.default_rng(seed)
    chan = img if img.ndim == 2 else img[:, :, 0]
    h, w = chan.shape
    rs = rng.integers(0, h, n)
    cs = rng.integers(0, w - 1, n)
    x = chan[rs, cs].astype(np.float64)
    y = chan[rs, cs + 1].astype(np.float64)
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def snr_db(cover: np.ndarray, stego: np.ndarray) -> float:
    """Signal-to-Noise Ratio (dB) of the stego speech relative to the cover."""
    cover = cover.astype(np.float64)
    noise = stego.astype(np.float64) - cover
    ps = np.sum(cover * cover)
    pn = np.sum(noise * noise)
    if pn == 0:
        return float("inf")
    return float(10.0 * np.log10(ps / pn))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, peak=255.0) -> float:
    m = mse(a, b)
    if m == 0:
        return float("inf")
    return float(10.0 * np.log10(peak * peak / m))


def sha256_hex(img: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()
