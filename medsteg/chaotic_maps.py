"""
Chaotic maps used by the model.

Three maps are named in the thesis (Chapter 1 - Definition of Terms,
Chapter 3 - methodology):

  * Quantum logistic map  -> CONFUSION  (generates index sequences that
                             scramble pixel positions of each RGB channel).
  * Zaslavsky map         -> DIFFUSION  (key stream XORed with pixel values).
  * 3D Henon map          -> DIFFUSION  (key stream XORed with pixel values).

Each map is seeded from the 128-bit master key, so the streams are
reproducible at the receiver given the key alone.
"""

import numpy as np


# ----------------------------------------------------------------------------
# Quantum logistic map  (real-valued reduction, after Akhshani et al., 2012)
# ----------------------------------------------------------------------------
# x_{n+1} = r (x_n - x_n^2) - r y_n
# y_{n+1} = -y_n e^{-2b} + e^{-b} r [(2 - 2 x_n) y_n - 2 x_n z_n - x_n]
# z_{n+1} = -z_n e^{-2b} + e^{-b} r [2 (1 - x_n) z_n - 2 x_n y_n - x_n]
#
# Chaotic for r ~ 3.99, dissipation b ~ 6.  We only use the x-orbit, which is
# kept in (0, 1) and yields an index permutation via argsort.

def quantum_logistic_orbit(n, x0, y0, z0, r=3.99, b=6.0, warmup=200):
    """Return the first `n` x-values of the quantum logistic orbit."""
    x, y, z = float(x0), float(y0), float(z0)
    eb, e2b = np.exp(-b), np.exp(-2.0 * b)
    out = np.empty(n, dtype=np.float64)
    for i in range(warmup + n):
        xn = r * (x - x * x) - r * y
        yn = -y * e2b + eb * r * ((2.0 - 2.0 * x) * y - 2.0 * x * z - x)
        zn = -z * e2b + eb * r * (2.0 * (1.0 - x) * z - 2.0 * x * y - x)
        # keep the driving variable bounded in (0,1) so argsort stays well-defined
        x = xn - np.floor(xn)
        y, z = yn, zn
        if i >= warmup:
            out[i - warmup] = x
    return out


def permutation_from_quantum(n, seed_floats):
    """
    Build a length-`n` permutation index from the quantum logistic map.

    `seed_floats` = (x0, y0, z0) in (0,1) derived from the master key.
    The permutation is the argsort of the chaotic orbit, which is a bijection
    (hence perfectly invertible -> required for lossless recovery).
    """
    x0, y0, z0 = seed_floats
    orbit = quantum_logistic_orbit(n, x0, y0, z0)
    # argsort gives a permutation; ties are astronomically unlikely with float64
    return np.argsort(orbit, kind="stable").astype(np.int64)


# ----------------------------------------------------------------------------
# Zaslavsky map (web map)
# ----------------------------------------------------------------------------
# x_{n+1} = (x_n + nu (1 + mu y_n) + eps nu mu cos(2 pi x_n)) mod 1
# y_{n+1} = e^{-gamma} (y_n + eps cos(2 pi x_n))
# with mu = (1 - e^{-gamma}) / gamma
def zaslavsky_bytes(n, x0, y0, nu=12.6695, gamma=3.0, eps=0.3, warmup=200):
    """Return `n` key-stream bytes (uint8) from the Zaslavsky map."""
    mu = (1.0 - np.exp(-gamma)) / gamma
    eg = np.exp(-gamma)
    x, y = float(x0), float(y0)
    out = np.empty(n, dtype=np.uint8)
    for i in range(warmup + n):
        c = np.cos(2.0 * np.pi * x)
        xn = (x + nu * (1.0 + mu * y) + eps * nu * mu * c)
        xn = xn - np.floor(xn)               # mod 1
        yn = eg * (y + eps * c)
        x, y = xn, yn
        if i >= warmup:
            out[i - warmup] = int(np.floor(x * 256.0)) & 0xFF
    return out


# ----------------------------------------------------------------------------
# 3D Henon map
# ----------------------------------------------------------------------------
# x_{n+1} = a - y_n^2 - b z_n
# y_{n+1} = x_n
# z_{n+1} = y_n
def henon3d_bytes(n, x0, y0, z0, a=1.76, b=0.1, warmup=200):
    """Return `n` key-stream bytes (uint8) from the 3D Henon map."""
    x, y, z = float(x0), float(y0), float(z0)
    out = np.empty(n, dtype=np.uint8)
    for i in range(warmup + n):
        xn = a - y * y - b * z
        yn = x
        zn = y
        x, y, z = xn, yn, zn
        # fold the (unbounded) orbit into a byte via the fractional part
        frac = abs(x) - np.floor(abs(x))
        if i >= warmup:
            out[i - warmup] = int(np.floor(frac * 256.0)) & 0xFF
    return out


def diffusion_keystream(n, z_seed, h_seed):
    """
    Combined diffusion key stream = Zaslavsky XOR 3D-Henon, as described in the
    thesis ("the Zaslavsky and three-dimensional Henon maps generate key streams
    that are XORed with the pixel values"). XOR keeps the step fully reversible.
    """
    zx, zy = z_seed
    hx, hy, hz = h_seed
    return zaslavsky_bytes(n, zx, zy) ^ henon3d_bytes(n, hx, hy, hz)
