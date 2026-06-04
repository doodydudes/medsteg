"""
Stage 1 - Chaotic encryption of the color medical image.

Per channel (R, G, B), the thesis pipeline is:

    confusion #1  : quantum logistic map scrambles pixel POSITIONS
    diffusion     : (Zaslavsky XOR 3D-Henon) key stream XORed with pixel VALUES,
                    with byte chaining so a change propagates to later pixels
    confusion #2  : a second quantum-logistic permutation re-shuffles pixels

Every step is a bijection (a permutation, or a reversible chained XOR), so the
whole stage is exactly invertible -> required for the MSE=0 lossless target.

Plaintext sensitivity (avalanche / NPCR)
----------------------------------------
All map seeds are derived from (master key) + (SHA-256 fingerprint of the plain
image).  Changing a single pixel changes the fingerprint, hence every map seed,
hence ~all cipher pixels.  The fingerprint travels in the stego header so the
receiver can re-derive the seeds; the 128-bit key stays secret.
"""

import hashlib

import numpy as np

from . import chaotic_maps as cm
from .keys import MasterKey

_IV = 0x5A          # diffusion chaining seed (fixed, public)


def fingerprint(img: np.ndarray) -> bytes:
    """32-byte SHA-256 fingerprint of the plain image (drives plaintext sensitivity)."""
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).digest()


def _diffuse_forward(x: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """c[i] = x[i] XOR ks[i] XOR c[i-1]   (chained; propagates changes forward)."""
    c = np.empty_like(x)
    prev = _IV
    for i in range(x.size):
        prev = int(x[i]) ^ int(ks[i]) ^ prev
        c[i] = prev
    return c


def _diffuse_inverse(c: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_diffuse_forward`."""
    x = np.empty_like(c)
    prev = _IV
    for i in range(c.size):
        x[i] = int(c[i]) ^ int(ks[i]) ^ prev
        prev = int(c[i])
    return x


def _encrypt_channel(flat, key, ch, fp):
    n = flat.size
    perm1 = cm.permutation_from_quantum(n, key.confusion1_seed(ch, fp))
    perm2 = cm.permutation_from_quantum(n, key.confusion2_seed(ch, fp))
    ks = cm.diffusion_keystream(n, key.zaslavsky_seed(ch, fp), key.henon_seed(ch, fp))

    x = flat[perm1]               # confusion #1: scramble positions
    x = _diffuse_forward(x, ks)   # diffusion:    chained value change
    x = x[perm2]                  # confusion #2: re-shuffle
    return x


def _decrypt_channel(flat, key, ch, fp):
    n = flat.size
    perm1 = cm.permutation_from_quantum(n, key.confusion1_seed(ch, fp))
    perm2 = cm.permutation_from_quantum(n, key.confusion2_seed(ch, fp))
    ks = cm.diffusion_keystream(n, key.zaslavsky_seed(ch, fp), key.henon_seed(ch, fp))

    inv2 = np.argsort(perm2, kind="stable")
    x = flat[inv2]                # undo confusion #2
    x = _diffuse_inverse(x, ks)   # undo diffusion
    inv1 = np.argsort(perm1, kind="stable")
    x = x[inv1]                   # undo confusion #1
    return x


def encrypt_image(img: np.ndarray, key: MasterKey):
    """
    Encrypt an HxWx3 uint8 RGB image into a noise-like cipher image of the same
    shape.  Returns (cipher, fingerprint); the fingerprint is needed to decrypt.
    """
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("expected an HxWx3 uint8 RGB image")
    h, w, _ = img.shape
    fp = fingerprint(img)
    out = np.empty_like(img)
    for ch in range(3):
        flat = img[:, :, ch].reshape(-1)
        out[:, :, ch] = _encrypt_channel(flat, key, ch, fp).reshape(h, w)
    return out, fp


def decrypt_image(cipher: np.ndarray, key: MasterKey, fp: bytes) -> np.ndarray:
    """Inverse of :func:`encrypt_image` (needs the plaintext fingerprint `fp`)."""
    h, w, _ = cipher.shape
    out = np.empty_like(cipher)
    for ch in range(3):
        flat = cipher[:, :, ch].reshape(-1)
        out[:, :, ch] = _decrypt_channel(flat, key, ch, fp).reshape(h, w)
    return out
