"""
Stage 2 - Speech-signal steganography.

The cipher image is serialized to a bitstream and hidden in a speech WAV:

    1. Frame the speech signal.
    2. For every frame compute two features: short-time ENERGY and
       Zero-Crossing Rate (ZCR).
    3. K-means (k=2) clusters frames; the high-energy cluster is the set of
       VOICED frames that can safely carry payload bits (per the thesis).
    4. LSB substitution writes the bitstream into the least significant bit of
       the samples belonging to the selected frames.

Determinism / lossless guarantee
--------------------------------
Frame features are computed on the samples with their LSB *masked off*
(`value & ~1`).  Because embedding only ever touches LSBs, the masked signal is
identical before and after embedding -> the K-means clustering (fixed seed)
selects exactly the same frames at the receiver, so extraction is exact.
"""

import numpy as np
from sklearn.cluster import KMeans

FRAME_LEN = 256
FP_BYTES = 32              # SHA-256 plaintext fingerprint
HEADER_BYTES = 16 + FP_BYTES   # magic(4)+H(4)+W(4)+len(4)+fingerprint(32)
MAGIC = b"MSTG"


# ----------------------------------------------------------------------------
# bit <-> byte helpers
# ----------------------------------------------------------------------------
def bytes_to_bits(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.unpackbits(arr)          # MSB-first


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits).tobytes()


def _build_payload(cipher_bytes: bytes, h: int, w: int, fp: bytes) -> bytes:
    if len(fp) != FP_BYTES:
        raise ValueError("fingerprint must be 32 bytes")
    header = (MAGIC
              + int(h).to_bytes(4, "big")
              + int(w).to_bytes(4, "big")
              + len(cipher_bytes).to_bytes(4, "big")
              + fp)
    assert len(header) == HEADER_BYTES
    return header + cipher_bytes


# ----------------------------------------------------------------------------
# voiced-frame selection (ZCR + energy + K-means)
# ----------------------------------------------------------------------------
def _frame_features(signal: np.ndarray):
    """Return (n_frames, feature[energy, zcr]) computed on LSB-masked samples."""
    masked = (signal.astype(np.int64) & ~1)
    n_frames = len(masked) // FRAME_LEN
    feats = np.empty((n_frames, 2), dtype=np.float64)
    for i in range(n_frames):
        fr = masked[i * FRAME_LEN:(i + 1) * FRAME_LEN].astype(np.float64)
        energy = np.mean(fr * fr)
        zcr = np.mean(np.abs(np.diff(np.sign(fr)))) / 2.0
        feats[i, 0] = energy
        feats[i, 1] = zcr
    return n_frames, feats


def select_embeddable_indices(signal: np.ndarray) -> np.ndarray:
    """
    Return the ordered sample indices usable for embedding: every sample inside
    a frame that K-means assigns to the high-energy (voiced) cluster.
    Deterministic for a given signal (features use LSB-masked samples).
    """
    n_frames, feats = _frame_features(signal)
    if n_frames < 2:
        raise ValueError("speech signal too short")

    # standardize features so energy and ZCR are comparable
    mu, sigma = feats.mean(0), feats.std(0) + 1e-12
    z = (feats - mu) / sigma
    km = KMeans(n_clusters=2, n_init=10, random_state=0)
    labels = km.fit_predict(z)

    # voiced = cluster with the higher mean (raw) energy
    e0 = feats[labels == 0, 0].mean()
    e1 = feats[labels == 1, 0].mean()
    voiced = 0 if e0 >= e1 else 1

    idx = []
    for i in range(n_frames):
        if labels[i] == voiced:
            base = i * FRAME_LEN
            idx.extend(range(base, base + FRAME_LEN))
    return np.array(idx, dtype=np.int64)


# ----------------------------------------------------------------------------
# embed / extract
# ----------------------------------------------------------------------------
def embed(signal: np.ndarray, cipher_bytes: bytes, h: int, w: int,
          fp: bytes) -> np.ndarray:
    """Embed the cipher image (+header) into a copy of `signal` via LSB.

    Preferred: voiced frames only (K-means selection).
    Fallback: all frames, if voiced frames alone lack capacity.
    """
    payload = _build_payload(cipher_bytes, h, w, fp)
    bits = bytes_to_bits(payload)

    idx = select_embeddable_indices(signal)
    if bits.size > idx.size:
        # fallback: use every sample in the signal (still LSB-only)
        n_frames = len(signal) // FRAME_LEN
        idx = np.arange(n_frames * FRAME_LEN, dtype=np.int64)
        print(f"[stego] voiced frames insufficient ({bits.size} bits needed, "
              f"{idx.size} available after fallback to all frames)")
    if bits.size > idx.size:
        raise ValueError(
            f"carrier too small even using all frames: need {bits.size} bits, "
            f"have {idx.size}. Use a longer WAV or a smaller image.")

    stego = signal.copy()
    target = idx[:bits.size]
    # clear LSB then OR in the bit  (works on int16 sample values)
    stego[target] = (stego[target] & ~1) | bits.astype(signal.dtype)
    return stego


def _all_frames_idx(stego):
    n_frames = len(stego) // FRAME_LEN
    return np.arange(n_frames * FRAME_LEN, dtype=np.int64)


def extract(stego: np.ndarray):
    """Recover (cipher_bytes, h, w, fingerprint) from a stego speech signal."""
    voiced_idx = select_embeddable_indices(stego)
    all_idx = _all_frames_idx(stego)

    # Read header — try voiced frames first, fall back to all-frames
    header = bits_to_bytes((stego[voiced_idx[:HEADER_BYTES * 8]] & 1).astype(np.uint8))
    if header[:4] != MAGIC:
        header = bits_to_bytes((stego[all_idx[:HEADER_BYTES * 8]] & 1).astype(np.uint8))
        if header[:4] != MAGIC:
            raise ValueError("magic header not found - wrong key or corrupt carrier")

    h = int.from_bytes(header[4:8], "big")
    w = int.from_bytes(header[8:12], "big")
    payload_len = int.from_bytes(header[12:16], "big")
    fp = header[16:16 + FP_BYTES]

    total_bits = (HEADER_BYTES + payload_len) * 8

    # Choose whichever index set has enough bits (matches embed's fallback logic)
    idx = voiced_idx if total_bits <= voiced_idx.size else all_idx
    lsb = (stego[idx] & 1).astype(np.uint8)

    cipher_bits = lsb[HEADER_BYTES * 8:total_bits]
    cipher_bytes = bits_to_bytes(cipher_bits)
    return cipher_bytes, h, w, fp
