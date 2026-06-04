"""
End-to-end orchestration of the model.

    encode(image, speech, key) -> stego_speech          (sender side)
    decode(stego_speech, key)  -> recovered_image        (receiver side)

The cipher image is carried *inside* the stego signal (image dimensions travel
in the embedded header), so the receiver needs only the stego WAV and the
128-bit key.
"""

import numpy as np

from .keys import MasterKey
from . import encryption, steganography


def encode(image: np.ndarray, speech: np.ndarray, key: MasterKey):
    """
    Sender pipeline: chaotic-encrypt the image, then LSB-embed it in the speech.

    Returns (stego_speech, cipher_image) -- cipher_image is returned too so the
    caller can compute encryption-strength metrics.
    """
    cipher, fp = encryption.encrypt_image(image, key)
    h, w, _ = cipher.shape
    cipher_bytes = np.ascontiguousarray(cipher).tobytes()  # H*W*3 bytes, C-order
    stego = steganography.embed(speech, cipher_bytes, h, w, fp)
    return stego, cipher


def decode(stego: np.ndarray, key: MasterKey) -> np.ndarray:
    """Receiver pipeline: extract the cipher from the stego speech, decrypt it."""
    cipher_bytes, h, w, fp = steganography.extract(stego)
    cipher = np.frombuffer(cipher_bytes, dtype=np.uint8).reshape(h, w, 3).copy()
    recovered = encryption.decrypt_image(cipher, key, fp)
    return recovered
