"""
Key management.

The thesis targets a 128-bit decryption key shared with the receiver over a
separate secure channel.  All chaotic-map seeds are *derived* from that single
128-bit secret (via SHA-256), so the receiver only needs the 16-byte key.
"""

import hashlib
import os


class MasterKey:
    """A 128-bit (16-byte) master secret and the map seeds derived from it."""

    def __init__(self, key_bytes: bytes):
        if len(key_bytes) != 16:
            raise ValueError("master key must be exactly 128 bits (16 bytes)")
        self.key = bytes(key_bytes)

    @classmethod
    def random(cls):
        return cls(os.urandom(16))

    @classmethod
    def from_hex(cls, hexstr: str):
        return cls(bytes.fromhex(hexstr))

    def hex(self) -> str:
        return self.key.hex()

    # -- seed derivation -----------------------------------------------------
    # Seeds depend on (master key) AND (plaintext fingerprint).  Mixing in a
    # SHA-256 fingerprint of the plain image makes the cipher plaintext-sensitive
    # (the avalanche effect): a single changed pixel changes the fingerprint,
    # hence every map seed, hence ~all cipher pixels (NPCR ~ 99.6%).  The
    # fingerprint is not secret -- it travels in the stego header -- while the
    # 128-bit key remains the secret that gates decryption.
    def _floats(self, label: str, count: int, fingerprint: bytes = b""):
        """Deterministically derive `count` floats in (0,1) for a named purpose."""
        out = []
        counter = 0
        while len(out) < count:
            h = hashlib.sha256(
                self.key + fingerprint + label.encode() + bytes([counter])).digest()
            # take 8 bytes at a time -> uint64 -> (0,1)
            for j in range(0, len(h), 8):
                chunk = h[j:j + 8]
                val = int.from_bytes(chunk, "big") / float(1 << 64)
                # keep strictly inside (0,1)
                out.append(min(max(val, 1e-6), 1.0 - 1e-6))
                if len(out) >= count:
                    break
            counter += 1
        return out[:count]

    def confusion1_seed(self, channel: int, fp: bytes = b""):
        """(x0, y0, z0) for the quantum logistic map - first confusion."""
        return tuple(self._floats(f"confusion1-ch{channel}", 3, fp))

    def confusion2_seed(self, channel: int, fp: bytes = b""):
        """(x0, y0, z0) for the quantum logistic map - second confusion."""
        return tuple(self._floats(f"confusion2-ch{channel}", 3, fp))

    def zaslavsky_seed(self, channel: int, fp: bytes = b""):
        """(x0, y0) for the Zaslavsky diffusion stream."""
        return tuple(self._floats(f"zaslavsky-ch{channel}", 2, fp))

    def henon_seed(self, channel: int, fp: bytes = b""):
        """(x0, y0, z0) for the 3D Henon diffusion stream."""
        return tuple(self._floats(f"henon-ch{channel}", 3, fp))
