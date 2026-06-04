"""
End-to-end demonstration of the thesis model.

Run with no arguments to use synthetic data (self-contained):

    py -m medsteg.demo

Or supply your own files (e.g. an LC25000 patch and a speech clip):

    py -m medsteg.demo --image patch.png --speech voice.wav --outdir out

It prints the security/quality metrics named in the thesis and verifies
lossless recovery (MSE = 0, PSNR = inf, matching SHA-256).
"""

import argparse
import os

import numpy as np
from PIL import Image
from scipy.io import wavfile

from .keys import MasterKey
from . import pipeline, metrics


# ----------------------------------------------------------------------------
# synthetic data (used when no real files are given)
# ----------------------------------------------------------------------------
def synthetic_image(size=48, seed=1):
    """A small textured RGB image standing in for a color medical patch."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    r = (128 + 100 * np.sin(xx / 3.0)).astype(np.uint8)
    g = (128 + 100 * np.cos(yy / 4.0)).astype(np.uint8)
    b = ((xx * yy) % 256).astype(np.uint8)
    img = np.dstack([r, g, b])
    # sprinkle texture so it resembles a histopathology patch
    noise = rng.integers(-20, 20, img.shape)
    return np.clip(img.astype(np.int32) + noise, 0, 255).astype(np.uint8)


def synthetic_speech(n_samples, seed=2):
    """
    A speech-like 16-bit signal with alternating voiced (high-energy, tonal)
    and unvoiced (low-energy, noisy) segments, so K-means has structure to find.
    """
    rng = np.random.default_rng(seed)
    sr = 16000
    t = np.arange(n_samples) / sr
    sig = np.zeros(n_samples, dtype=np.float64)
    seg = 1600
    for start in range(0, n_samples, seg):
        end = min(start + seg, n_samples)
        if (start // seg) % 2 == 0:                      # voiced
            f0 = 120 + 30 * rng.random()
            local = t[start:end]
            tone = (np.sin(2 * np.pi * f0 * local)
                    + 0.5 * np.sin(2 * np.pi * 2 * f0 * local))
            sig[start:end] = 0.6 * tone
        else:                                            # unvoiced
            sig[start:end] = 0.05 * rng.standard_normal(end - start)
    return (sig * 20000).astype(np.int16)


# ----------------------------------------------------------------------------
def _load_image(path):
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def _load_speech(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        # flatten stereo to mono by concatenating channels so we keep full capacity
        data = np.concatenate([data[:, ch] for ch in range(data.shape[1])])
    return data.astype(np.int16), sr


def run(image, speech, sr, outdir):
    os.makedirs(outdir, exist_ok=True)
    key = MasterKey.random()

    # ----- sender -----------------------------------------------------------
    stego, cipher = pipeline.encode(image, speech, key)

    # ----- receiver ---------------------------------------------------------
    recovered = pipeline.decode(stego, key)

    # ----- metrics ----------------------------------------------------------
    # NPCR/UACI: encrypt a 1-pixel-changed copy with the same key
    tampered = image.copy()
    tampered[0, 0, 0] ^= 1
    cipher2 = pipeline.encode(tampered, speech, key)[1]

    print("=" * 64)
    print(" THESIS MODEL - end-to-end run")
    print("=" * 64)
    print(f" 128-bit key       : {key.hex()}")
    print(f" image             : {image.shape[1]}x{image.shape[0]} RGB "
          f"({image.size} bytes)")
    print(f" speech carrier    : {speech.size} samples @ {sr} Hz")
    print("-" * 64)
    print(" STAGE 1  Chaotic encryption (target: NPCR~99.6%, entropy~8.0)")
    print(f"   NPCR                       : {metrics.npcr(cipher, cipher2):8.4f} %")
    print(f"   UACI                       : {metrics.uaci(cipher, cipher2):8.4f} %")
    print(f"   Shannon entropy (cipher)   : {metrics.shannon_entropy(cipher):8.4f} bits/px")
    print(f"   Shannon entropy (plain)    : {metrics.shannon_entropy(image):8.4f} bits/px")
    print(f"   Adjacent-pixel correlation : {metrics.adjacent_correlation(cipher):+8.4f}")
    print(f"     (plain image correlation): {metrics.adjacent_correlation(image):+8.4f}")
    print("-" * 64)
    print(" STAGE 2  Speech steganography (target: SNR >= 84 dB)")
    print(f"   SNR (stego vs cover)       : {metrics.snr_db(speech, stego):8.4f} dB")
    changed = int(np.sum(speech != stego))
    print(f"   samples modified           : {changed} / {speech.size} "
          f"({100.0 * changed / speech.size:.2f} %)")
    print("-" * 64)
    print(" RECOVERY  (target: MSE=0, PSNR=inf, SHA-256 match)")
    mse = metrics.mse(image, recovered)
    psnr = metrics.psnr(image, recovered)
    h_in = metrics.sha256_hex(image)
    h_out = metrics.sha256_hex(recovered)
    print(f"   MSE (recovered vs original): {mse:.6f}")
    print(f"   PSNR                       : {psnr}")
    print(f"   SHA-256 (original)         : {h_in}")
    print(f"   SHA-256 (recovered)        : {h_out}")
    print(f"   integrity                  : "
          f"{'LOSSLESS - identical' if h_in == h_out else 'MISMATCH'}")
    print("=" * 64)

    # ----- save artifacts ---------------------------------------------------
    Image.fromarray(image).save(os.path.join(outdir, "01_original.png"))
    Image.fromarray(cipher).save(os.path.join(outdir, "02_cipher.png"))
    Image.fromarray(recovered).save(os.path.join(outdir, "03_recovered.png"))
    wavfile.write(os.path.join(outdir, "04_cover.wav"), sr, speech)
    wavfile.write(os.path.join(outdir, "05_stego.wav"), sr, stego)
    with open(os.path.join(outdir, "key.hex"), "w") as f:
        f.write(key.hex() + "\n")
    print(f" artifacts written to: {os.path.abspath(outdir)}")


def main():
    ap = argparse.ArgumentParser(description="Thesis model end-to-end demo")
    ap.add_argument("--image", help="RGB image file (default: synthetic)")
    ap.add_argument("--speech", help="WAV speech file (default: synthetic)")
    ap.add_argument("--outdir", default="out", help="output directory")
    args = ap.parse_args()

    if args.image:
        image = _load_image(args.image)
    else:
        image = synthetic_image()

    if args.speech:
        speech, sr = _load_speech(args.speech)
    else:
        # need enough voiced samples to hold H*W*3 bytes + header
        need_bits = (image.size + steg_header()) * 8
        speech = synthetic_speech(max(need_bits * 4, 200000))
        sr = 16000

    run(image, speech, sr, args.outdir)


def steg_header():
    from .steganography import HEADER_BYTES
    return HEADER_BYTES


if __name__ == "__main__":
    main()
