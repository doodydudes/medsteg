"""
Interactive runner for the thesis model.
Just run:  py run_model.py
and it will ask you for the image and speech file.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from PIL import Image
from scipy.io import wavfile

from medsteg.keys import MasterKey
from medsteg import pipeline
from medsteg import metrics


def ask(prompt, default=None):
    if default:
        val = input(f"{prompt} [{default}]: ").strip()
        return val if val else default
    return input(f"{prompt}: ").strip()


def load_image(path):
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)


def load_speech(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = np.concatenate([data[:, ch] for ch in range(data.shape[1])])
    return data.astype(np.int16), sr


def main():
    print("=" * 60)
    print("  THESIS MODEL - Secure Medical Image Transmission")
    print("  Alviar & Gonzales, 2026")
    print("=" * 60)
    print()

    # --- get inputs from user ---
    while True:
        img_path = ask("Enter path to medical image (PNG/JPEG/TIFF)")
        if os.path.isfile(img_path):
            break
        print(f"  File not found: {img_path}")

    while True:
        wav_path = ask("Enter path to speech WAV file")
        if os.path.isfile(wav_path):
            break
        print(f"  File not found: {wav_path}")

    out_dir = ask("Output folder", default="out")

    print()
    print("Loading files...")
    image = load_image(img_path)
    speech, sr = load_speech(wav_path)

    print(f"  Image  : {image.shape[1]}x{image.shape[0]} RGB")
    print(f"  Speech : {speech.size} samples @ {sr} Hz")
    print()

    # --- run the model ---
    print("Running chaotic encryption + steganography...")
    key = MasterKey.random()
    stego, cipher = pipeline.encode(image, speech, key)

    print("Decoding and verifying recovery...")
    recovered = pipeline.decode(stego, key)

    # --- NPCR: need a 1-pixel-changed version ---
    tampered = image.copy()
    tampered[0, 0, 0] ^= 1
    cipher2 = pipeline.encode(tampered, speech, key)[1]

    # --- print results ---
    print()
    print("=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(f"  128-bit key : {key.hex()}")
    print()
    print("  [ENCRYPTION STRENGTH]")
    print(f"  NPCR                     : {metrics.npcr(cipher, cipher2):.4f} %   (target ~99.6%)")
    print(f"  UACI                     : {metrics.uaci(cipher, cipher2):.4f} %   (target ~33.46%)")
    print(f"  Entropy (cipher)         : {metrics.shannon_entropy(cipher):.4f} bits/px  (target ~8.0)")
    print(f"  Adjacent-pixel corr.     : {metrics.adjacent_correlation(cipher):+.4f}  (target ~0)")
    print()
    print("  [STEGANOGRAPHY QUALITY]")
    print(f"  SNR (stego vs cover)     : {metrics.snr_db(speech, stego):.4f} dB  (target >=84 dB)")
    changed = int(np.sum(speech != stego))
    print(f"  Samples modified         : {changed} / {speech.size} ({100*changed/speech.size:.2f}%)")
    print()
    print("  [LOSSLESS RECOVERY]")
    mse_val = metrics.mse(image, recovered)
    psnr_val = metrics.psnr(image, recovered)
    h_in  = metrics.sha256_hex(image)
    h_out = metrics.sha256_hex(recovered)
    print(f"  MSE                      : {mse_val}")
    print(f"  PSNR                     : {psnr_val}")
    print(f"  SHA-256 (original)       : {h_in}")
    print(f"  SHA-256 (recovered)      : {h_out}")
    print(f"  Integrity                : {'LOSSLESS - identical' if h_in == h_out else 'MISMATCH'}")
    print("=" * 60)

    # --- save outputs ---
    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray(image).save(os.path.join(out_dir, "01_original.png"))
    Image.fromarray(cipher).save(os.path.join(out_dir, "02_cipher.png"))
    Image.fromarray(recovered).save(os.path.join(out_dir, "03_recovered.png"))
    wavfile.write(os.path.join(out_dir, "04_cover.wav"), sr, speech)
    wavfile.write(os.path.join(out_dir, "05_stego.wav"), sr, stego)
    with open(os.path.join(out_dir, "key.hex"), "w") as f:
        f.write(key.hex() + "\n")

    print()
    print(f"  Output files saved to: {os.path.abspath(out_dir)}")
    print("    01_original.png  - your original image")
    print("    02_cipher.png    - encrypted (should look like noise)")
    print("    03_recovered.png - recovered image (identical to original)")
    print("    04_cover.wav     - original speech")
    print("    05_stego.wav     - stego speech (hidden image inside)")
    print("    key.hex          - the 128-bit decryption key")


if __name__ == "__main__":
    main()
