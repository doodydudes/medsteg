# Enhanced Model for Secure Transmission of Color Medical Images

A runnable **prototype** of the thesis model by Alviar & Gonzales (2026):

> *Enhanced Model for Secure Transmission of Color Medical Images via
> Chaotic Encryption and Speech Signal Steganography.*

It implements the exact maps named in Chapters 1 and 3 (quantum logistic,
Zaslavsky, 3D Hénon) and a faithful ZCR + K-means + LSB speech-steganography
stage, then verifies **lossless recovery** end to end.

![model diagram](model_diagram.png)

## Pipeline (IPO model)

| Stage | What happens | Thesis component |
|-------|--------------|------------------|
| **Input** | RGB medical image + speech WAV carrier | — |
| **Stage 1 — Chaotic encryption** | Split R/G/B → **confusion #1** (quantum logistic map scrambles pixel positions) → **diffusion** (Zaslavsky XOR 3D-Hénon key stream, chained, XORed with values) → **confusion #2** (re-shuffle) | `chaotic_maps.py`, `encryption.py` |
| **Stage 2 — Speech steganography** | Cipher → bitstream → **ZCR + K-means** pick high-energy voiced frames → **LSB substitution** | `steganography.py` |
| **Output** | Stego-speech WAV + 128-bit key + metrics | `pipeline.py`, `metrics.py` |
| **Recovery** | Reverse the pipeline, verify MSE=0 / PSNR=∞ / SHA-256 match | `pipeline.decode` |

## Run it

```powershell
# self-contained demo (synthetic image + synthetic speech)
py -m medsteg.demo

# with your own data (e.g. an LC25000 patch + a speech clip)
py -m medsteg.demo --image patch.png --speech voice.wav --outdir out

# regenerate the architecture diagram
py -m medsteg.diagram
```

Outputs (in `out/`): `01_original.png`, `02_cipher.png`, `03_recovered.png`,
`04_cover.wav`, `05_stego.wav`, `key.hex`.

## Measured results (synthetic demo)

| Metric | Thesis target | Prototype |
|--------|---------------|-----------|
| NPCR | ≈ 99.6 % | ✅ ≈ 99.7 % |
| UACI | ≈ 33.46 % | ✅ ≈ 33.7 % |
| Cipher entropy | ≈ 8.0 bits/px | ✅ ≈ 7.97 |
| Adjacent-pixel correlation | ≈ 0 | ✅ ≈ 0.03 (plain ≈ 0.92) |
| Stego SNR | ≥ 84 dB | ✅ ≈ 85.7 dB |
| MSE (recovered vs original) | 0 | ✅ 0 |
| PSNR | ∞ | ✅ ∞ |
| SHA-256 integrity | match | ✅ identical |

## Design notes

- **Reversibility.** Every encryption step is a bijection (a permutation or a
  reversible chained XOR), so recovery is bit-exact.
- **Plaintext sensitivity (NPCR).** Map seeds are derived from the 128-bit key
  **plus a SHA-256 fingerprint of the plain image**. A single changed pixel
  changes the fingerprint, hence every key stream — giving the avalanche effect.
  The fingerprint travels in the stego header (it is not secret); the 128-bit
  key remains the secret that gates decryption.
- **Deterministic frame selection.** ZCR/energy features are computed on
  LSB-masked samples, so K-means picks the *same* voiced frames before and after
  embedding — guaranteeing exact extraction.

## Prototype scope / limitations

Per the agreed scope this is a demonstrator, not the final thesis system:

- The quantum logistic map uses a real-valued reduction (after Akhshani et al.,
  2012); a full complex-valued implementation is future work.
- Synthetic speech/image are used so the demo runs with no external data; point
  `--image` / `--speech` at real LC25000 patches and speech clips to evaluate
  on real data.
- LSB stego is fragile to lossy re-encoding (WAV/PCM only, as in the thesis
  scope); robustness against active attacks is not modeled.
- Pure Python loops in the chaotic maps are clarity-first, not optimized for
  large images.

## Files

```
medsteg/
  chaotic_maps.py   quantum logistic, Zaslavsky, 3D Hénon maps
  keys.py           128-bit master key + seed derivation
  encryption.py     Stage 1: confusion–diffusion–confusion
  steganography.py  Stage 2: ZCR + K-means + LSB embed/extract
  metrics.py        NPCR, UACI, entropy, correlation, SNR, MSE, PSNR, SHA-256
  pipeline.py       encode() / decode() orchestration
  demo.py           end-to-end demo + synthetic data
  diagram.py        IPO architecture diagram renderer
```
