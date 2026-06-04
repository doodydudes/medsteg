"""
Render the Input-Process-Output (IPO) architecture diagram of the model
(the Figure 2 concept from the thesis) to a PNG.

    py -m medsteg.diagram          # writes model_diagram.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def _box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.4, edgecolor="#333333", facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=8.5, wrap=True)


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=14,
                                 linewidth=1.3, color="#444444"))


def render(path="model_diagram.png"):
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(6.5, 8.6, "Enhanced Model for Secure Transmission of Color Medical "
            "Images\nvia Chaotic Encryption and Speech Signal Steganography",
            ha="center", va="center", fontsize=12, fontweight="bold")

    # column headers
    for cx, label in [(1.6, "INPUT"), (6.5, "PROCESS"), (11.2, "OUTPUT")]:
        ax.text(cx, 7.7, label, ha="center", fontsize=11, fontweight="bold",
                color="#1f4e79")

    blue, green, orange, grey = "#dbe7f3", "#dcefdc", "#fde9d0", "#eeeeee"

    # INPUT
    _box(ax, 0.4, 6.0, 2.4, 0.9, "Color medical image\n(RGB: DICOM/PNG/JPEG/TIFF)", blue)
    _box(ax, 0.4, 4.6, 2.4, 0.9, "Speech audio\ncarrier (WAV)", blue)

    # PROCESS - Stage 1 chaotic encryption
    _box(ax, 3.7, 6.6, 5.6, 0.55, "STAGE 1 - CHAOTIC ENCRYPTION", grey)
    _box(ax, 3.7, 5.85, 1.75, 0.7, "Split R / G / B\nchannels", green)
    _box(ax, 5.65, 5.85, 1.75, 0.7, "Confusion #1\nQuantum logistic\n(scramble positions)", green)
    _box(ax, 7.6, 5.85, 1.7, 0.7, "Diffusion\nZaslavsky + 3D Henon\n(XOR pixel values)", green)
    _box(ax, 5.65, 4.95, 1.75, 0.7, "Confusion #2\nre-shuffle pixels", green)
    _box(ax, 7.6, 4.95, 1.7, 0.7, "Cipher image\n(noise-like)", green)

    # PROCESS - Stage 2 steganography
    _box(ax, 3.7, 3.7, 5.6, 0.55, "STAGE 2 - SPEECH STEGANOGRAPHY", grey)
    _box(ax, 3.7, 2.95, 1.75, 0.7, "Cipher ->\nbitstream", orange)
    _box(ax, 5.65, 2.95, 1.75, 0.7, "ZCR + K-means\nselect voiced frames", orange)
    _box(ax, 7.6, 2.95, 1.7, 0.7, "LSB substitution\n(embed bits)", orange)

    # OUTPUT
    _box(ax, 10.1, 6.0, 2.5, 0.9, "Stego-speech\nWAV (transmitted)", blue)
    _box(ax, 10.1, 4.7, 2.5, 0.8, "128-bit decryption key\n(secure channel)", blue)
    _box(ax, 10.1, 3.3, 2.5, 1.0, "Metrics:\nNPCR~99.6%, H~8.0,\nSNR>=84dB, MSE=0", blue)

    # RECOVERY band
    _box(ax, 3.7, 1.4, 5.6, 0.9,
         "RECOVERY & VERIFICATION (receiver): extract LSB -> rebuild cipher -> "
         "undo diffusion -> unscramble\n-> verify SHA-256 match, MSE=0, PSNR=inf "
         "(lossless)", grey)

    # arrows: input -> stage1
    _arrow(ax, 2.8, 6.4, 3.7, 6.2)
    _arrow(ax, 5.45, 6.2, 5.65, 6.2)
    _arrow(ax, 7.4, 6.2, 7.6, 6.2)
    _arrow(ax, 8.45, 5.85, 6.5, 5.65)   # diffusion -> confusion2
    _arrow(ax, 7.4, 5.3, 7.6, 5.3)      # confusion2 -> cipher
    # cipher -> stage2
    _arrow(ax, 8.45, 4.95, 4.6, 3.65)
    _arrow(ax, 5.45, 3.3, 5.65, 3.3)
    _arrow(ax, 7.4, 3.3, 7.6, 3.3)
    # speech -> stage2 selection
    _arrow(ax, 2.8, 5.0, 6.5, 3.65)
    # stage2 -> output
    _arrow(ax, 9.3, 3.3, 10.1, 5.0)
    _arrow(ax, 9.3, 3.3, 10.1, 6.2)
    # output -> recovery
    _arrow(ax, 11.3, 5.9, 9.3, 2.0)

    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    p = render()
    print(f"diagram written to: {p}")
