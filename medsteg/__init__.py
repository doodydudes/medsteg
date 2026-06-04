"""
medsteg - Prototype implementation of the thesis model:

    "Enhanced Model for Secure Transmission of Color Medical Images
     via Chaotic Encryption and Speech Signal Steganography"
     (Alviar & Gonzales, 2026)

Pipeline (IPO model from Chapter 1, methodology from Chapter 3):

    INPUT   : RGB medical image  +  speech WAV carrier
    STAGE 1 : chaotic encryption  (confusion -> diffusion -> confusion)
    STAGE 2 : speech steganography (ZCR + K-means frame selection -> LSB embed)
    OUTPUT  : stego-speech WAV  +  128-bit key  +  security/quality metrics
    RECOVER : reverse pipeline, verify lossless recovery (MSE=0, inf PSNR, SHA-256 match)

This is a *prototype* (per agreed scope): it implements the exact maps named in
the thesis (quantum logistic, Zaslavsky, 3D Henon) and a faithful ZCR+K-means+LSB
stego stage, prioritizing a verifiable end-to-end run.
"""

from .pipeline import encode, decode, MasterKey

__all__ = ["encode", "decode", "MasterKey"]
