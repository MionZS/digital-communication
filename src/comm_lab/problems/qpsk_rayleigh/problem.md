# QPSK over Rayleigh Fading — Problem Statement

## Description

Evaluate the Bit Error Rate of QPSK modulation over a flat Rayleigh fading
channel with coherent detection (perfect channel state information assumed).

## Parameters

| Parameter | Default |
|-----------|---------|
| Modulation | QPSK (M=4) |
| Channel | Flat Rayleigh + AWGN |
| Detection | Coherent (perfect CSI) |
| Eb/N0 range | 0–20 dB |
| Bits simulated | 200 000 per point |

## Method

1. Generate random bits and QPSK modulate (Gray coded).
2. Apply flat Rayleigh fading: $r = h \cdot s + n$ where $h \sim CN(0,1)$.
3. Coherent equalisation: $\hat{s} = r / h$.
4. Hard-decision demodulate → BER.
