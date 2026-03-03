# BER of QPSK/BPSK over AWGN — Problem Statement

## Description

Compare the Bit Error Rate (BER) of BPSK and QPSK modulations over an AWGN
channel against the theoretical Q-function bound.

## Parameters

| Parameter | Default |
|-----------|---------|
| Modulation | BPSK (M=2), QPSK (M=4) |
| Channel | AWGN |
| Eb/N0 range | 0–12 dB |
| Bits simulated | 100 000 per point |

## Method

1. Generate random bits.
2. Modulate with PSK (Gray coded).
3. Pass through AWGN channel (`awgn_ebn0`).
4. Hard-decision demodulate.
5. Count bit errors → BER.
6. Compare with theoretical curve: $P_b = Q(\sqrt{2E_b/N_0})$.

## Expected Result

Simulated BER closely matches the theoretical curve at each Eb/N0 point.
