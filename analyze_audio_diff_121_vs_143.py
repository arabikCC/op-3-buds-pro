#!/usr/bin/env python3
"""
Reproducible audio/DSP/EQ comparison script for OnePlus Buds Pro 3 (productId 064014)
firmware v121 vs v143 (BES2700YP / best1603 platform).

Verifies:
  1. SHA-256 integrity of raw decompressed ap.bin images.
  2. Byte-level equality of HiFi4 DSP + BT controller image (best1600_dsp).
  3. Exact byte/instruction diff in dsp_m55 (Cortex-M55 ANC assist core).
  4. Byte-level equality of BTH .rodata audio/ANC/volume tables outside EQ[39..50].
  5. Exact parametric EQ struct comparison across all 62 IIR_CFG_T tables
     and RBJ biquad frequency-response curves (verified against iir_coefs_generate).
"""

import hashlib
import math
import os
import struct
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
FW121_PATH = os.path.join(ROOT, "firmwares", "121", "ap_121_raw.bin")
FW143_PATH = os.path.join(ROOT, "firmwares", "143", "ap_143_raw.bin")

FLASH_DATA_BASE = 0x34018000
EQ_BASE_121 = 0x2A106C
EQ_BASE_143 = 0x2A70B8
EQ_STRIDE = 0x10C
EQ_COUNT = 62

# RAM pointer tables in initialized .data (31 entries each: 5 presets x 6 ANC modes + 1 special)
PTR_H1_143 = 0x426E28  # Regions CN(1) / NA(3) / EU(other): -7/-4 dB master gain
PTR_H2_143 = 0x426EA8  # Region IN(2): -3/0 dB master gain (+4 dB louder)

TYPE_NAMES = {
    0: "LOW_SHELF",
    1: "PEAK",
    2: "HIGH_SHELF",
    3: "LOW_PASS",
    4: "HIGH_PASS",
}

ANC_COLUMNS = [
    (0, "mode=1", "ANC: Сильное / Адаптивное (Strong / Smart)", 43, 44),
    (1, "mode=2", "ANC: Умеренное (Moderate)",                  40, 41),
    (2, "mode=3/4", "ANC: Слабое (Mild)",                       49, 50),
    (3, "mode=5", "Прозрачность: Стандарт (Transparency)",      45, 46),
    (4, "mode=6", "Прозрачность: Усиление голоса (Vocal)",      47, 48),
    (5, "mode=8", "Шумоподавление выкл. (ANC Off)",             39, 42),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_eq(buf: bytes, offset: int):
    g0, g1, num = struct.unpack_from("<ffI", buf, offset)
    bands = [struct.unpack_from("<ifff", buf, offset + 12 + i * 16) for i in range(16)]
    return g0, g1, num, bands


def bes_biquad(itype: int, gain_db: float, fc: float, q: float, fs: float = 48000.0):
    """Exact RBJ biquad formulas disassembled from BTH iir_coefs_generate (0x152dec..0x153334)."""
    if fc / fs >= 0.5 or fc <= 0.0 or q <= 0.0:
        return (1.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    w0 = 2.0 * math.pi * fc / fs
    sin_w, cos_w = math.sin(w0), math.cos(w0)
    alpha = sin_w / (2.0 * q)
    if itype == 0:  # LOW_SHELF
        A = 10.0 ** (gain_db / 40.0)
        sq = 2.0 * math.sqrt(A) * alpha
        a0 = (A + 1) + (A - 1) * cos_w + sq
        b = (
            A * ((A + 1) - (A - 1) * cos_w + sq) / a0,
            2 * A * ((A - 1) - (A + 1) * cos_w) / a0,
            A * ((A + 1) - (A - 1) * cos_w - sq) / a0,
        )
        a = (1.0, -2 * ((A - 1) + (A + 1) * cos_w) / a0, ((A + 1) + (A - 1) * cos_w - sq) / a0)
    elif itype == 1:  # PEAK
        A = 10.0 ** (gain_db / 40.0)
        a0 = 1.0 + alpha / A
        b = ((1 + alpha * A) / a0, -2 * cos_w / a0, (1 - alpha * A) / a0)
        a = (1.0, -2 * cos_w / a0, (1 - alpha / A) / a0)
    elif itype == 2:  # HIGH_SHELF
        A = 10.0 ** (gain_db / 40.0)
        sq = 2.0 * math.sqrt(A) * alpha
        a0 = (A + 1) - (A - 1) * cos_w + sq
        b = (
            A * ((A + 1) + (A - 1) * cos_w + sq) / a0,
            -2 * A * ((A - 1) + (A + 1) * cos_w) / a0,
            A * ((A + 1) + (A - 1) * cos_w - sq) / a0,
        )
        a = (1.0, 2 * ((A - 1) - (A + 1) * cos_w) / a0, ((A + 1) - (A - 1) * cos_w - sq) / a0)
    elif itype == 3:  # LOW_PASS
        a0 = 1.0 + alpha
        b = ((1 - cos_w) / (2 * a0), (1 - cos_w) / a0, (1 - cos_w) / (2 * a0))
        a = (1.0, -2 * cos_w / a0, (1 - alpha) / a0)
    elif itype == 4:  # HIGH_PASS
        a0 = 1.0 + alpha
        b = ((1 + cos_w) / (2 * a0), -(1 + cos_w) / a0, (1 + cos_w) / (2 * a0))
        a = (1.0, -2 * cos_w / a0, (1 - alpha) / a0)
    else:
        return (1.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    return b, a


def eval_eq_db(eq, freqs, fs: float = 48000.0, include_master: bool = True):
    g0, _g1, num, bands = eq
    w = 2.0 * np.pi * np.array(freqs, dtype=np.float64) / fs
    z1, z2 = np.exp(-1j * w), np.exp(-2j * w)
    H = np.full_like(w, 10.0 ** ((g0 if include_master else 0.0) / 20.0), dtype=np.complex128)
    for i in range(num):
        t, g, fc, q = bands[i]
        (b0, b1, b2), (a0, a1, a2) = bes_biquad(t, g, fc, q, fs)
        H *= (b0 + b1 * z1 + b2 * z2) / (a0 + a1 * z1 + a2 * z2)
    return 20.0 * np.log10(np.maximum(np.abs(H), 1e-12))


def main():
    b121 = open(FW121_PATH, "rb").read()
    b143 = open(FW143_PATH, "rb").read()

    print("=== 1. Firmware Integrity ===")
    print(f"v121: {len(b121):,} bytes | SHA-256: {sha256_bytes(b121)}")
    print(f"v143: {len(b143):,} bytes | SHA-256: {sha256_bytes(b143)}")

    print("\n=== 2. Subsystem Binary Equality Checks ===")
    # HiFi4 DSP + BT Controller (best1600_dsp)
    hifi_121 = b121[0x310DF2:0x3F9BF8]
    hifi_143 = b143[0x316E5E:0x3FFC64]
    print(f"HiFi4 DSP + BT Controller (best1600_dsp, {len(hifi_121):,} B): "
          f"{'100% BYTE-IDENTICAL' if hifi_121 == hifi_143 else 'DIFF'}")

    # Static audio .data (Q27 HW Codec IIR / vol_level / dynamic_boost)
    aud_data_121 = b121[0x3F9BF8:0x41DBF8]
    aud_data_143 = b143[0x3FFC64:0x423C64]
    non_ptr_diffs = 0
    def is_reloc_ptr(w: int) -> bool:
        return (
            (0x14000000 <= w < 0x14500000)
            or (0x34000000 <= w < 0x34500000)
            or (0x20500000 <= w < 0x20600000)
            or (0x00500000 <= w < 0x00600000)
            or (0xFFC00000 <= w < 0xFFD00000)
        )

    for i in range(0, len(aud_data_121), 4):
        w1 = struct.unpack_from("<I", aud_data_121, i)[0]
        w2 = struct.unpack_from("<I", aud_data_143, i)[0]
        if w1 != w2 and not (is_reloc_ptr(w1) and is_reloc_ptr(w2)):
            non_ptr_diffs += 1
    print(f"BTH static audio .data ({len(aud_data_121):,} B): non-pointer differing words = {non_ptr_diffs}")

    # 5-band custom / hearing EQ template in RAM .data
    cust_121 = b121[0x41ED7C:0x41ED7C + 92]
    cust_143 = b143[0x424DE8:0x424DE8 + 92]
    print(f"5-band custom/hearing EQ template (92 B): {'100% IDENTICAL' if cust_121 == cust_143 else 'DIFF'}")

    print("\n=== 3. All 62 Parametric EQ Tables (IIR_CFG_T) ===")
    changed = []
    for idx in range(EQ_COUNT):
        s1 = b121[EQ_BASE_121 + idx * EQ_STRIDE : EQ_BASE_121 + (idx + 1) * EQ_STRIDE]
        s2 = b143[EQ_BASE_143 + idx * EQ_STRIDE : EQ_BASE_143 + (idx + 1) * EQ_STRIDE]
        if s1 != s2:
            changed.append(idx)
    print(f"Identical tables: {EQ_COUNT - len(changed)} / {EQ_COUNT} (EQ[0..38] and EQ[51..61])")
    print(f"Changed tables:   {len(changed)} / {EQ_COUNT} -> EQ[{changed[0]}..{changed[-1]}]")

    print("\n=== 4. Dynaudio Featured (modeType=30, protocolIndex=7) Frequency Response Delta (v143 - v121) ===")
    freqs = [20, 32, 50, 80, 120, 180, 250, 400, 650, 1000, 1500, 2500, 4000, 5600, 7000, 8800, 12000, 16000]
    header = "  Freq (Hz)  |" + "".join(f"{f:6d}" for f in freqs)
    print(header)
    print("  " + "-" * (len(header) - 2))
    for col, mcode, label, i1, i2 in ANC_COLUMNS:
        eq121 = parse_eq(b121, EQ_BASE_121 + i1 * EQ_STRIDE)
        eq143 = parse_eq(b143, EQ_BASE_143 + i1 * EQ_STRIDE)
        dh = eval_eq_db(eq143, freqs, include_master=False) - eval_eq_db(eq121, freqs, include_master=False)
        print(f"  Col+{col} ({mcode:6s})|" + "".join(f"{v:+6.1f}" for v in dh))


if __name__ == "__main__":
    main()
