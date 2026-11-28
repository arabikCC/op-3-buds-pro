#!/usr/bin/env python3
"""
Reproducible 13-version forensic audio / EQ / DSP comparison for OnePlus Buds Pro 3
(productId = 0x064014, BES2700YP / best1603 platform):
  v103, v106, v109, v111, v117, v119, v121, v129, v134, v135, v137, v142, v143

Zero third-party dependencies (Python 3.10+ standard library only).

Usage:
  python compare_all_13_versions.py
  python compare_all_13_versions.py --firmwares-dir ./firmwares --bands
"""

import argparse
import cmath
import hashlib
import math
import os
import re
import struct
import sys

DEFAULT_VERSIONS = [
    "103", "106", "109", "111",
    "117", "119", "121",
    "129", "134", "135", "137", "142", "143",
]

FLASH_DATA_BASE = 0x34018000
EQ_STRIDE = 0x10C
EQ_SLOTS = 31

TYPE_NAMES = {
    0: "LOW_SHELF",
    1: "PEAK",
    2: "HIGH_SHELF",
    3: "LOW_PASS",
    4: "HIGH_PASS",
}

PRESETS = [
    (0, "Balanced"),
    (1, "Bold"),
    (2, "Serenade"),
    (3, "Bass"),
    (4, "Dynaudio"),
]

ANC_MODES = [
    (0, "mode=1",   "ANC Strong/Smart"),
    (1, "mode=2",   "ANC Moderate"),
    (2, "mode=3/4", "ANC Mild"),
    (3, "mode=5",   "Transparency Std"),
    (4, "mode=6",   "Transparency Vocal"),
    (5, "mode=8",   "ANC Off"),
]

FREQS_SUMMARY = [20, 32, 63, 125, 250, 500, 1000, 2000, 4000, 7000, 8800, 12000, 16000]


def is_reloc_ptr(w: int) -> bool:
    return (
        (0x14000000 <= w < 0x14500000)
        or (0x34000000 <= w < 0x34500000)
        or (0x20500000 <= w < 0x20600000)
        or (0x00500000 <= w < 0x00600000)
        or (0xFFC00000 <= w < 0xFFD00000)
    )


def find_eq_ptr_tables(raw: bytes) -> tuple[int, int]:
    """Locate the two 31-entry Flash pointer tables (Global H1 & India H2) in initialized .data."""
    ptrs = []
    start = max(0, len(raw) - 0x28000)
    for off in range(start, len(raw) - 256, 4):
        vals = struct.unpack_from("<31I", raw, off)
        if all(0x342A0000 <= x <= 0x342F0000 and (x - FLASH_DATA_BASE) < len(raw) - EQ_STRIDE for x in vals):
            fo = vals[0] - FLASH_DATA_BASE
            g0, g1, n = struct.unpack_from("<ffI", raw, fo)
            if -15.0 <= g0 <= 6.0 and abs(g0 - g1) < 1e-4 and 0 <= n <= 16:
                if not ptrs or off - ptrs[-1] >= 124:
                    ptrs.append(off)
    if len(ptrs) != 2:
        raise RuntimeError(f"Expected 2 EQ pointer tables, found {len(ptrs)}: {[hex(p) for p in ptrs]}")
    return ptrs[0], ptrs[1]


def extract_slots(raw: bytes, ptr_off: int) -> list[bytes]:
    addrs = struct.unpack_from("<31I", raw, ptr_off)
    return [raw[a - FLASH_DATA_BASE : a - FLASH_DATA_BASE + EQ_STRIDE] for a in addrs]


def parse_eq_blob(blob: bytes):
    g0, g1, num = struct.unpack_from("<ffI", blob, 0)
    bands = [struct.unpack_from("<ifff", blob, 12 + i * 16) for i in range(num)]
    return g0, g1, num, bands


def bes_biquad(itype: int, gain_db: float, fc: float, q: float, fs: float = 48000.0):
    """Exact RBJ biquad formulas verified against BTH iir_coefs_generate."""
    if fc / fs >= 0.5 or fc <= 0.0 or q <= 0.0:
        return (1.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    w0 = 2.0 * math.pi * fc / fs
    sin_w, cos_w = math.sin(w0), math.cos(w0)
    alpha = sin_w / (2.0 * q)
    if itype == 0:  # LOW_SHELF
        A = 10.0 ** (gain_db / 40.0)
        sq = 2.0 * math.sqrt(A) * alpha
        a0 = (A + 1.0) + (A - 1.0) * cos_w + sq
        b = (
            A * ((A + 1.0) - (A - 1.0) * cos_w + sq) / a0,
            2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w) / a0,
            A * ((A + 1.0) - (A - 1.0) * cos_w - sq) / a0,
        )
        a = (1.0, -2.0 * ((A - 1.0) + (A + 1.0) * cos_w) / a0, ((A + 1.0) + (A - 1.0) * cos_w - sq) / a0)
    elif itype == 1:  # PEAK
        A = 10.0 ** (gain_db / 40.0)
        a0 = 1.0 + alpha / A
        b = ((1.0 + alpha * A) / a0, -2.0 * cos_w / a0, (1.0 - alpha * A) / a0)
        a = (1.0, -2.0 * cos_w / a0, (1.0 - alpha / A) / a0)
    elif itype == 2:  # HIGH_SHELF
        A = 10.0 ** (gain_db / 40.0)
        sq = 2.0 * math.sqrt(A) * alpha
        a0 = (A + 1.0) - (A - 1.0) * cos_w + sq
        b = (
            A * ((A + 1.0) + (A - 1.0) * cos_w + sq) / a0,
            -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w) / a0,
            A * ((A + 1.0) + (A - 1.0) * cos_w - sq) / a0,
        )
        a = (1.0, 2.0 * ((A - 1.0) - (A + 1.0) * cos_w) / a0, ((A + 1.0) - (A - 1.0) * cos_w - sq) / a0)
    elif itype == 3:  # LOW_PASS
        a0 = 1.0 + alpha
        b = ((1.0 - cos_w) / (2.0 * a0), (1.0 - cos_w) / a0, (1.0 - cos_w) / (2.0 * a0))
        a = (1.0, -2.0 * cos_w / a0, (1.0 - alpha) / a0)
    elif itype == 4:  # HIGH_PASS
        a0 = 1.0 + alpha
        b = ((1.0 + cos_w) / (2.0 * a0), -(1.0 + cos_w) / a0, (1.0 + cos_w) / (2.0 * a0))
        a = (1.0, -2.0 * cos_w / a0, (1.0 - alpha) / a0)
    else:
        return (1.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    return b, a


def eval_eq_db(eq, freqs: list[int], fs: float = 48000.0, include_master: bool = True) -> list[float]:
    g0, _g1, _num, bands = eq
    base_gain = 10.0 ** ((g0 if include_master else 0.0) / 20.0)
    biquads = [bes_biquad(t, g, fc, q, fs) for t, g, fc, q in bands]
    out = []
    for f in freqs:
        w = 2.0 * math.pi * f / fs
        z1 = cmath.exp(-1j * w)
        z2 = z1 * z1
        H = complex(base_gain, 0.0)
        for (b0, b1, b2), (a0, a1, a2) in biquads:
            H *= (b0 + b1 * z1 + b2 * z2) / (a0 + a1 * z1 + a2 * z2)
        out.append(20.0 * math.log10(max(abs(H), 1e-12)))
    return out


def slot_name(s: int) -> str:
    if s == 30:
        return "Special/Slot30"
    p_idx, c_idx = divmod(s, 6)
    return f"{PRESETS[p_idx][1]}[{ANC_MODES[c_idx][1]}]"


def find_opkg_info(vdir: str) -> tuple[int | None, str]:
    for fn in sorted(os.listdir(vdir)):
        fp = os.path.join(vdir, fn)
        if os.path.isfile(fp) and not fn.endswith("_raw.bin"):
            data = open(fp, "rb").read()
            if data[:4] == b"OPKG":
                return len(data), hashlib.sha256(data).hexdigest()
    return None, "-"


def main():
    ap = argparse.ArgumentParser(description="13-version audio/EQ/DSP comparison for OnePlus Buds Pro 3.")
    ap.add_argument(
        "--firmwares-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "firmwares"),
        help="Directory containing <ver>/ap_<ver>_raw.bin folders",
    )
    ap.add_argument("--bands", action="store_true", help="Print full biquad filter lists for Era 1/2/3 Dynaudio & Balanced")
    args = ap.parse_args()

    versions = [
        v for v in DEFAULT_VERSIONS
        if os.path.isfile(os.path.join(args.firmwares_dir, v, f"ap_{v}_raw.bin"))
    ]
    if not versions:
        sys.exit(f"No ap_<ver>_raw.bin files found under {args.firmwares_dir}")

    meta = {}
    for v in versions:
        vdir = os.path.join(args.firmwares_dir, v)
        raw = open(os.path.join(vdir, f"ap_{v}_raw.bin"), "rb").read()
        opkg_sz, opkg_sha = find_opkg_info(vdir)

        m_bth = re.search(rb"BUILD_DATE=([^\n]+)\nREV_INFO=([0-9a-zA-Z_-]+):best1603_ibrt_anc", raw)
        m_dsp = re.search(rb"BUILD_DATE=([^\n]+)\nREV_INFO=([0-9a-zA-Z_-]+):best1600_dsp", raw)
        m_lhdc = re.search(rb"BES-LHDC-([0-9._]+)", raw)
        m_gs = re.search(rb"OPLUS_LEO_HC_V([0-9.]+)", raw)
        fir_patched = raw.find(b"[%s] flag = 0x%x st->fir_flag = 0x%x\x00") != -1

        p1, p2 = find_eq_ptr_tables(raw)
        h1 = extract_slots(raw, p1)
        h2 = extract_slots(raw, p2)

        meta[v] = {
            "raw": raw,
            "raw_sha": hashlib.sha256(raw).hexdigest(),
            "opkg_sz": opkg_sz,
            "opkg_sha": opkg_sha,
            "bth_date": m_bth.group(1).decode("ascii").strip() if m_bth else "?",
            "bth_rev": m_bth.group(2).decode("ascii") if m_bth else "?",
            "dsp_date": m_dsp.group(1).decode("ascii").strip() if m_dsp else "?",
            "dsp_rev": m_dsp.group(2).decode("ascii") if m_dsp else "?",
            "lhdc": m_lhdc.group(1).decode("ascii") if m_lhdc else "?",
            "gs": m_gs.group(1).decode("ascii") if m_gs else "?",
            "fir_patched": fir_patched,
            "ptr_h1": p1,
            "ptr_h2": p2,
            "h1": h1,
            "h2": h2,
            "h1_md5": hashlib.md5(b"".join(h1)).hexdigest()[:12],
            "h2_md5": hashlib.md5(b"".join(h2)).hexdigest()[:12],
        }

    # Verify HiFi4 DSP (best1600_dsp) byte-exact identity against v121 reference (953,865 B)
    hifi_ref_ok = {}
    if "121" in meta:
        r121 = meta["121"]["raw"]
        rev_pat = b"REV_INFO=a182a7c:best1600_dsp"
        pos121 = r121.find(rev_pat)
        hifi_lo, hifi_hi = 0x310DF3, 0x3F9BFC
        hifi_ref = r121[hifi_lo:hifi_hi]
        cust_ref = r121[0x41ED7C : 0x41ED7C + 92]
        pat600 = struct.pack("<f", 600.0)
        static_ref = r121[0x3F9BFC : 0x3F9BFC + 0x24000]
        for v in versions:
            r = meta[v]["raw"]
            pv = r.find(rev_pat)
            if pv != -1:
                sh = pv - pos121
                same_hifi = r[hifi_lo + sh : hifi_hi + sh] == hifi_ref
                av = r[hifi_hi + sh : hifi_hi + sh + len(static_ref)]
                d_stat = sum(
                    1
                    for i in range(0, len(static_ref), 4)
                    if static_ref[i : i + 4] != av[i : i + 4]
                    and not (
                        is_reloc_ptr(struct.unpack_from("<I", static_ref, i)[0])
                        and is_reloc_ptr(struct.unpack_from("<I", av, i)[0])
                    )
                )
                p600 = r.find(pat600, hifi_hi + sh)
                cust_ok = p600 != -1 and r[p600 - 20 : p600 - 20 + 92] == cust_ref
                hifi_ref_ok[v] = (same_hifi, d_stat, cust_ok)
            else:
                p600 = r.find(pat600, len(r) - 0x40000)
                cust_ok = p600 != -1 and r[p600 - 20 : p600 - 20 + 92] == cust_ref
                hifi_ref_ok[v] = (False, -1, cust_ok)

    # Era labels by Global H1 MD5
    era_map = {}
    era_idx = 0
    for v in versions:
        m = meta[v]["h1_md5"]
        if m not in era_map:
            era_idx += 1
            era_map[m] = f"Era {era_idx}"

    print("=" * 144)
    print("1. MASTER OVERVIEW — ALL 13 OFFICIAL ONEPLUS BUDS PRO 3 FIRMWARES (v103 -> v143)")
    print("=" * 144)
    print(
        f"{'Ver':>4} | {'Era':>5} | {'BTH Build Date':>20} | {'Raw Size':>9} | {'Global H1 MD5':>13} | "
        f"{'India H2 MD5':>12} | {'HiFi4 DSP':>14} | {'LHDC':>8} | {'ANC M55':>7} | {'5-Band':>6}"
    )
    print("-" * 144)
    for v in versions:
        m = meta[v]
        same_hifi, _dstat, cust_ok = hifi_ref_ok.get(v, (False, -1, False))
        dsp_tag = f"{m['dsp_rev'][:7]}" + (" (SAME)" if same_hifi else "")
        lhdc_short = m["lhdc"].split("_")[0]
        print(
            f"v{v:>3} | {era_map[m['h1_md5']]:>5} | {m['bth_date']:>20} | {len(m['raw']):>9,d} | "
            f"{m['h1_md5']:>13} | {m['h2_md5']:>12} | {dsp_tag:>14} | {lhdc_short:>8} | "
            f"{'patched' if m['fir_patched'] else 'orig':>7} | {'SAME' if cust_ok else 'DIFF':>6}"
        )

    print("\n" + "=" * 144)
    print("2. SHA-256 INTEGRITY TABLE (OPKG CONTAINER & DECOMPRESSED ap_raw.bin)")
    print("=" * 144)
    for v in versions:
        m = meta[v]
        osz = f"{m['opkg_sz']:>9,d}" if m["opkg_sz"] else "        -"
        print(f"v{v:>3} | OPKG: {osz} B  sha256={m['opkg_sha'][:24]}... | RAW: {len(m['raw']):>9,d} B  sha256={m['raw_sha'][:24]}...")

    # Era-to-Era exact slot diffs
    if all(x in meta for x in ("111", "117", "121", "129", "143")):
        print("\n" + "=" * 144)
        print("3. EXACT EQ SLOT DIFFS ACROSS THE 3 SOUND ERAS (31 SLOTS EACH FOR GLOBAL H1 & INDIA H2)")
        print("=" * 144)
        pairs = [
            ("v103..v111 internal (103 vs 111)", "103", "111"),
            ("Era 1 -> Era 2 (v111 -> v117)", "111", "117"),
            ("v117..v121 internal (117 vs 121)", "117", "121"),
            ("Era 2 -> Era 3 (v121 -> v129)", "121", "129"),
            ("v129..v143 internal (129 vs 143)", "129", "143"),
        ]
        for title, va, vb in pairs:
            if va not in meta or vb not in meta:
                continue
            d1 = [i for i in range(EQ_SLOTS) if meta[va]["h1"][i] != meta[vb]["h1"][i]]
            d2 = [i for i in range(EQ_SLOTS) if meta[va]["h2"][i] != meta[vb]["h2"][i]]
            print(f"{title:34s} | Global H1: {len(d1):2d}/31 changed | India H2: {len(d2):2d}/31 changed")
            if d1 and len(d1) <= 12:
                print(f"    Global H1 changed: {[slot_name(i) for i in d1]}")
            if d2 and len(d2) <= 16 and d2 != d1:
                unchanged_h2 = [i for i in range(EQ_SLOTS) if meta[va]["h2"][i] == meta[vb]["h2"][i]]
                print(f"    India  H2 UNCHANGED ({len(unchanged_h2)}/31): {[slot_name(i) for i in unchanged_h2]}")

        # Highlight Balanced(v111) -> Bold(v117+) migration
        same_bal_bold = [
            ANC_MODES[c][1] for c in range(6)
            if meta["111"]["h1"][c] == meta["117"]["h1"][6 + c]
        ]
        same_bass = [
            ANC_MODES[c][1] for c in range(6)
            if meta["111"]["h1"][18 + c] == meta["143"]["h1"][18 + c]
        ]
        print(f"\n  v111 Balanced -> v117+ Bold byte-identical ANC columns ({len(same_bal_bold)}/6): {same_bal_bold}")
        print(f"  v103..v143 Bass byte-identical ANC columns ({len(same_bass)}/6): {same_bass}")

        # Verify India H2 legacy-curve preservation in v143
        h2_still_v111 = [i for i in range(EQ_SLOTS) if meta["143"]["h2"][i] == meta["111"]["h2"][i]]
        print(f"  India H2 slots in v143 STILL byte-identical to v103/v111 ({len(h2_still_v111)}/31): {[slot_name(i) for i in h2_still_v111]}")

        # Frequency response tables (Global H1, ANC Off = col 5) across Era 1 (v111), Era 2 (v121), Era 3 (v143)
        print("\n" + "=" * 144)
        print("4. FREQUENCY RESPONSE (dB, WITH MASTER GAIN) — GLOBAL H1, ANC OFF (mode=8) — ALL 5 PRESETS ACROSS 3 ERAS")
        print("=" * 144)
        hdr = f"{'Preset / Era':24s} | {'g0':>5} | {'N':>2} |" + "".join(f"{f:>6d}" for f in FREQS_SUMMARY)
        print(hdr)
        print("-" * len(hdr))
        for pi, pname in PRESETS:
            s = pi * 6 + 5  # ANC Off
            curves = {}
            for era_lbl, ver in [("Era1 v103-111", "111"), ("Era2 v117-121", "121"), ("Era3 v129-143", "143")]:
                eq = parse_eq_blob(meta[ver]["h1"][s])
                resp = eval_eq_db(eq, FREQS_SUMMARY, include_master=True)
                curves[ver] = resp
                print(f"{pname + ' ' + era_lbl:24s} | {eq[0]:+5.1f} | {eq[2]:2d} |" + "".join(f"{x:+6.1f}" for x in resp))
            # Print deltas if non-zero
            d21 = [b - a for a, b in zip(curves["111"], curves["121"])]
            d32 = [b - a for a, b in zip(curves["121"], curves["143"])]
            if max(abs(x) for x in d21) > 0.05:
                print(f"  Delta (Era2 - Era1)    |       |    |" + "".join(f"{x:+6.1f}" for x in d21))
            if max(abs(x) for x in d32) > 0.05:
                print(f"  Delta (Era3 - Era2)    |       |    |" + "".join(f"{x:+6.1f}" for x in d32))
            print("-" * len(hdr))

        print("\n" + "=" * 144)
        print("5. DYNAUDIO FEATURED DELTA ACROSS ALL 6 ANC MODES (GLOBAL H1, INCLUDING MASTER GAIN)")
        print("=" * 144)
        hdr2 = f"{'ANC Mode / Transition':32s} |" + "".join(f"{f:>6d}" for f in FREQS_SUMMARY)
        print(hdr2)
        print("-" * len(hdr2))
        for col, mcode, mlabel in ANC_MODES:
            s = 24 + col
            r1 = eval_eq_db(parse_eq_blob(meta["111"]["h1"][s]), FREQS_SUMMARY, include_master=True)
            r2 = eval_eq_db(parse_eq_blob(meta["121"]["h1"][s]), FREQS_SUMMARY, include_master=True)
            r3 = eval_eq_db(parse_eq_blob(meta["143"]["h1"][s]), FREQS_SUMMARY, include_master=True)
            d21 = [b - a for a, b in zip(r1, r2)]
            d32 = [b - a for a, b in zip(r2, r3)]
            print(f"{mlabel:20s} Era2-Era1   |" + "".join(f"{x:+6.1f}" for x in d21))
            print(f"{mlabel:20s} Era3-Era2   |" + "".join(f"{x:+6.1f}" for x in d32))

        print("\n" + "=" * 144)
        print("6. REGIONAL DIFFERENCE IN v143: INDIA (H2) MINUS GLOBAL (H1) — ANC OFF (mode=8)")
        print("=" * 144)
        print(f"{'Preset (v143 ANC Off)':24s} | {'dg0':>5} | {'Shape (dB, excl. +4 dB master gain)':>35}")
        print(f"{'':24s} | {'':>5} |" + "".join(f"{f:>6d}" for f in FREQS_SUMMARY))
        print("-" * 114)
        for pi, pname in PRESETS:
            s = pi * 6 + 5
            e1 = parse_eq_blob(meta["143"]["h1"][s])
            e2 = parse_eq_blob(meta["143"]["h2"][s])
            d_shape = [
                b - a
                for a, b in zip(
                    eval_eq_db(e1, FREQS_SUMMARY, include_master=False),
                    eval_eq_db(e2, FREQS_SUMMARY, include_master=False),
                )
            ]
            print(f"{pname:24s} | {e2[0]-e1[0]:+5.1f} |" + "".join(f"{x:+6.1f}" for x in d_shape))

        if args.bands:
            print("\n" + "=" * 144)
            print("7. EXACT BIQUAD BAND PARAMETERS — DYNAUDIO FEATURED (GLOBAL H1, ANC OFF)")
            print("=" * 144)
            for lbl, ver in [("Era 1 (v103-v111)", "111"), ("Era 2 (v117-v121)", "121"), ("Era 3 (v129-v143)", "143")]:
                g0, g1, num, bands = parse_eq_blob(meta[ver]["h1"][29])
                print(f"\n--- {lbl}: g0={g0:+.1f} dB, g1={g1:+.1f} dB, num_bands={num} ---")
                for idx, (t, g, fc, q) in enumerate(bands, 1):
                    print(f"  Band {idx:2d}: {TYPE_NAMES.get(t, str(t)):10s} | fc={fc:8.1f} Hz | gain={g:+6.2f} dB | Q={q:5.2f}")


if __name__ == "__main__":
    main()
