#!/usr/bin/env python3
"""
OPKG v1 firmware container parser, SHA-256 verifier, and BES multi-chunk LZMA unpacker
for OnePlus Buds Pro 3 (productId = 0x064014, BES2700YP / best1603 platform).

Container layout reverse-engineered from HeyMelody FirmwareUtils.kt.
BES chunk header: 8x uint32 (<8I):
  magic (0x55AA66BB), blk_len, hdr_len (0x20), total_chunks, chunk_idx, flags, raw_sz, comp_sz
  followed by `comp_sz` bytes of raw LZMA stream and a 4-byte trailing checksum (pos += blk_len).

Usage:
  python opkg_unpacker.py <opkg_file> [more_files...]
  python opkg_unpacker.py <opkg_file> -o <out_dir>
  python opkg_unpacker.py <opkg_file> --no-decompress
"""

import argparse
import hashlib
import json
import lzma
import os
import struct
import sys

OPKG_MAGIC = 0x474B504F  # "OPKG"
BES_CHUNK_MAGIC = 0x55AA66BB


def decode_digits(raw: bytes) -> str:
    return "".join(chr(b + 48 if b < 10 else b) for b in raw)


def decode_cstr(raw: bytes) -> str:
    nul = raw.find(b"\x00")
    if nul != -1:
        raw = raw[:nul]
    return raw.decode("utf-8", errors="replace")


def decompress_bes_lzma(data: bytes) -> tuple[bytes, int]:
    """Decompress BES multi-chunk LZMA payload (ap.bin) into raw flash image."""
    pos = 0
    out = bytearray()
    chunks = 0
    while pos + 32 <= len(data):
        magic, blk_len, hdr_len, total_chunks, idx, _flags, raw_sz, comp_sz = struct.unpack_from(
            "<8I", data, pos
        )
        if magic != BES_CHUNK_MAGIC:
            raise ValueError(
                f"Unexpected BES chunk magic 0x{magic:08x} at offset 0x{pos:x} (expected 0x{BES_CHUNK_MAGIC:08x})"
            )
        payload = data[pos + hdr_len : pos + hdr_len + comp_sz]
        dec = lzma.decompress(payload)
        if len(dec) != raw_sz:
            raise ValueError(f"Chunk {idx}/{total_chunks}: decompressed {len(dec)} B != expected {raw_sz} B")
        out.extend(dec)
        chunks += 1
        pos += blk_len
    if pos != len(data):
        raise ValueError(f"Trailing bytes after BES chunks: stopped at {pos}/{len(data)}")
    return bytes(out), chunks


def parse_opkg(path: str, extract_dir: str | None = None, decompress_ap: bool = True) -> dict:
    with open(path, "rb") as f:
        data = f.read()

    sha256 = hashlib.sha256(data).hexdigest()

    pos = 0
    magic = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    if magic != OPKG_MAGIC:
        raise ValueError(f"Not an OPKG file (magic=0x{magic:08x}, first 16={data[:16]!r})")

    proto_ver = data[pos]
    pos += 1
    if proto_ver != 1:
        raise ValueError(f"Unsupported OPKG protocolVersion={proto_ver}")

    hdr_len = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    hdr = data[pos : pos + hdr_len]
    pos += hdr_len

    hash_id = hdr[0]
    pkg_hash = hdr[1:33].hex()
    pkg_len = struct.unpack_from("<I", hdr, 33)[0]
    pkg_type = hdr[37]
    product_id = struct.unpack_from("<I", hdr, 38)[0]
    manufacturer = hdr[42]
    hard_ver = decode_digits(hdr[43:45])
    section_count = hdr[45]

    sections = []
    for _ in range(section_count):
        sec_len = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        s = data[pos : pos + sec_len]
        pos += sec_len
        sec_id = s[0]
        name = decode_cstr(s[1:33])
        soft_ver = decode_digits(s[33:36])
        build_time = decode_cstr(s[36:60])
        size_comp, size_raw = struct.unpack_from("<II", s, 60)
        raw_hash = s[68:100].hex()
        offset = struct.unpack_from("<I", s, 100)[0]
        comp_hash = s[104:136].hex() if len(s) >= 136 else ""

        payload_len = size_comp if size_comp > 0 else size_raw
        payload = data[offset : offset + payload_len]
        actual_sha = hashlib.sha256(payload).hexdigest()

        sec_info = {
            "id": sec_id,
            "name": name,
            "softVersion": soft_ver,
            "buildTime": build_time,
            "sizeCompress": size_comp,
            "sizeRaw": size_raw,
            "offset": offset,
            "hash": raw_hash,
            "hashCompress": comp_hash,
            "actualPayloadSha256": actual_sha,
        }

        if extract_dir:
            os.makedirs(extract_dir, exist_ok=True)
            safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name) or f"sec_{sec_id}"
            out_file = os.path.join(extract_dir, f"{sec_id:02d}_{safe}.bin")
            with open(out_file, "wb") as out:
                out.write(payload)
            sec_info["extractedPath"] = out_file

            if decompress_ap and len(payload) >= 4 and struct.unpack_from("<I", payload, 0)[0] == BES_CHUNK_MAGIC:
                raw_img, chunks = decompress_bes_lzma(payload)
                raw_name = f"ap_{soft_ver}_raw.bin" if soft_ver.isdigit() else f"{safe}_raw.bin"
                raw_path = os.path.join(extract_dir, raw_name)
                with open(raw_path, "wb") as out_raw:
                    out_raw.write(raw_img)
                dec_sha = hashlib.sha256(raw_img).hexdigest()
                sec_info["decompressedChunks"] = chunks
                sec_info["decompressedSize"] = len(raw_img)
                sec_info["decompressedSha256"] = dec_sha
                sec_info["rawSha256Match"] = dec_sha == raw_hash
                sec_info["decompressedPath"] = raw_path

        sections.append(sec_info)

    return {
        "file": path,
        "size": len(data),
        "sha256": sha256,
        "protocolVersion": proto_ver,
        "header": {
            "hashId": hash_id,
            "pkgHash": pkg_hash,
            "pkgLen": pkg_len,
            "pkgType": pkg_type,
            "productId": f"0x{product_id:06X}",
            "manufacturer": manufacturer,
            "hardVersion": hard_ver,
            "sectionCount": section_count,
            "headerEndOffset": pos,
        },
        "sections": sections,
    }


def main():
    ap = argparse.ArgumentParser(description="Unpack & verify OnePlus/OPPO OPKG v1 + BES LZMA firmware.")
    ap.add_argument("files", nargs="+", help="Path(s) to OPKG firmware file(s)")
    ap.add_argument("-o", "--out-dir", help="Output directory (only when unpacking a single file)")
    ap.add_argument("--no-decompress", action="store_true", help="Skip BES LZMA decompression")
    args = ap.parse_args()

    if args.out_dir and len(args.files) > 1:
        ap.error("-o/--out-dir can only be used with a single input file")

    for p in args.files:
        out_dir = args.out_dir or (os.path.splitext(p)[0] + "_unpacked")
        info = parse_opkg(p, out_dir, decompress_ap=not args.no_decompress)
        print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
