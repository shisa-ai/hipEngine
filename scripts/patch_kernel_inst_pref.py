#!/usr/bin/env python3
"""Copy a hipEngine JIT cache with every kernel's INST_PREF_SIZE rewritten.

usage: python3 scripts/patch_kernel_inst_pref.py OUT_CACHE [--value 0] [--src ~/.cache/hipengine/build]
then:  HIPENGINE_BUILD_CACHE_ROOT=OUT_CACHE hipengine serve ...

INST_PREF_SIZE (COMPUTE_PGM_RSRC3 bits 4-9, in 128-byte units, gfx11) is how much code a
wave prefetches at launch. LLVM sets it to min(code size, 63 units). This rewrites the
64-byte kernel descriptors in place, so an A/B changes no instruction. The source cache is
never modified. Kernels in prebuilt libraries (AOTriton) are outside the cache and unchanged.
"""
from __future__ import annotations

import argparse
import shutil
import struct
from pathlib import Path

MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def device_elfs(blob: bytes):
    at = blob.find(MAGIC)
    while at >= 0:
        count, = struct.unpack_from("<Q", blob, at + 24)
        entry = at + 32
        for _ in range(count):
            offset, size, name_len = struct.unpack_from("<QQQ", blob, entry)
            name = blob[entry + 24 : entry + 24 + name_len]
            entry += 24 + name_len
            if size and b"amdgcn" in name:
                yield at + offset
        at = blob.find(MAGIC, at + 1)


def descriptors(blob: bytes, elf: int):
    """Yield the file offset of each kernel descriptor's COMPUTE_PGM_RSRC3 word."""
    table, = struct.unpack_from("<Q", blob, elf + 40)
    entry_size, count = struct.unpack_from("<HH", blob, elf + 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", blob, elf + table + i * entry_size) for i in range(count)]
    for _, kind, _, _, offset, size, link, _, _, _ in sections:
        if kind != 11:  # SHT_DYNSYM
            continue
        names = elf + sections[link][4]
        for at in range(elf + offset, elf + offset + size, 24):
            name, _, _, section, value, length = struct.unpack_from("<IBBHQQ", blob, at)
            end = blob.index(b"\0", names + name)
            if length == 64 and blob[names + name : end].endswith(b".kd"):
                yield elf + sections[section][4] + value - sections[section][3] + 44


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--value", type=int, default=0, choices=range(64), metavar="0-63")
    parser.add_argument("--src", type=Path, default=Path("~/.cache/hipengine/build").expanduser())
    args = parser.parse_args()
    shutil.copytree(args.src, args.out)  # refuses an existing directory
    files = kernels = changed = 0
    for path in args.out.rglob("*.so"):
        blob = bytearray(path.read_bytes())
        words = [w for elf in device_elfs(bytes(blob)) for w in descriptors(bytes(blob), elf)]
        for at in words:
            old, = struct.unpack_from("<I", blob, at)
            new = old & ~(63 << 4) | args.value << 4
            changed += new != old
            struct.pack_into("<I", blob, at, new)
        if words:
            path.write_bytes(blob)
            files, kernels = files + 1, kernels + len(words)
            check = path.read_bytes()
            assert all(struct.unpack_from("<I", check, at)[0] >> 4 & 63 == args.value for at in words)
    print(f"{files} files, {kernels} kernels, {changed} changed to INST_PREF_SIZE={args.value}")
    return 0 if changed else 1


if __name__ == "__main__":
    raise SystemExit(main())
