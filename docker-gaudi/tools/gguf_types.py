#!/usr/bin/env python3
"""Per-tensor-type census of a GGUF file (the GGUF tensor-info block only).

Reads the header, skips the key/value block, then walks the tensor-info
records (name, n_dims, dims[], ggml type, data offset) and reports, per
ggml type: tensor count, logical byte total (sum of n_blocks * block_bytes)
and share of the model's tensor bytes; F32 entries are then expanded to
name + shape so a MUL_MAT weight can be told apart from a norm / bias /
router vector.

The byte total is *logical* (the number of bytes a tensor occupies at its
ggml type density). It deliberately excludes per-tensor alignment padding and
the metadata block, so the shares are of the tensor population, not of the
file size (the file size is printed separately for a sanity check).

Usage:  gguf_types.py <model.gguf> [--f32-only] [--type <name>] [--top N]
        python -I docker-gaudi/tools/gguf_types.py models/x.gguf

  --f32-only   only the per-type table, skip the F32 name/shape expansion
  --top N      expand the top N types by bytes as well (default: only f32)
  --type NAME  expand the entries of one named type (repeatable)

The type table below is the ggml type enum -> (name, block_size, block_bytes)
copy of ggml.c's type_traits at the dev tree this records against; a GGUF
type number not in the table is reported as `type<id>` with unknown bytes.
"""

import struct
import sys
from collections import Counter, defaultdict

# ggml enum value -> (type_name, nelements_per_block, bytes_per_block)
# Derived from <dev>/ggml/src/ggml.c type_traits and ggml-common.h's
# static_assert(sizeof(block_*)) lines.  Keep in sync; an unknown id prints
# as type<id> and its bytes are counted as 0.
TYPES = {
    0:  ("f32",     1,   4),
    1:  ("f16",     1,   2),
    2:  ("q4_0",    32,  18),
    3:  ("q4_1",    32,  20),
    4:  ("q4_2",    0,   0),   # removed
    5:  ("q4_3",    0,   0),   # removed
    6:  ("q5_0",    32,  22),
    7:  ("q5_1",    32,  24),
    8:  ("q8_0",    32,  34),
    9:  ("q8_1",    32,  36),
    10: ("q2_K",    256, 84),
    12: ("q4_K",    256, 144),
    13: ("q5_K",    256, 176),
    14: ("q6_K",    256, 210),
    15: ("q8_K",    256, 292),
    16: ("iq2_xxs", 256, 66),
    17: ("iq2_xs",  256, 74),
    18: ("iq3_xxs", 256, 98),
    19: ("iq1_s",   256, 50),
    20: ("iq4_nl",  32,  18),
    21: ("iq3_s",   256, 110),
    22: ("iq2_s",   256, 82),
    23: ("iq4_xs",  256, 136),
    24: ("i8",      1,   1),
    25: ("i16",     1,   2),
    26: ("i32",     1,   4),
    27: ("i64",     1,   8),
    28: ("f64",     1,   8),
    29: ("iq1_m",   256, 56),
    30: ("bf16",    1,   2),
    34: ("tq1_0",   256, 54),
    35: ("tq2_0",   256, 66),
    39: ("mxfp4",   32,  17),
    40: ("nvfp4",   64,  36),
    41: ("q1_0",    128, 18),
    42: ("q2_0",    64,  18),
    43: ("f8_e4m3", 1,   1),
}
TYPES[11] = ("q3_K", 256, 110)

# GGUF kv value types
GGUF_UINT8, GGUF_INT8, GGUF_UINT16, GGUF_INT16 = 0, 1, 2, 3
GGUF_UINT32, GGUF_INT32, GGUF_FLOAT32, GGUF_BOOL = 4, 5, 6, 7
GGUF_STRING, GGUF_ARRAY, GGUF_UINT64, GGUF_INT64, GGUF_FLOAT64 = 8, 9, 10, 11, 12

VAL_SIZE = {
    GGUF_UINT8: 1, GGUF_INT8: 1, GGUF_UINT16: 2, GGUF_INT16: 2,
    GGUF_UINT32: 4, GGUF_INT32: 4, GGUF_FLOAT32: 4, GGUF_BOOL: 1,
    GGUF_UINT64: 8, GGUF_INT64: 8, GGUF_FLOAT64: 8,
}


def read(rf, fmt):
    return struct.unpack(fmt, rf.read(struct.calcsize(fmt)))[0]


def read_string(rf):
    n = read(rf, "<Q")
    data = rf.read(n)
    return data.decode("utf-8", "replace")


def skip_value(rf, vtype):
    """Advance past one kv value without materialising it."""
    if vtype in VAL_SIZE:
        rf.read(VAL_SIZE[vtype])
    elif vtype == GGUF_STRING:
        n = read(rf, "<Q")
        rf.read(n)
    elif vtype == GGUF_ARRAY:
        et = read(rf, "<I")
        cnt = read(rf, "<Q")
        if et in VAL_SIZE:
            rf.read(cnt * VAL_SIZE[et])
        elif et == GGUF_STRING:
            for _ in range(cnt):
                n = read(rf, "<Q")
                rf.read(n)
        else:
            # nested arrays are not emitted by any GGUF writer we know of
            raise ValueError("nested array kv value (type %d)" % et)
    else:
        raise ValueError("unknown GGUF kv value type %d" % vtype)


def type_name(tid):
    return TYPES.get(tid, ("type%d" % tid, 0, 0))[0]


def tensor_bytes(tid, nelements):
    _name, blck, bbytes = TYPES.get(tid, ("type%d" % tid, 0, 0))
    if blck == 0:
        return 0
    nblocks = (nelements + blck - 1) // blck
    return nblocks * bbytes


def parse(path):
    with open(path, "rb") as rf:
        magic = read(rf, "<I")
        if magic != 0x46554747:  # 'GGUF'
            raise ValueError("%s: not a GGUF file (magic 0x%08x)" % (path, magic))
        version = read(rf, "<I")
        n_tensors = read(rf, "<Q")
        n_kv = read(rf, "<Q")
        align = 32
        for _ in range(n_kv):
            key = read_string(rf)
            vtype = read(rf, "<I")
            if key == "general.alignment" and vtype == GGUF_UINT32:
                align = read(rf, "<I")
            else:
                skip_value(rf, vtype)
        tensors = []
        for _ in range(n_tensors):
            name = read_string(rf)
            n_dims = read(rf, "<I")
            dims = [read(rf, "<Q") for _ in range(n_dims)]
            tid = read(rf, "<I")
            offset = read(rf, "<Q")
            nelements = 1
            for d in dims:
                nelements *= d
            tensors.append({
                "name": name, "dims": dims, "type": tid,
                "offset": offset, "nelements": nelements,
                "bytes": tensor_bytes(tid, nelements),
            })
    return version, n_tensors, align, tensors


def fmt_bytes(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return "%.2f %s" % (n, unit) if unit != "B" else "%d B" % n
        n /= 1024.0


def shape(t):
    return "x".join(str(d) for d in t["dims"])


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    path = argv[1]
    f32_only = "--f32-only" in argv
    top = 0
    if "--top" in argv:
        top = int(argv[argv.index("--top") + 1])
    want_types = []
    for i, a in enumerate(argv):
        if a == "--type" and i + 1 < len(argv):
            want_types.append(argv[i + 1])

    version, n_tensors, align, tensors = parse(path)
    total_bytes = sum(t["bytes"] for t in tensors)
    import os
    file_size = os.path.getsize(path)

    print("file: %s" % path)
    print("GGUF version %d, %d tensors, %d tensors parsed, alignment %d"
          % (version, n_tensors, len(tensors), align))
    print("logical tensor bytes: %s; file size: %s (metadata + padding omitted)"
          % (fmt_bytes(total_bytes), fmt_bytes(file_size)))
    print()

    counts = Counter(t["type"] for t in tensors)
    bytes_by = defaultdict(int)
    for t in tensors:
        bytes_by[t["type"]] += t["bytes"]

    print("%-9s %8s %14s %8s  %s" % ("type", "tensors", "bytes", "share", "B/elt"))
    for tid, cnt in sorted(counts.items(), key=lambda kv: -bytes_by[kv[0]]):
        share = (bytes_by[tid] / total_bytes * 100.0) if total_bytes else 0.0
        bpe = 0.0
        if tid in TYPES and TYPES[tid][1]:
            bpe = TYPES[tid][2] / TYPES[tid][1]
        print("%-9s %8d %14s %7.2f%%  %.4f"
              % (type_name(tid), cnt, fmt_bytes(bytes_by[tid]), share, bpe))
    print()

    # expansion: f32 by default, plus any --type names, plus top N types
    expand = set()
    if not f32_only:
        expand.add(0)
    wanted_ids = {tid for tid, (nm, _b, _s) in TYPES.items() if nm in want_types}
    expand |= wanted_ids
    if top:
        ranked = sorted(counts, key=lambda kv: -bytes_by[kv])
        expand |= set(ranked[:top])

    for tid in sorted(expand):
        rows = [t for t in tensors if t["type"] == tid]
        if not rows:
            continue
        print("== %s entries: %d tensors, %s =="
              % (type_name(tid), len(rows), fmt_bytes(bytes_by[tid])))
        for t in sorted(rows, key=lambda t: -t["bytes"]):
            print("  %-52s %-14s %s" % (t["name"], shape(t), fmt_bytes(t["bytes"])))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
