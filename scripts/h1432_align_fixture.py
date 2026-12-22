#!/usr/bin/env python3
"""h1432: align a split-layout Qwen4-35B-A3B GGUF fixture to the fused layout.

The full-F8 fixture (h1409_qwen4_lossless_l0_39_f8.gguf, 1175 tensors) stores
three dense BF16 weight pairs split where the Q4 file has fused tensors; the
loader (src/models/qwen4exp.cpp create_merged) probes the fused name and falls
back to the split pair, so full-F8 builds a different decode graph.  This
script rewrites a GGUF so the merged names exist and the split names are gone:

  blk.N.attn_qkv.weight      + blk.N.attn_gate.weight      -> blk.N.attn_qkv_gate.weight
  blk.N.ssm_beta.weight      + blk.N.ssm_alpha.weight      -> blk.N.ssm_beta_alpha.weight
  blk.N.hc_attn_down.weight  + blk.N.hc_attn_inject.weight -> blk.N.hc_attn_down_inject.weight
  blk.N.hc_ffn_down.weight   + blk.N.hc_ffn_inject.weight  -> blk.N.hc_ffn_down_inject.weight

ggml stores a 2-D tensor ne=[K, N] row-major with ne0 fastest, so the output
axis is ne[1] and the fused rows are [a | b]: the graph views take part a at
offset 0 and part b at offset ggml_row_size(type, n_a) (qwen4exp.cpp:404-409,
723-730, 1414-1417).  Every half is BF16, so each fused tensor's data is the
raw byte concatenation of half a's bytes followed by half b's bytes.

The header and KV section are copied verbatim, every untouched tensor is
copied verbatim in its original order, and a fused tensor takes the slot (file
order position) of its first half a; the second half b's slot is removed.
Data offsets are recomputed contiguously with the GGUF alignment rule used by
the llama.cpp writer (every tensor padded to `alignment`, alignment relative
to the data section start, data section start aligned from the file start).
Tensors are streamed in COPY_CHUNK pieces; the model is never held in memory.

Self-checks (any failure exits non-zero before the output is usable): a pair
with only one half, a non-BF16 half, an ne0 mismatch between halves, a fused
tensor that already exists, inconsistent layer sets, and a tensor count that
does not come out as in_count - pair_count.  The expected count is computed
from the pairs actually found and the arithmetic is printed.

Usage:
  python3 -I scripts/h1432_align_fixture.py --input IN.gguf --output OUT.gguf
  python3 -I scripts/h1432_align_fixture.py --input IN.gguf --output OUT.gguf --dry-run

Stdlib only (no numpy / gguf-py), so it also runs where only Python 3 exists.
"""
import argparse
import hashlib
import os
import re
import shutil
import struct
import sys

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_DEFAULT_ALIGNMENT = 32
COPY_CHUNK = 32 << 20
F32 = 0
BF16 = 30
F8_E4M3 = 43

# ggml type -> (block size, bytes per block); from gguf-py constants.py
QK_K = 256
QUANT_SIZES = {
    0: (1, 4), 1: (1, 2), 2: (32, 2 + 16), 3: (32, 2 + 2 + 16),
    6: (32, 2 + 4 + 16), 7: (32, 2 + 2 + 4 + 16), 8: (32, 2 + 32),
    9: (32, 2 + 2 + 32),
    10: (256, 2 + 2 + QK_K // 16 + QK_K // 4),
    11: (256, 2 + QK_K // 4 + QK_K // 8 + 12),
    12: (256, 2 + 2 + QK_K // 2 + 12),
    13: (256, 2 + 2 + QK_K // 2 + QK_K // 8 + 12),
    14: (256, 2 + QK_K // 2 + QK_K // 4 + QK_K // 16),
    15: (256, 4 + QK_K + QK_K // 8),
    16: (256, 2 + QK_K // 4), 17: (256, 2 + QK_K // 4 + QK_K // 32),
    18: (256, 2 + QK_K // 4 + QK_K // 8),
    19: (256, 2 + QK_K // 8 + QK_K // 16), 20: (32, 2 + 16),
    21: (256, 2 + QK_K // 4 + QK_K // 8 + QK_K // 32 + 4),
    22: (256, 2 + QK_K // 4 + QK_K // 16),
    23: (256, 2 + 2 + QK_K // 2 + QK_K // 64),
    24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, QK_K // 8 + QK_K // 16 + QK_K // 32),
    30: (1, 2), 34: (256, 2 + 4 * 13), 35: (256, 2 + 64),
    39: (32, 1 + 16), 40: (64, 4 + 32), 41: (128, 2 + 16), 42: (64, 2 + 16),
    43: (1, 1), 143: (128, 2 + 24 + 2),
}
TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
    41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3", 143: "PTQ1_0",
}
KV_SCALAR_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d",
}
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# (fused suffix, first half a suffix, second half b suffix); a first, then b.
PAIR_KINDS = (
    ("attn_qkv_gate", "attn_qkv", "attn_gate"),
    ("ssm_beta_alpha", "ssm_beta", "ssm_alpha"),
    ("hc_attn_down_inject", "hc_attn_down", "hc_attn_inject"),
    ("hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject"),
)
LAYER_RE = {s: re.compile(r"^blk\.(\d+)\." + re.escape(s) + r"\.weight$")
            for kind in PAIR_KINDS for s in kind}


class GGUFError(Exception):
    pass


class TensorInfo:
    __slots__ = ("name", "dims", "dtype", "offset", "nbytes", "abs_offset")

    def __init__(self, name, dims, dtype, offset):
        self.name = name
        self.dims = tuple(int(d) for d in dims)
        self.dtype = int(dtype)
        self.offset = int(offset)
        self.nbytes = 0
        self.abs_offset = 0

    def __repr__(self):
        return "TensorInfo(%r, dims=%r, type=%s, nbytes=%d)" % (
            self.name, list(self.dims), TYPE_NAMES.get(self.dtype, self.dtype), self.nbytes)


class GGUFInfo:
    def __init__(self):
        self.version = 0
        self.nkv = 0
        self.kv_end = 0
        self.alignment = GGUF_DEFAULT_ALIGNMENT
        self.data_start = 0
        self.tensors = []
        self.block_count = None
        self.recurrent_layers = None
        self.file_size = 0


class FusionPair:
    __slots__ = ("fused", "a", "b", "n_a", "n_b", "dims")

    def __init__(self, fused, a, b):
        self.fused = fused
        self.a = a
        self.b = b
        self.n_a = a.dims[1]
        self.n_b = b.dims[1]
        self.dims = (a.dims[0], self.n_a + self.n_b)


def align_up(n, align):
    return (n + align - 1) // align * align


def pad_len(n, align):
    return (align - n % align) % align


def read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise GGUFError("short read: wanted %d bytes, got %d" % (n, len(b)))
    return b


def read_u32(f):
    return struct.unpack("<I", read_exact(f, 4))[0]


def read_u64(f):
    return struct.unpack("<Q", read_exact(f, 8))[0]


def read_string(f):
    n = read_u64(f)
    if n > (1 << 30):
        raise GGUFError("implausible string length %d" % n)
    return read_exact(f, n)


def skip_string(f):
    n = read_u64(f)
    f.seek(n, os.SEEK_CUR)


def skip_scalar(f, vtype):
    fmt = KV_SCALAR_FMT.get(vtype)
    if fmt is None:
        raise GGUFError("unknown GGUF value type %d" % vtype)
    f.seek(struct.calcsize(fmt), os.SEEK_CUR)


def parse_value(f, vtype, keep):
    if vtype == GGUF_TYPE_STRING:
        if keep:
            return read_string(f).decode("utf-8", errors="replace")
        skip_string(f)
        return None
    if vtype == GGUF_TYPE_ARRAY:
        etype = read_u32(f)
        count = read_u64(f)
        if etype == GGUF_TYPE_ARRAY:
            raise GGUFError("nested GGUF arrays are not supported")
        if not keep:
            if etype == GGUF_TYPE_STRING:
                for _ in range(count):
                    skip_string(f)
            else:
                fmt = KV_SCALAR_FMT.get(etype)
                if fmt is None:
                    raise GGUFError("unknown GGUF array element type %d" % etype)
                f.seek(count * struct.calcsize(fmt), os.SEEK_CUR)
            return None
        if etype == GGUF_TYPE_STRING:
            return [read_string(f).decode("utf-8", errors="replace") for _ in range(count)]
        fmt = KV_SCALAR_FMT.get(etype)
        if fmt is None:
            raise GGUFError("unknown GGUF array element type %d" % etype)
        size = struct.calcsize(fmt)
        if count * size > (1 << 30):
            raise GGUFError("implausible array size %d" % count)
        raw = read_exact(f, count * size)
        return list(struct.unpack("<" + fmt[1] * count, raw))
    fmt = KV_SCALAR_FMT.get(vtype)
    if fmt is None:
        raise GGUFError("unknown GGUF value type %d" % vtype)
    val = struct.unpack(fmt, read_exact(f, struct.calcsize(fmt)))[0]
    return val if keep else None


def parse_gguf(path):
    """Parse header + KV + tensor infos (metadata only; data stays on disk)."""
    try:
        file_size = os.path.getsize(path)
    except OSError as e:
        raise GGUFError("cannot stat %s: %s" % (path, e))
    info = GGUFInfo()
    info.file_size = file_size
    with open(path, "rb") as f:
        magic = read_u32(f)
        if magic != GGUF_MAGIC:
            raise GGUFError("bad GGUF magic 0x%08x in %s" % (magic, path))
        info.version = read_u32(f)
        if info.version not in (2, 3):
            raise GGUFError("unsupported GGUF version %d" % info.version)
        n_tensors = read_u64(f)
        info.nkv = read_u64(f)

        alignment = GGUF_DEFAULT_ALIGNMENT
        block_count = None
        recurrent = None
        for _ in range(info.nkv):
            key = read_string(f).decode("utf-8", errors="replace")
            vtype = read_u32(f)
            keep = (key == "general.alignment" or key.endswith(".block_count")
                    or key.endswith(".attention.recurrent_layers"))
            val = parse_value(f, vtype, keep)
            if key == "general.alignment":
                if vtype != 4:
                    raise GGUFError("general.alignment must be UINT32, got type %d" % vtype)
                alignment = int(val)
            elif key.endswith(".block_count"):
                if vtype not in (4, 10):
                    raise GGUFError("%s must be an integer, got type %d" % (key, vtype))
                block_count = int(val)
            elif key.endswith(".attention.recurrent_layers"):
                if vtype != GGUF_TYPE_ARRAY:
                    raise GGUFError("%s must be an array" % key)
                recurrent = val
        info.kv_end = f.tell()
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise GGUFError("alignment %d is not a positive power of two" % alignment)
        info.alignment = alignment
        info.block_count = block_count
        info.recurrent_layers = recurrent

        if n_tensors > (1 << 24):
            raise GGUFError("implausible tensor count %d" % n_tensors)
        tensors = []
        seen = set()
        for _ in range(n_tensors):
            name = read_string(f).decode("utf-8")
            if not name or "\x00" in name:
                raise GGUFError("bad tensor name %r" % name)
            if name in seen:
                raise GGUFError("duplicate tensor name %s" % name)
            seen.add(name)
            ndims = read_u32(f)
            if ndims < 1 or ndims > 8:
                raise GGUFError("tensor %s: bad n_dims %d" % (name, ndims))
            dims = [read_u64(f) for _ in range(ndims)]
            dtype = read_u32(f)
            offset = read_u64(f)
            tensors.append(TensorInfo(name, dims, dtype, offset))
        tensor_info_end = f.tell()
    info.data_start = align_up(tensor_info_end, alignment)

    acc = 0
    for t in tensors:
        if t.dtype not in QUANT_SIZES:
            raise GGUFError("tensor %s: unsupported ggml type %d" % (t.name, t.dtype))
        if any(d <= 0 for d in t.dims):
            raise GGUFError("tensor %s: non-positive dims %r" % (t.name, list(t.dims)))
        ne = 1
        for d in t.dims:
            ne *= d
        bs, ts = QUANT_SIZES[t.dtype]
        if ne % bs != 0:
            raise GGUFError("tensor %s: %d elements not divisible by block size %d of %s"
                            % (t.name, ne, bs, TYPE_NAMES.get(t.dtype, t.dtype)))
        t.nbytes = ne // bs * ts
        if t.offset != acc:
            raise GGUFError("tensor %s: stored offset %d != expected contiguous offset %d "
                            "(loader requires padded contiguous offsets)" % (t.name, t.offset, acc))
        t.abs_offset = info.data_start + t.offset
        if t.abs_offset + t.nbytes > file_size:
            raise GGUFError("tensor %s: data [%d, %d) exceeds file size %d"
                            % (t.name, t.abs_offset, t.abs_offset + t.nbytes, file_size))
        acc += t.nbytes + pad_len(t.nbytes, alignment)
    if info.data_start + acc > file_size:
        raise GGUFError("data section end %d exceeds file size %d"
                        % (info.data_start + acc, file_size))
    info.tensors = tensors
    return info


def plan_fusion(info):
    """Check preconditions and return (pairs, errors)."""
    errors = []
    layer_hits = {}  # suffix -> {layer: TensorInfo}
    for suffix in LAYER_RE:
        layer_hits[suffix] = {}
    for t in info.tensors:
        for suffix, rx in LAYER_RE.items():
            m = rx.match(t.name)
            if m:
                layer = int(m.group(1))
                if layer in layer_hits[suffix]:
                    errors.append("duplicate layer %d for %s" % (layer, suffix))
                layer_hits[suffix][layer] = t

    pairs = []
    for fused_suf, a_suf, b_suf in PAIR_KINDS:
        a_layers = layer_hits[a_suf]
        b_layers = layer_hits[b_suf]
        f_layers = layer_hits[fused_suf]
        for layer in sorted(f_layers):
            errors.append("layer %d: fused tensor %s already exists in input"
                          % (layer, f_layers[layer].name))
        a_only = sorted(set(a_layers) - set(b_layers))
        b_only = sorted(set(b_layers) - set(a_layers))
        for layer in a_only:
            errors.append("layer %d: incomplete pair, has %s but no blk.%d.%s.weight"
                          % (layer, a_layers[layer].name, layer, b_suf))
        for layer in b_only:
            errors.append("layer %d: incomplete pair, has %s but no blk.%d.%s.weight"
                          % (layer, b_layers[layer].name, layer, a_suf))
        for layer in sorted(set(a_layers) & set(b_layers)):
            ta, tb = a_layers[layer], b_layers[layer]
            fused_name = "blk.%d.%s.weight" % (layer, fused_suf)
            ok = True
            for role, t in (("a", ta), ("b", tb)):
                if t.dtype != BF16:
                    errors.append("layer %d: %s half %s has dtype %s, expected BF16"
                                  % (layer, role, t.name,
                                     TYPE_NAMES.get(t.dtype, str(t.dtype))))
                    ok = False
                if len(t.dims) < 2 or any(d != 1 for d in t.dims[2:]):
                    errors.append("layer %d: %s half %s is not 2-D: dims=%r"
                                  % (layer, role, t.name, list(t.dims)))
                    ok = False
            if len(ta.dims) >= 1 and len(tb.dims) >= 1 and ta.dims[0] != tb.dims[0]:
                errors.append("layer %d: ne0 mismatch %s ne0=%d vs %s ne0=%d"
                              % (layer, ta.name, ta.dims[0], tb.name, tb.dims[0]))
                ok = False
            if not ok:
                continue
            expect_a = ta.dims[0] * ta.dims[1] * 2
            expect_b = tb.dims[0] * tb.dims[1] * 2
            if ta.nbytes != expect_a or tb.nbytes != expect_b:
                errors.append("layer %d: BF16 byte size mismatch for %s/%s"
                              % (layer, ta.name, tb.name))
                continue
            pairs.append(FusionPair(fused_name, ta, tb))

    # cross-pair layout consistency
    qkv_layers = set(layer_hits["attn_qkv"]) | set(layer_hits["attn_gate"]) | set(layer_hits["attn_qkv_gate"])
    beta_layers = set(layer_hits["ssm_beta"]) | set(layer_hits["ssm_alpha"]) | set(layer_hits["ssm_beta_alpha"])
    if qkv_layers != beta_layers:
        errors.append("qkv/gate layers %s disagree with beta/alpha layers %s"
                      % (sorted(qkv_layers), sorted(beta_layers)))
    hc_attn_layers = (set(layer_hits["hc_attn_down"]) | set(layer_hits["hc_attn_inject"])
                      | set(layer_hits["hc_attn_down_inject"]))
    hc_ffn_layers = (set(layer_hits["hc_ffn_down"]) | set(layer_hits["hc_ffn_inject"])
                     | set(layer_hits["hc_ffn_down_inject"]))
    if hc_attn_layers != hc_ffn_layers:
        errors.append("hc_attn pair layers %s disagree with hc_ffn pair layers %s"
                      % (sorted(hc_attn_layers), sorted(hc_ffn_layers)))
    all_hc_layers = hc_attn_layers | hc_ffn_layers

    if info.block_count is not None:
        bc = info.block_count
        expect_hc = set(range(bc))
        if all_hc_layers != expect_hc:
            errors.append("HC pair layers %s != all blocks 0..%d from block_count=%d "
                          "(missing %s, extra %s)"
                          % (sorted(all_hc_layers), bc - 1, bc,
                             sorted(expect_hc - all_hc_layers),
                             sorted(all_hc_layers - expect_hc)))
        if info.recurrent_layers is not None:
            rec = info.recurrent_layers
            if len(rec) != bc:
                errors.append("recurrent_layers length %d != block_count %d" % (len(rec), bc))
            else:
                expect_delta = {i for i, v in enumerate(rec) if bool(v)}
                if qkv_layers != expect_delta:
                    errors.append("qkv/gate and beta/alpha pair layers %s != recurrent_layers %s"
                                  % (sorted(qkv_layers), sorted(expect_delta)))
    else:
        if info.recurrent_layers is not None:
            expect_delta = {i for i, v in enumerate(info.recurrent_layers) if bool(v)}
            if qkv_layers != expect_delta:
                errors.append("qkv/gate and beta/alpha pair layers %s != recurrent_layers %s"
                              % (sorted(qkv_layers), sorted(expect_delta)))

    if info.block_count is not None and info.recurrent_layers is not None:
        bc = info.block_count
        n_rec = sum(1 for v in info.recurrent_layers if bool(v))
        expect_pairs = 2 * bc + 2 * n_rec
        if len(pairs) != expect_pairs:
            errors.append("pair count %d != expected 2*block_count + 2*recurrent_layers = "
                          "2*%d + 2*%d = %d" % (len(pairs), bc, n_rec, expect_pairs))

    if not pairs and not errors:
        errors.append("no split pairs found: input has no split tensors to fuse")
    return pairs, errors


def build_output_specs(info, pairs):
    """Output tensor order: fused tensor replaces half a at a's slot; b dropped."""
    fusion_at = {p.a.name: p for p in pairs}
    dropped = set()
    for p in pairs:
        dropped.add(p.a.name)
        dropped.add(p.b.name)
    specs = []  # dicts: name, dims, dtype, nbytes, kind, src/pair
    ops = []
    for t in info.tensors:
        if t.name in fusion_at:
            p = fusion_at[t.name]
            nb = p.a.nbytes + p.b.nbytes
            specs.append({"name": p.fused, "dims": p.dims, "dtype": BF16,
                          "nbytes": nb, "kind": "fused", "pair": p})
            ops.append("FUSE   %s + %s -> %s dims=%s type=BF16 bytes=%d+%d=%d"
                       % (p.a.name, p.b.name, p.fused, "x".join(str(d) for d in p.dims),
                          p.a.nbytes, p.b.nbytes, nb))
        elif t.name in dropped:
            ops.append("DROP   %s (%s dims=%s bytes=%d)"
                       % (t.name, TYPE_NAMES.get(t.dtype, t.dtype), list(t.dims), t.nbytes))
        else:
            specs.append({"name": t.name, "dims": t.dims, "dtype": t.dtype,
                          "nbytes": t.nbytes, "kind": "copy", "src": t})
            ops.append("COPY   %s (%s dims=%s bytes=%d)"
                       % (t.name, TYPE_NAMES.get(t.dtype, t.dtype), list(t.dims), t.nbytes))
    names = [s["name"] for s in specs]
    if len(names) != len(set(names)):
        raise GGUFError("internal error: duplicate output tensor name")
    return specs, ops


def tensor_info_size(name, dims):
    return 8 + len(name.encode("utf-8")) + 4 + 8 * len(dims) + 4 + 8


def encode_tensor_info(name, dims, dtype, offset):
    b = name.encode("utf-8")
    out = bytearray()
    out += struct.pack("<Q", len(b)) + b
    out += struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", int(d))
    out += struct.pack("<I", int(dtype))
    out += struct.pack("<Q", int(offset))
    return bytes(out)


def stream_copy(src_f, out_f, offset, nbytes, *hashers):
    src_f.seek(offset)
    remaining = nbytes
    while remaining > 0:
        chunk = read_exact(src_f, min(remaining, COPY_CHUNK))
        out_f.write(chunk)
        for h in hashers:
            h.update(chunk)
        remaining -= len(chunk)


def main():
    ap = argparse.ArgumentParser(description="Align a split-layout Qwen4 fixture to fused tensors.")
    ap.add_argument("--input", required=True, help="input split-layout GGUF")
    ap.add_argument("--output", required=True, help="output fused-layout GGUF")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate and list the planned operations; write nothing")
    args = ap.parse_args()

    input_path = os.path.abspath(args.input)
    output_path = os.path.abspath(args.output)
    if os.path.normcase(input_path) == os.path.normcase(output_path):
        print("ERROR: --input and --output are the same file: %s" % input_path, file=sys.stderr)
        return 2
    if os.path.exists(output_path):
        print("ERROR: refusing to overwrite existing output: %s" % output_path, file=sys.stderr)
        return 2

    try:
        info = parse_gguf(input_path)
        pairs, errors = plan_fusion(info)
        if errors:
            print("ERROR: input failed %d precondition(s); refusing to write:" % len(errors),
                  file=sys.stderr)
            for e in errors:
                print("  ERROR: %s" % e, file=sys.stderr)
            return 2
        specs, ops = build_output_specs(info, pairs)
    except GGUFError as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2

    align = info.alignment
    # offsets in the output, contiguous and padded to alignment
    off = 0
    for s in specs:
        s["offset"] = off
        off += s["nbytes"] + pad_len(s["nbytes"], align)
    data_size = off
    ti_end = info.kv_end + sum(tensor_info_size(s["name"], s["dims"]) for s in specs)
    new_data_start = align_up(ti_end, align)
    out_size = new_data_start + data_size

    in_count = len(info.tensors)
    out_count = len(specs)
    pair_count = len(pairs)
    per_kind = {}
    for p in pairs:
        for fused_suf, a_suf, _ in PAIR_KINDS:
            if p.fused.endswith("." + fused_suf + ".weight"):
                per_kind[a_suf] = per_kind.get(a_suf, 0) + 1
                break

    print("input  %s: %d tensors, %d KV pairs, version %d, alignment %d, data_start %d, size %d"
          % (input_path, in_count, info.nkv, info.version, align, info.data_start, info.file_size))
    print("layout: found %d split pairs (%s)"
          % (pair_count, ", ".join("%s=%d" % (a, per_kind.get(a, 0)) for _, a, _ in PAIR_KINDS)))
    print("count: tensors in %d - pairs fused %d (each 2 -> 1) = %d expected, %d planned"
          % (in_count, pair_count, in_count - pair_count, out_count))
    if info.block_count is not None:
        n_rec = (sum(1 for v in info.recurrent_layers if v)
                 if info.recurrent_layers is not None else per_kind.get("attn_qkv", 0))
        print("block_count %d, recurrent layers %s; layout arithmetic: HC pairs 2*%d = %d, "
              "qkv/beta pairs 2*%d = %d, total %d pairs"
              % (info.block_count,
                 "known" if info.recurrent_layers is not None else "absent",
                 info.block_count, 2 * info.block_count,
                 n_rec, 2 * n_rec, 2 * info.block_count + 2 * n_rec))

    if args.dry_run:
        for op in ops:
            print(op)
        n_copy = sum(1 for op in ops if op.startswith("COPY "))
        n_drop = sum(1 for op in ops if op.startswith("DROP "))
        print("dry-run: %d operations (COPY %d, FUSE %d, DROP %d); output would be %d bytes "
              "(data %d, metadata %d), %d tensors"
              % (len(ops), n_copy, pair_count, n_drop, out_size, data_size, new_data_start, out_count))
        return 0

    out_dir = os.path.dirname(output_path) or "."
    try:
        free = shutil.disk_usage(out_dir).free
    except OSError as e:
        print("ERROR: cannot stat output directory %s: %s" % (out_dir, e), file=sys.stderr)
        return 2
    margin = 1 << 30
    if free < out_size + margin:
        print("ERROR: insufficient free disk space in %s: need %d bytes (%d output + %d margin), "
              "have %d" % (out_dir, out_size + margin, out_size, margin, free), file=sys.stderr)
        return 2

    hashes = {}  # fused name -> [sha256_a, sha256_b, sha256_fused]
    for p in pairs:
        hashes[p.fused] = [hashlib.sha256(), hashlib.sha256(), hashlib.sha256()]

    try:
        with open(input_path, "rb") as src_f, open(output_path, "xb") as out_f:
            # header with new tensor count, same version / KV count
            out_f.write(struct.pack("<IIQQ", GGUF_MAGIC, info.version, out_count, info.nkv))
            # KV section verbatim
            src_f.seek(24)
            remaining = info.kv_end - 24
            while remaining > 0:
                chunk = read_exact(src_f, min(remaining, COPY_CHUNK))
                out_f.write(chunk)
                remaining -= len(chunk)
            # tensor infos
            for s in specs:
                out_f.write(encode_tensor_info(s["name"], s["dims"], s["dtype"], s["offset"]))
            if out_f.tell() != ti_end:
                raise GGUFError("internal error: tensor info length %d != planned %d"
                                % (out_f.tell(), ti_end))
            pad = new_data_start - out_f.tell()
            if pad:
                out_f.write(b"\0" * pad)
            if out_f.tell() != new_data_start:
                raise GGUFError("internal error: data start mismatch")
            # tensor data
            for s in specs:
                if s["kind"] == "fused":
                    p = s["pair"]
                    ha, hb, hf = hashes[p.fused]
                    stream_copy(src_f, out_f, p.a.abs_offset, p.a.nbytes, ha, hf)
                    stream_copy(src_f, out_f, p.b.abs_offset, p.b.nbytes, hb, hf)
                else:
                    t = s["src"]
                    stream_copy(src_f, out_f, t.abs_offset, t.nbytes)
                pad = pad_len(s["nbytes"], align)
                if pad:
                    out_f.write(b"\0" * pad)
            out_f.flush()
            written = out_f.tell()
    except Exception:
        try:
            os.unlink(output_path)
        except OSError:
            pass
        raise
    if written != out_size:
        print("ERROR: wrote %d bytes, expected %d" % (written, out_size), file=sys.stderr)
        return 3

    print("wrote %s: %d bytes (%d data, %d metadata+padding), %d tensors, alignment %d, data_start %d"
          % (output_path, written, data_size, new_data_start, out_count, align, new_data_start))
    print("summary: tensors in %d -> out %d; pairs fused %d (%s); bytes written %d"
          % (in_count, out_count, pair_count,
             ", ".join("%s=%d" % (a, per_kind.get(a, 0)) for _, a, _ in PAIR_KINDS), written))
    for p in pairs:
        ha, hb, hf = hashes[p.fused]
        print("PAIR %s a=%s b=%s dims=%s bytes=%d+%d=%d sha256_a=%s sha256_b=%s sha256_fused=%s"
              % (p.fused, p.a.name, p.b.name, "x".join(str(d) for d in p.dims),
                 p.a.nbytes, p.b.nbytes,
                 p.a.nbytes + p.b.nbytes, ha.hexdigest(), hb.hexdigest(), hf.hexdigest()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
