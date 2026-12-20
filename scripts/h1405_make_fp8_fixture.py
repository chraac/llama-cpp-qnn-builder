#!/usr/bin/env python3
"""h1405: synthesize an F8_E4M3 GGUF fixture from a local quantized GGUF.

Streams the source tensor-by-tensor (never materializing the model): copied
tensors are raw-copied in chunks; converted tensors are dequantized row-block
by row-block (Q8_0 / Q4_0 -> f32), quantized to OCP E4M3 (round-to-nearest-
even, saturation at 448) with a per-output-channel scale amax/448, and written
as an F8_E4M3 tensor plus an F32 ``*.scale`` tensor in the loader-accepted
shapes:

  dense 2-D weight ne=[K, N]      -> scale ne=[N]          (per output channel)
  MoE 3-D weight ne=[K, N, n_as]  -> scale ne=[N, n_as]    (per channel x expert)
    (or --moe-scale per_expert: ne=[n_as], amax over the expert's whole slice)

The optional ``--input-scale`` writes ``*.input_scale`` (F32): scalar for a
dense weight, [n_as] for MoE (a fixed 0.02 activation scale, as in h1408).
The backend maps OCP -> Gaudi2 fp8_143 with rule A at set_tensor; no remap is
done here.

``--mode block`` converts a BLOCK-SCALED F8 source (e.g. the qwen4 fp8-lossless
GGUF: 120 expert tensors F8_E4M3 ne=[K,N,n_as] with a block scale
ne=[K/128, N/128, n_as]) into loader-accepted per-channel F8: each expert's
128x128 blocks are dequantized (f8 * block scale), then each output row gets
amax/448 and an OCP E4M3 requant, with ``*.scale`` ne=[N, n_as].  Layers in
``--layers`` become per-channel F8; every other block-scaled expert tensor is
requantized to Q8_0 (same name/shape, no scale tensor) because the loader
rejects block-scaled F8 matmul scales; the old block scale tensors are
dropped.  All other tensors (including PLE F8 + its scalar scale) are copied
verbatim.  If an MTP (nextn) block in the source omits its expert weights
(``blk.<N>.ffn_{gate,up,down}_exps.weight``, required by the model's tensor
check but skipped as unused), zero-filled F8_E4M3 placeholders with the
canonical shape are appended so the file loads.

The metadata/tokenizer KV section is copied verbatim from the source; tensor
order is preserved and each converted weight is followed by its scale tensor.
Run with ``python3 -I``; paths are arguments; writes only --dst (and an
optional --manifest).
"""
import argparse
import os
import re
import struct
import sys

import numpy as np

# gguf-py lives beside the dev llama.cpp checkout
HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA_CPP = os.path.normpath(os.path.join(HERE, "..", "..", "llama.cpp"))
sys.path.insert(0, os.path.join(LLAMA_CPP, "gguf-py"))
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as QT  # noqa: E402

F8_E4M3 = int(QT.F8_E4M3)
F32 = int(QT.F32)
DEQUANT_SRC = {QT.Q8_0, QT.Q4_0}
COPY_CHUNK = 64 << 20


def encode_ocp_e4m3(x):
    """Round-to-nearest-even OCP E4M3 (bias 7, e=15 finite to 448, 0x7F NaN), |x| <= 448."""
    x = np.asarray(x, dtype=np.float32)
    a = np.abs(x)
    sign = ((x < 0).astype(np.uint8) << 7)
    a = np.minimum(a, np.float32(448.0))
    bits = a.view(np.uint32)
    exp_u = ((bits >> 23) & 0xFF).astype(np.int32) - 127
    mant = (bits & 0x7FFFFF).astype(np.int32)
    out = np.zeros(a.shape, dtype=np.uint8)
    sub = a < np.float32(2.0 ** -6)
    q = np.rint(a[sub] * 512.0).astype(np.int32)
    q = np.minimum(q, 8)
    out[sub] = q.astype(np.uint8)
    nrm = ~sub
    e = exp_u[nrm] + 7
    m = np.rint(mant[nrm] / float(1 << 20)).astype(np.int32)
    carry = m == 8
    e = np.where(carry, e + 1, e)
    m = np.where(carry, 0, m)
    sat = (e > 15) | ((e == 15) & (m > 6))
    code = ((e << 3) | m).astype(np.int32)
    code = np.where(sat, 0x7E, code)
    out[nrm] = code.astype(np.uint8)
    return (out | sign).astype(np.uint8)


def pad_len(n, align):
    return (align - (n % align)) % align


def write_pad_n(f, nbytes, align):
    p = pad_len(nbytes, align)
    if p:
        f.write(b"\0" * p)


def read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise IOError("short read: wanted %d got %d" % (n, len(b)))
    return b


def kv_end_offset(reader):
    """Byte offset just past the last KV entry (KV starts at 24)."""
    end = 24
    for fld in reader.fields.values():
        if fld.offset < 24:
            continue  # GGUF.version / tensor_count / kv_count pseudo fields
        end = max(end, fld.offset + sum(int(p.nbytes) for p in fld.parts))
    return end


def dequant_rows(buf, qtype, rows, K):
    """(rows, row_bytes) raw quantized bytes -> (rows, K) f32 (Q8_0 / Q4_0)."""
    bs, ts = gguf.GGML_QUANT_SIZES[qtype]
    blocks = buf.reshape(rows * (K // bs), ts)
    d = np.ascontiguousarray(blocks[:, 0:2]).view("<f2").reshape(-1).astype(np.float32)
    if qtype == QT.Q8_0:
        q = np.ascontiguousarray(blocks[:, 2:]).view(np.int8).astype(np.float32)
        return (q * d[:, None]).reshape(rows, K)
    if qtype == QT.Q4_0:
        qb = blocks[:, 2:]
        lo = (qb & 0x0F).astype(np.float32) - 8.0
        hi = (qb >> 4).astype(np.float32) - 8.0
        vals = np.concatenate([lo, hi], axis=1)
        return (vals * d[:, None]).reshape(rows, K)
    raise ValueError("unsupported quant type %s" % qtype.name)


def ocp_decode_lut():
    """float32[256] OCP E4M3 decode table (0x7F/0xFF -> NaN)."""
    lut = np.zeros(256, dtype=np.float32)
    for c in range(256):
        sign = (c >> 7) & 1
        mag = c & 0x7F
        if mag == 0x7F:
            lut[c] = np.nan
            continue
        e = (mag >> 3) & 0xF
        m = mag & 0x7
        x = (m / 512.0) if e == 0 else (1.0 + m / 8.0) * float(2.0 ** (e - 7))
        lut[c] = -x if sign else x
    return lut


OCP_DECODE = ocp_decode_lut()


def parse_layers(s):
    out = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def block_rows_to_f32(raw, sc_blocks, block=128):
    """raw: (rows, K) uint8 OCP; sc_blocks: (rows//128, K//128) f32 -> (rows, K) f32."""
    w = OCP_DECODE[raw]
    if not np.isfinite(w).all():
        raise ValueError("non-finite OCP code in block-scaled source")
    return w * np.repeat(np.repeat(sc_blocks, block, axis=0), block, axis=1)


def convert_block_weight(src_f, w_t, s_t, out_f, kind, row_chunk, align):
    """Block-scaled F8 expert tensor -> per-channel F8 (+scale [N,E]) or Q8_0."""
    ne = [int(x) for x in w_t.shape]
    if len(ne) < 3 or any(x != 1 for x in ne[3:]):
        raise ValueError("block conversion needs a 3-D tensor: %s ne=%s" % (w_t.name, ne))
    K, N, E = ne[0], ne[1], ne[2]
    if K % 128 != 0 or N % 128 != 0:
        raise ValueError("block-scaled source needs K,N multiples of 128: %s ne=%s" % (w_t.name, ne))
    KB, NB = K // 128, N // 128
    sc = np.asarray(s_t.data, dtype=np.float32).reshape(E, NB, KB)
    step = max(128, (row_chunk // 128) * 128)
    if kind == "f8":
        scales = np.empty((E, N), dtype=np.float32)
        for e in range(E):
            for r0 in range(0, N, step):
                r1 = min(N, r0 + step)
                src_f.seek(w_t.data_offset + (e * N + r0) * K)
                raw = np.frombuffer(read_exact(src_f, (r1 - r0) * K), dtype=np.uint8).reshape(r1 - r0, K)
                w = block_rows_to_f32(raw, sc[e, r0 // 128: (r1 + 127) // 128, :])
                amax = np.max(np.abs(w), axis=1)
                s = np.where(amax > 0, amax / np.float32(448.0), np.float32(1.0)).astype(np.float32)
                scales[e, r0:r1] = s
                out_f.write(encode_ocp_e4m3(w / s[:, None]).tobytes())
        write_pad_n(out_f, E * N * K, align)
        sb = scales.astype("<f4").tobytes()  # (E,N) row-major == ggml ne=[N,E]
        out_f.write(sb)
        write_pad_n(out_f, len(sb), align)
    elif kind == "q8_0":
        bs, ts = gguf.GGML_QUANT_SIZES[QT.Q8_0]
        row_bytes = K // bs * ts
        for e in range(E):
            for r0 in range(0, N, step):
                r1 = min(N, r0 + step)
                src_f.seek(w_t.data_offset + (e * N + r0) * K)
                raw = np.frombuffer(read_exact(src_f, (r1 - r0) * K), dtype=np.uint8).reshape(r1 - r0, K)
                w = block_rows_to_f32(raw, sc[e, r0 // 128: (r1 + 127) // 128, :])
                q = gguf.quants.quantize(np.ascontiguousarray(w, dtype=np.float32), QT.Q8_0)
                out_f.write(q.tobytes())
        write_pad_n(out_f, E * N * row_bytes, align)
    else:
        raise ValueError(kind)


def convert_weight(src_f, t, out_f, mode, scale_mode, row_chunk, with_input_scale, align):
    """Stream one converted tensor: F8 weight bytes then scale (+ input_scale)."""
    ne = [int(x) for x in t.shape]
    if mode == "dense":
        if len(ne) < 2 or ne[0] <= 0 or ne[1] <= 0 or any(x != 1 for x in ne[2:]):
            raise ValueError("dense conversion needs a 2-D tensor: %s ne=%s" % (t.name, ne))
        K, N, E = ne[0], ne[1], 1
    else:
        if len(ne) < 3 or ne[0] <= 0 or ne[1] <= 0 or ne[2] <= 0 or any(x != 1 for x in ne[3:]):
            raise ValueError("moe conversion needs a 3-D tensor: %s ne=%s" % (t.name, ne))
        K, N, E = ne[0], ne[1], ne[2]
    if t.tensor_type not in DEQUANT_SRC:
        raise ValueError("unsupported source type %s for %s" % (t.tensor_type.name, t.name))
    bs, ts = gguf.GGML_QUANT_SIZES[t.tensor_type]
    if K % bs != 0:
        raise ValueError("row %d not a multiple of %s block size %d" % (K, t.tensor_type.name, bs))
    row_bytes = K // bs * ts
    rows = N * E
    if int(t.n_bytes) != rows * row_bytes:
        raise ValueError("unexpected source size %d != %d" % (int(t.n_bytes), rows * row_bytes))

    codes_total = 0
    if scale_mode == "per_expert" and mode == "moe":
        # one scale per expert: whole expert slice (N x K) per scale
        scales = np.empty((E,), dtype=np.float32)
        for e in range(E):
            src_f.seek(t.data_offset + e * N * row_bytes)
            buf = np.frombuffer(read_exact(src_f, N * row_bytes), dtype=np.uint8).reshape(N, row_bytes)
            w = dequant_rows(buf, t.tensor_type, N, K)
            amax = float(np.max(np.abs(w)))
            s = np.float32(amax / 448.0) if amax > 0 else np.float32(1.0)
            scales[e] = s
            out_f.write(encode_ocp_e4m3(w / s).tobytes())
            codes_total += N * K
        assert codes_total == rows * K
        write_pad_n(out_f, rows * K, align)
        sc_bytes = scales.astype("<f4").tobytes()
        out_f.write(sc_bytes)
        write_pad_n(out_f, len(sc_bytes), align)
        if with_input_scale:
            ib = np.full((E,), 0.02, dtype="<f4").tobytes()
            out_f.write(ib)
            write_pad_n(out_f, len(ib), align)
        return

    scales = np.empty((rows,), dtype=np.float32)
    pos = 0
    while pos < rows:
        r0 = pos
        r1 = min(rows, pos + row_chunk)
        src_f.seek(t.data_offset + r0 * row_bytes)
        buf = np.frombuffer(read_exact(src_f, (r1 - r0) * row_bytes), dtype=np.uint8).reshape(r1 - r0, row_bytes)
        w = dequant_rows(buf, t.tensor_type, r1 - r0, K)
        amax = np.max(np.abs(w), axis=1)
        sc = np.where(amax > 0, amax / np.float32(448.0), np.float32(1.0)).astype(np.float32)
        scales[r0:r1] = sc
        out_f.write(encode_ocp_e4m3(w / sc[:, None]).tobytes())
        codes_total += (r1 - r0) * K
        pos = r1
    assert codes_total == rows * K
    write_pad_n(out_f, rows * K, align)

    if mode == "dense":
        sc_bytes = scales.astype("<f4").tobytes()
    else:
        # ggml ne=[N, E] is row-major with ne0=N fastest: scales_all[e*N + n]
        sc_bytes = scales.astype("<f4").tobytes()
    out_f.write(sc_bytes)
    write_pad_n(out_f, len(sc_bytes), align)
    if with_input_scale:
        if mode == "dense":
            ib = np.array([0.02], dtype="<f4").tobytes()
        else:
            ib = np.full((E,), 0.02, dtype="<f4").tobytes()
        out_f.write(ib)
        write_pad_n(out_f, len(ib), align)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--mode", choices=["dense", "moe", "block"], required=True)
    ap.add_argument("--layers", default="",
                    help="moe/block: blk indices (comma list / ranges); moe: to convert, block: to F8")
    ap.add_argument("--moe-scale", choices=["per_channel_expert", "per_expert"], default="per_channel_expert")
    ap.add_argument("--keep", default=r"token_embd|per_layer_token_embd",
                    help="regex of dense tensor names to keep unconverted (embeddings / GET_ROWS)")
    ap.add_argument("--tensor-chunk-rows", type=int, default=256)
    ap.add_argument("--input-scale", action="store_true")
    ap.add_argument("--manifest", default="")
    args = ap.parse_args()

    if args.mode == "dense":
        keep_re = re.compile(args.keep)
    else:
        layers = parse_layers(args.layers)
        if not layers:
            sys.exit("--layers is required in moe/block mode")
        moe_re = re.compile(r"^blk\.(\d+)\.(ffn_gate_exps|ffn_up_exps|ffn_down_exps)\.weight$")

    def is_converted(t):
        if args.mode == "dense":
            if not t.name.endswith(".weight") or t.tensor_type not in DEQUANT_SRC:
                return False
            if keep_re.search(t.name):
                return False
            ne = [int(x) for x in t.shape]
            return len(ne) >= 2 and ne[0] > 0 and ne[1] > 0 and all(x == 1 for x in ne[2:])
        m = moe_re.match(t.name)
        return bool(m) and int(m.group(1)) in layers and t.tensor_type in DEQUANT_SRC

    reader = gguf.GGUFReader(args.src)
    align = int(reader.alignment)
    kv_end = kv_end_offset(reader)

    block_plan = {}   # weight name -> (kind "f8"|"q8_0", scale tensor)
    skip_names = set()
    synth_specs = []  # (name, ggml dims) zero-filled MTP placeholder weights
    if args.mode == "block":
        by_name = {t.name: t for t in reader.tensors}
        for t in reader.tensors:
            m = moe_re.match(t.name)
            if not m or t.tensor_type != QT.F8_E4M3:
                continue
            base = t.name[:-len(".weight")]
            st = by_name.get(base + ".scale")
            ne = [int(x) for x in t.shape]
            if len(ne) < 3 or any(x != 1 for x in ne[3:]):
                sys.exit("block %s: expected 3-D expert weight, ne=%s" % (t.name, ne))
            K, N, E = ne[0], ne[1], ne[2]
            if K % 128 or N % 128:
                sys.exit("block %s: K,N must be multiples of 128" % t.name)
            if st is None or st.tensor_type != QT.F32 or int(st.n_elements) != (K // 128) * (N // 128) * E:
                sys.exit("block %s: missing/mismatched block scale '*.scale'" % t.name)
            kind = "f8" if int(m.group(1)) in layers else "q8_0"
            block_plan[t.name] = (kind, st)
            skip_names.add(base + ".scale")

        # The architecture creates the MTP (nextn) block's expert tensors with
        # TENSOR_SKIP; their metadata must still exist in the file (dims check)
        # even though the blocks are never loaded. Some sources omit them.
        block_count = 0
        nextn_layers = 0
        for k, fld in reader.fields.items():
            if k.endswith(".block_count"):
                v = fld.contents()
                block_count = int(v[0] if isinstance(v, (list, tuple, np.ndarray)) else v)
            elif k.endswith(".nextn_predict_layers"):
                v = fld.contents()
                nextn_layers = int(v[0] if isinstance(v, (list, tuple, np.ndarray)) else v)
        if block_count > 0 and nextn_layers > 0:
            model_blocks = {int(t.name.split(".")[1]) for t in reader.tensors
                            if t.name.startswith("blk.") and t.name.split(".")[1].isdigit()}
            for suffix in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                ref_shape = None
                for t in reader.tensors:
                    if t.name.endswith("." + suffix + ".weight"):
                        ref_shape = tuple(int(x) for x in t.shape)
                        break
                if ref_shape is None:
                    continue
                for b in range(max(0, block_count - nextn_layers), block_count):
                    tname = "blk.%d.%s.weight" % (b, suffix)
                    if tname not in by_name and b in model_blocks:
                        synth_specs.append((tname, ref_shape))

    # ---- pass 1: output tensor list + offsets (no tensor data touched) -----
    out_specs = []  # (name, ggml dims tuple, dtype int, nbytes)
    convert_names = set()
    for t in reader.tensors:
        if args.mode == "block":
            if t.name in skip_names:
                continue
            if t.name in block_plan:
                kind, _ = block_plan[t.name]
                ne = tuple(int(x) for x in t.shape)
                K, N, E = ne[0], ne[1], ne[2]
                base = t.name[:-len(".weight")]
                if kind == "f8":
                    convert_names.add(t.name)
                    out_specs.append((t.name, ne, F8_E4M3, K * N * E))
                    out_specs.append((base + ".scale", (N, E), F32, N * E * 4))
                else:
                    bs, ts = gguf.GGML_QUANT_SIZES[QT.Q8_0]
                    out_specs.append((t.name, ne, int(QT.Q8_0), E * N * (K // bs * ts)))
                continue
        if is_converted(t):
            convert_names.add(t.name)
            base = t.name[:-len(".weight")]
            out_specs.append((t.name, tuple(int(x) for x in t.shape), F8_E4M3, int(t.n_elements)))
            if args.mode == "dense":
                N = int(t.shape[1])
                out_specs.append((base + ".scale", (N,), F32, N * 4))
                if args.input_scale:
                    out_specs.append((base + ".input_scale", (1,), F32, 4))
            else:
                N, E = int(t.shape[1]), int(t.shape[2])
                if args.moe_scale == "per_expert":
                    out_specs.append((base + ".scale", (E,), F32, E * 4))
                else:
                    out_specs.append((base + ".scale", (N, E), F32, N * E * 4))
                if args.input_scale:
                    out_specs.append((base + ".input_scale", (E,), F32, E * 4))
        else:
            out_specs.append((t.name, tuple(int(x) for x in t.shape), int(t.tensor_type), int(t.n_bytes)))
    for sname, sdims in synth_specs:
        nbytes = 1
        for d in sdims:
            nbytes *= int(d)
        out_specs.append((sname, tuple(sdims), F8_E4M3, nbytes))

    names = [s[0] for s in out_specs]
    if len(names) != len(set(names)):
        sys.exit("duplicate output tensor name")
    offsets = []
    off = 0
    for _, _, _, nb in out_specs:
        offsets.append(off)
        off += nb + pad_len(nb, align)

    # ---- pass 2: stream header, KV, tensor infos, data ---------------------
    data_start = 0
    with open(args.src, "rb") as src_f, open(args.dst, "wb") as out_f:
        magic = struct.unpack("<I", read_exact(src_f, 4))[0]
        version = struct.unpack("<I", read_exact(src_f, 4))[0]
        old_nt, old_nkv = struct.unpack("<QQ", read_exact(src_f, 16))
        if magic != 0x46554747:
            sys.exit("bad GGUF magic")
        out_f.write(struct.pack("<IIQQ", magic, version, len(out_specs), old_nkv))
        src_f.seek(24)
        remaining = kv_end - 24
        while remaining > 0:
            chunk = read_exact(src_f, min(remaining, COPY_CHUNK))
            out_f.write(chunk)
            remaining -= len(chunk)
        for (name, dims, dtype, nb), o in zip(out_specs, offsets):
            b = name.encode("utf-8")
            ti = bytearray()
            ti += struct.pack("<Q", len(b)) + b
            ti += struct.pack("<I", len(dims))
            for d in dims:
                ti += struct.pack("<Q", int(d))
            ti += struct.pack("<I", dtype)
            ti += struct.pack("<Q", o)
            out_f.write(ti)
        write_pad_n(out_f, out_f.tell(), align)
        data_start = out_f.tell()

        for t in reader.tensors:
            if args.mode == "block":
                if t.name in skip_names:
                    continue
                if t.name in block_plan:
                    kind, st = block_plan[t.name]
                    convert_block_weight(src_f, t, st, out_f, kind, args.tensor_chunk_rows, align)
                    continue
            if t.name in convert_names:
                convert_weight(src_f, t, out_f, args.mode, args.moe_scale,
                               args.tensor_chunk_rows, args.input_scale, align)
            else:
                src_f.seek(t.data_offset)
                remaining = int(t.n_bytes)
                while remaining > 0:
                    chunk = read_exact(src_f, min(remaining, COPY_CHUNK))
                    out_f.write(chunk)
                    remaining -= len(chunk)
                write_pad_n(out_f, int(t.n_bytes), align)
        zeros = bytes(1 << 20)
        for sname, sdims in synth_specs:
            nbytes = 1
            for d in sdims:
                nbytes *= int(d)
            remaining = nbytes
            while remaining > 0:
                n = min(remaining, len(zeros))
                out_f.write(zeros[:n])
                remaining -= n
            write_pad_n(out_f, nbytes, align)
        out_f.flush()
        size = out_f.tell()

    if args.mode == "block":
        n_f8 = sum(1 for k, _ in block_plan.values() if k == "f8")
        n_q8 = sum(1 for k, _ in block_plan.values() if k == "q8_0")
        print("wrote %s (%d bytes), %d tensors (source %d), block: %d expert tensors -> F8_E4M3 "
              "per-channel-expert, %d -> Q8_0, %d block scales dropped, %d synthetic MTP placeholders"
              % (args.dst, size, len(out_specs), len(reader.tensors), n_f8, n_q8, len(skip_names), len(synth_specs)))
        for sname, sdims in synth_specs:
            print("  synthetic zero F8_E4M3 placeholder: %s %s" % (sname, list(sdims)))
    else:
        print("wrote %s (%d bytes), %d tensors (source %d), converted %d weights to F8_E4M3"
              % (args.dst, size, len(out_specs), len(reader.tensors), len(convert_names)))
    print("alignment %d, kv_end %d, data_start %d" % (align, kv_end, data_start))
    if args.manifest:
        with open(args.manifest, "w") as mf:
            mf.write("src %s\ndst %s\nmode %s layers %s scale %s input_scale %s\n"
                     % (args.src, args.dst, args.mode, args.layers, args.moe_scale, args.input_scale))
            if args.mode == "block":
                mf.write("converted_weights %d f8=%d q8_0=%d\n" % (n_f8 + n_q8, n_f8, n_q8))
            else:
                mf.write("converted_weights %d\n" % len(convert_names))
            for name, dims, dtype, nb in out_specs:
                tag = "F8_E4M3" if dtype == F8_E4M3 else ("F32" if dtype == F32 else QT(dtype).name)
                mf.write("%s\t%s\t%s\t%d\n" % (name, list(dims), tag, nb))
        print("manifest %s" % args.manifest)


if __name__ == "__main__":
    main()
