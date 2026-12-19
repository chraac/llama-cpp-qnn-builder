#!/usr/bin/env python3
"""h1408: synthesize a tiny qwen3moe MoE GGUF (CPU oracle + card fixture).

Variants:
  q4_0  - Q4_0 attention/expert/embedding weights, F32 norms + router gate_inp
  f8    - F8_E4M3 expert weights with per-expert ``*.scale`` [n_expert]; the
          dense weights stay F32 so the fixture isolates the F8 MoE path
  f8in  - f8 plus per-expert ``*.input_scale`` [n_expert] (Gaudi activation
          quant scale; the CPU reference ignores src[4] per the ggml contract)

The tokenizer is a minimal byte-level GPT-2 BPE vocab (256 byte tokens + two
control tokens, no merges) so llama-perplexity / llama-bench tokenize any
text.  Weights are deterministic pseudo-random small values.

Run with ``python -I``; writes only under --outdir.
"""
import argparse
import os
import sys

import numpy as np

# gguf-py lives beside the dev llama.cpp checkout
HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA_CPP = os.path.normpath(os.path.join(HERE, "..", "..", "llama.cpp"))
sys.path.insert(0, os.path.join(LLAMA_CPP, "gguf-py"))
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as QT  # noqa: E402

N_LAYER = 2
N_EMBD = 512
N_FF = 512
N_EXP = 8
N_USED = 2
N_HEAD = 4
N_HEAD_KV = 2
HEAD_DIM = N_EMBD // N_HEAD  # 128
N_CTX = 2048
VOCAB = 258  # 256 byte tokens + 2 control tokens


def gpt2_byte_encoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\u00a1"), ord("\u00ac") + 1)) + \
         list(range(ord("\u00ae"), ord("\u00ff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def make_vocab():
    enc = gpt2_byte_encoder()
    tokens = [enc[b] for b in range(256)] + ["<|im_start|>", "<|im_end|>"]
    return tokens, [1] * 256 + [3, 3]  # NORMAL, CONTROL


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
    # subnormals (and zero): a < 2^-6
    sub = a < np.float32(2.0 ** -6)
    q = np.rint(a[sub] * 512.0).astype(np.int32)
    q = np.minimum(q, 8)
    # q == 8 rounds up to the smallest normal (e=1, m=0 => 0x08)
    out[sub] = q.astype(np.uint8)
    # normals
    nrm = ~sub
    e = exp_u[nrm] + 7
    m = np.rint(mant[nrm] / float(1 << 20)).astype(np.int32)
    carry = m == 8
    e = np.where(carry, e + 1, e)
    m = np.where(carry, 0, m)
    # saturation: e > 15 or (e == 15 and m > 6) -> 448 = 0x7E
    sat = (e > 15) | ((e == 15) & (m > 6))
    code = ((e << 3) | m).astype(np.int32)
    code = np.where(sat, 0x7E, code)
    out[nrm] = code.astype(np.uint8)
    return (out | sign).astype(np.uint8)


def quantize_q4_0(arr):
    a = np.ascontiguousarray(arr.astype(np.float32))
    return gguf.quants.quantize(a, QT.Q4_0)


def add_weight(writer, name, arr, qtype):
    if qtype == "q4_0":
        q = quantize_q4_0(arr)
        writer.add_tensor(name, q, raw_dtype=QT.Q4_0)
    elif qtype == "f32":
        writer.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32)))
    else:
        raise ValueError(qtype)


def add_expert_f8(writer, name, arr, seed, with_input_scale):
    """arr: numpy (n_expert, N, K). Per-expert scalar scale = amax/448 (and optional input scale)."""
    w = arr.astype(np.float32)
    n_exp = w.shape[0]
    scales = np.zeros(n_exp, dtype=np.float32)
    codes = np.zeros(w.shape, dtype=np.uint8)
    for e in range(n_exp):
        amax = float(np.max(np.abs(w[e])))
        s = amax / 448.0 if amax > 0 else 1.0
        scales[e] = s
        codes[e] = encode_ocp_e4m3(w[e] / s)
    writer.add_tensor(name + ".weight", codes, raw_dtype=QT.F8_E4M3)
    writer.add_tensor(name + ".scale", scales)
    if with_input_scale:
        # static Gaudi activation quant scale; CPU ignores src[4].  The residual
        # stream into the MoE GEMM is RMS-normalized (O(1)), so 0.02 covers
        # +-4.8 with ~0.02 resolution.
        writer.add_tensor(name + ".input_scale", np.full((n_exp,), 0.02, dtype=np.float32))


def build(kind, outpath, seed):
    rng = np.random.default_rng(seed)
    with_input_scale = kind == "f8in"
    w_dense = "q4_0" if kind == "q4_0" else "f32"

    tokens, token_types = make_vocab()
    writer = gguf.GGUFWriter(outpath, "qwen3moe")
    writer.add_name("h1408 tiny synthetic qwen3moe (%s)" % kind)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_0 if kind == "q4_0" else gguf.LlamaFileType.ALL_F32)
    writer.add_quantization_version(2)
    writer.add_context_length(N_CTX)
    writer.add_embedding_length(N_EMBD)
    writer.add_block_count(N_LAYER)
    writer.add_feed_forward_length(N_FF)
    writer.add_expert_feed_forward_length(N_FF)
    writer.add_expert_count(N_EXP)
    writer.add_expert_used_count(N_USED)
    writer.add_expert_weights_scale(1.0)
    writer.add_expert_weights_norm(True)
    writer.add_head_count(N_HEAD)
    writer.add_head_count_kv(N_HEAD_KV)
    writer.add_key_length(HEAD_DIM)
    writer.add_value_length(HEAD_DIM)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_rope_dimension_count(HEAD_DIM)
    writer.add_rope_freq_base(1000000.0)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("default")
    writer.add_token_list(tokens)
    # an empty merges array is still required by the gpt2 BPE loader; the
    # writer's add_array drops empty lists, so pass the sub-type explicitly
    writer.add_key_value("tokenizer.ggml.merges", [], gguf.GGUFValueType.ARRAY,
                         sub_type=gguf.GGUFValueType.STRING)
    writer.add_token_types(token_types)
    writer.add_bos_token_id(256)
    writer.add_eos_token_id(257)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    def norm(n, scale=1.0):
        return (scale * (1.0 + 0.05 * rng.standard_normal(n))).astype(np.float32)

    def dense(n_rows, n_cols, std=0.05):
        return (std * rng.standard_normal((n_rows, n_cols))).astype(np.float32)

    # token_embd / output: numpy (vocab, n_embd)
    tok = dense(VOCAB, N_EMBD, 0.05)
    add_weight(writer, "token_embd.weight", tok, w_dense)
    writer.add_tensor("output_norm.weight", norm(N_EMBD))
    out_w = dense(VOCAB, N_EMBD, 0.05)
    add_weight(writer, "output.weight", out_w, w_dense)

    for il in range(N_LAYER):
        p = "blk.%d." % il
        writer.add_tensor(p + "attn_norm.weight", norm(N_EMBD))
        add_weight(writer, p + "attn_q.weight", dense(N_HEAD * HEAD_DIM, N_EMBD), w_dense)
        add_weight(writer, p + "attn_k.weight", dense(N_HEAD_KV * HEAD_DIM, N_EMBD), w_dense)
        add_weight(writer, p + "attn_v.weight", dense(N_HEAD_KV * HEAD_DIM, N_EMBD), w_dense)
        add_weight(writer, p + "attn_output.weight", dense(N_EMBD, N_HEAD * HEAD_DIM), w_dense)
        writer.add_tensor(p + "attn_q_norm.weight", norm(HEAD_DIM))
        writer.add_tensor(p + "attn_k_norm.weight", norm(HEAD_DIM))
        writer.add_tensor(p + "ffn_norm.weight", norm(N_EMBD))
        # router: F32 (vocab-free; exercises the dense F32 MUL_MAT)
        writer.add_tensor(p + "ffn_gate_inp.weight", dense(N_EXP, N_EMBD, 0.1))
        # experts: numpy (n_expert, N, K)
        for suffix, std in (("ffn_gate_exps", 0.05), ("ffn_up_exps", 0.05), ("ffn_down_exps", 0.05)):
            arr = dense(N_EXP * N_FF, N_EMBD, std).reshape(N_EXP, N_FF, N_EMBD)
            if kind == "q4_0":
                add_weight(writer, p + suffix + ".weight", arr, "q4_0")
            else:
                add_expert_f8(writer, p + suffix, arr, seed + il, with_input_scale)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print("wrote %s (%d bytes, kind=%s)" % (outpath, os.path.getsize(outpath), kind))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(HERE, "..", "fixtures_h1408"))
    ap.add_argument("--kind", choices=["q4_0", "f8", "f8in"], default="q4_0")
    ap.add_argument("--seed", type=int, default=1408)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    name = {"q4_0": "h1408_moe_tiny_q4.gguf", "f8": "h1408_moe_tiny_f8.gguf",
            "f8in": "h1408_moe_tiny_f8in.gguf"}[args.kind]
    build(args.kind, os.path.join(args.outdir, name), args.seed)


if __name__ == "__main__":
    main()
