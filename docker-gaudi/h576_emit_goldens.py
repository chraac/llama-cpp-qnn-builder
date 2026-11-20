#!/usr/bin/env python3
# h576: turn the h556 golden text files into the embedded C++ table of
# tests/test-gaudi-mme-desc.cpp.  Run once; the generated file is the artifact.
#
#   python -I docker-gaudi/h576_emit_goldens.py
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "h556_mme_goldens" / "out"
TEST = Path("h:/code/cpp/ml/llama.cpp/ggml/src/ggml-gaudi/tests/test-gaudi-mme-desc.cpp")
MARKER = "// @@GOLDEN_DATA@@"

# (file, m, n, k, engine) — the regen_static.sh list, in file order.
CASES = [
    ("desc_27b_down_e0.txt", 512, 5120, 17408, 0),
    ("desc_27b_down_e1.txt", 512, 5120, 17408, 1),
    ("desc_27b_ffn_e0.txt", 512, 27648, 5120, 0),
    ("desc_27b_ffn_e1.txt", 512, 27648, 5120, 1),
    ("desc_27b_gate_e0.txt", 512, 13824, 5120, 0),
    ("desc_27b_gate_e1.txt", 512, 13824, 5120, 1),
    ("desc_27b_kv_e0.txt", 512, 6144, 5120, 0),
    ("desc_27b_kv_e1.txt", 512, 6144, 5120, 1),
    ("desc_27b_q_e0.txt", 512, 5120, 5120, 0),
    ("desc_27b_q_e1.txt", 512, 5120, 5120, 1),
    ("desc_27b_qkv_e0.txt", 512, 17408, 5120, 0),
    ("desc_27b_qkv_e1.txt", 512, 17408, 5120, 1),
    ("desc_m1024n1024k2048_e0.txt", 1024, 1024, 2048, 0),
    ("desc_m1024n1024k2048_e1.txt", 1024, 1024, 2048, 1),
    ("desc_m32n32k2048.txt", 32, 32, 2048, 0),
    ("desc_m32n32k64.txt", 32, 32, 64, 0),
    ("desc_m512n32k256_e0.txt", 512, 32, 256, 0),
    ("desc_m512n32k256_e1.txt", 512, 32, 256, 1),
    ("desc_m512n4096k4096_e0.txt", 512, 4096, 4096, 0),
    ("desc_m512n4096k4096_e1.txt", 512, 4096, 4096, 1),
    ("desc_m512n512k2048_e0.txt", 512, 512, 2048, 0),
    ("desc_m512n512k2048_e1.txt", 512, 512, 2048, 1),
    ("desc_m512n512k256_e0.txt", 512, 512, 256, 0),
    ("desc_m512n512k256_e1.txt", 512, 512, 256, 1),
]

DW = re.compile(r"^d(\d{3}) ([0-9a-fA-F]{8})$")


def read_words(path):
    words = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = DW.match(line.strip())
        if m:
            words[int(m.group(1))] = m.group(2).lower()
    if sorted(words) != list(range(182)):
        raise SystemExit(f"{path.name}: expected 182 dwords, got {len(words)}")
    return [words[i] for i in range(182)]


def main():
    blocks = []
    for name, m, n, k, e in CASES:
        w = read_words(OUT / name)
        body = "\n".join(" ".join(w[i : i + 8]) for i in range(0, 182, 8))
        blocks.append(
            f'    {{"{name}", {m}, {n}, {k}, {e}, R"MME(\n{body}\n)MME"}},'
        )
    block = "static const golden_case k_goldens[] = {\n" + "\n".join(blocks) + "\n};\n"

    text = TEST.read_text(encoding="utf-8")
    if MARKER not in text:
        raise SystemExit("marker not found in the test file")
    text = text.replace(MARKER, block.rstrip("\n"))
    TEST.write_text(text, encoding="utf-8", newline="\n")
    print(f"embedded {len(CASES)} goldens into {TEST}")


if __name__ == "__main__":
    sys.exit(main())
