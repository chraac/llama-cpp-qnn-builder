"""Window for the index-space diagnostic: just check the harness gates in summary.txt."""
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = Path(a.raw, "summary.txt").read_text(encoding="utf-8", errors="replace")
    ok = "gate: HARNESS_OK" in s
    runs = [l for l in s.splitlines() if l.startswith("RUN ")]
    n_ok = sum(1 for l in runs if "proc_rc=0" in l and "guard" not in l and "ok=1" in l)
    print(f"DIAG harness summary ok={ok} runs={len(runs)} runs_ok={n_ok}")
    return 0 if ok and runs and n_ok == len(runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
