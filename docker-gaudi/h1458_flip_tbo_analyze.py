#!/usr/bin/env python3
"""Report the h1458 flip MUL_MAT_ID registry-bite arm raw log."""
import glob
import os
import re
import sys

D = sys.argv[1] if len(sys.argv) > 1 else "run_logs/gaudi/device"
REV = sys.argv[2] if len(sys.argv) > 2 else "1c23f02598"
fs = sorted(glob.glob(os.path.join(D, "bash_._h1458_flip_tbo_arm.sh.%s.log" % REV)))
if not fs:
    print("tbo raw log missing")
    raise SystemExit(1)
path = fs[0]
text = open(path, encoding="utf-8", errors="replace").read()
clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text).replace("\r", "")
knob = re.search(r"^\[gaudi-knobs\].*$", text, re.M)
kn = re.search(r"GGML_GAUDI_MOE_SLOT_QUANT=([^ ]+)", knob.group(0)) if knob else None
klines = [ln.strip() for ln in clean.splitlines() if "kernel ggml_moe_q4_0_slot_gemv_kc" in ln]
arenas = [ln.strip() for ln in clean.splitlines() if "Q4_0 slot arena" in ln]
oks = re.findall(r"\): OK$", clean, re.M)
fails = re.findall(r"\): .*FAIL$", clean, re.M)
notsup = re.findall(r"not supported", clean)
summary = [ln.strip() for ln in clean.splitlines() if re.search(r"[0-9]+/[0-9]+ tests passed", ln)]
att = [ln.strip() for ln in clean.splitlines() if "hlthunk launcher: card" in ln]
fault_re = r"tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|reset device|AXI HBW|RAZWI|PMMU page fault|Compute error|kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|no usable device"
faults = re.findall(fault_re, clean)
launch = open(os.path.join(D, "h1458_slot_flip", "tbo_launch.log"), encoding="utf-8", errors="replace").read()
m = re.findall(r"END tbo rc=(\d+) resets=(\S+)->(\S+) fault=(\d+) raw=(\S+)", launch)
print("raw_log:", path)
print("knob MOE_SLOT_QUANT:", kn.group(1) if kn else "(missing)")
print("attestation:", att[0][:200] if att else "(none)")
print("slot kernel load line count:", len(klines))
for ln in klines[:3]:
    print("  ", ln[:220])
print("MUL_MAT_ID test results: OK=%d FAIL=%d not_supported=%d" % (len(oks), len(fails), len(notsup)))
for ln in fails[:10]:
    print("  FAIL:", ln[:200])
for ln in notsup[:5]:
    print("  not-supported:", ln[:200])
print("test-backend-ops summary:", summary[-1] if summary else "(none)")
print("Q4_0 slot arena lines:", len(arenas))
for ln in arenas[:5]:
    print("  ", ln[:200])
print("faults:", len(faults), faults[:5])
print("launcher END:", m[-1] if m else "(missing)")
