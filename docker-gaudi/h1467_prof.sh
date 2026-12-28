#!/bin/bash
# h1467 -- host-CPU system profiling (perf) of the default ggml-gaudi op launch
# path on the Gaudi2 card host.
#
# Run INSIDE the device container from the mounted build tree (copy this script
# into the build tree root; run_device.sh ships the tree, not docker-gaudi/):
#
#   ./h1467_prof.sh <arm>        ONE arm per invocation
#
# Arms:
#   toolcheck     read-only container/perf/capability/binary-section inventory
#   stat          perf stat on 27B Q4 decode (-p 0 -n 256 -r 1) + load calibration
#   record        perf record -F 999 -g --call-graph dwarf (fallback fp) on the
#                 same decode command; generates perf reports + launch-path view
#   record_q8     same as record on models/Qwen3.8-27B-q8.gguf (only when record
#                 produced a usable profile)
#   record_pp512  same as record on 27B Q4 prefill (-p 512 -n 0 -r 3)
#
# The profiling build is Release (-O3 -DNDEBUG) with -g: the build helper
# word-splits CMAKE_EXTRA_BUILD_OPTIONS, so the equivalent working spelling is
# "-DCMAKE_C_FLAGS=-g -DCMAKE_CXX_FLAGS=-g" (Release adds -O3 -DNDEBUG).
#
# The builder image has no perf binary and lacks its shared libraries; this
# script therefore uses ./perf_bundle/perf_host (the card host's own
# /usr/lib/linux-tools-6.8.0-155/perf + missing libs) from the build tree when
# perf is not in PATH.  --profiling supplies CAP_PERFMON, which perf needs at
# perf_event_paranoid=4.
#
# Safety / policy:
#  * one arm per invocation; fresh process per arm;
#  * all inherited GGML_GAUDI_* and GAUDI_SUBMIT are removed before every run;
#    the arm sets ONLY: LD_LIBRARY_PATH, GGML_GAUDI_LAUNCH=hlthunk,
#    GGML_GAUDI_KERNEL_PATH, GGML_GAUDI_REQUIRE_DEVICE=1,
#    GGML_GAUDI_REQUIRE_LUTS=1, GGML_GAUDI_PASS_CACHE=1;
#  * no in-tree timing knob (LAUNCH_TIMING, SCAL_PASS_TIMING, HOST_CPU_TIMER,
#    FOLD_TIME, PROFILE, OP_TRACE, Q8_TRACE) is set -- they would add clock
#    reads to the path being sampled;
#  * record arms skip model loading with `perf record --delay <ms>` computed
#    from an unprofiled load-dominated run (stat arm, or measured in-arm when
#    no calibration exists for that model), AND build a filtered launch-path
#    report from `perf script` whose call chain contains the backend's
#    graph-compute / op-dispatch / launcher-submit entry symbols.  The
#    unfiltered reports/totals are kept alongside;
#  * profiled wall time is diagnostic, never a timing result.
#
# Outputs under $OUT (default /mnt/run_logs/gaudi/h1467_prof, fetched to
# run_logs/gaudi/device/h1467_prof/):
#   h1467prof_<arm>.<rev>.log / .out / .summary.txt
#   .toolcheck.txt                                  (toolcheck)
#   .perf_stat.txt                                  (stat)
#   .load_cal.<model>.<rev>.txt                     (stat/record)
#   .perf.data / .perf.script.txt / .perf.report_self.txt /
#   .perf.report_children.txt / .perf.report_dso.txt /
#   .perf.report_callgraph.txt / .perf.report.err   (record arms)
#   .launchpath.{summary,self,inclusive,dso,groups,matched,callgraph,top15,strip}.txt
#   .perf_data_note.txt (perf.data > ~200 MB is moved to /mnt/run_logs/h1467_prof_large
#                        and left on the card host, outside the fetched tree)
#
# Seams: H_TREE (default /mnt/build_gaudi), H_OUT, H_LARGE_OUT, H_TIMEOUT.
set -u

PFX=h1467prof
TREE="${H_TREE:-/mnt/build_gaudi}"
OUT="${H_OUT:-/mnt/run_logs/gaudi/h1467_prof}"
LARGE_OUT="${H_LARGE_OUT:-/mnt/run_logs/h1467_prof_large}"
TMO="${H_TIMEOUT:-1800}"
CAL_TMO="${H_CAL_TIMEOUT:-600}"
M27Q4=models/Qwen3.8-27B-q4.gguf
M27Q8=models/Qwen3.8-27B-q8.gguf
LARGE_MAX=$((200*1024*1024))
ATTR='hlthunk launcher: card'
FAULT_RE='tpc_hbw_rresp_err|not completed in|Going to reset|reset device|AXI HBW|RAZWI|agu_resp_intr|submit_at: ioctl failed|PCIE_ADDR_DEC_ERR|qm_sw_err|ARC_AXI|tpc_illegal_instruction|PMMU page fault'
DELAY_FACTOR='1.05'
DELAY_MARGIN_S='1.0'
PERF_EVENTS='cycles,instructions,task-clock,context-switches,page-faults'

ARM="${1:-}"
die() { echo "$PFX: $*" >&2; exit 1; }

case "$ARM" in
    toolcheck|stat|record|record_q8|record_pp512) ;;
    *)
        echo "usage: $0 <toolcheck|stat|record|record_q8|record_pp512>" >&2
        exit 2 ;;
esac

[ -d "$TREE" ] || die "no such tree: $TREE (run inside the device container)"
TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
cd "$TREE_ABS" || exit 1
[ -f build_rev.txt ] || die "$TREE_ABS has no build_rev.txt"
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
mkdir -p "$OUT" || die "cannot create $OUT"

BASE="$OUT/${PFX}_${ARM}.${REV}"
LOG="$BASE.log"
OUTFILE="$BASE.out"
: > "$LOG"; : > "$OUTFILE"

say() { echo "$@" | tee -a "$LOG"; }

# Never inherit a backend knob.  Cleared for every invoked process (perf and
# its target); RUN_ENV carries only the six arm settings.
UNSET_ARGS=(-u GAUDI_SUBMIT)
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
done
export LD_LIBRARY_PATH="$TREE_ABS:$TREE_ABS/perf_bundle:/usr/local/lib"
RUN_ENV=(
    "GGML_GAUDI_LAUNCH=hlthunk"
    "GGML_GAUDI_KERNEL_PATH=$TREE_ABS/kernels"
    "GGML_GAUDI_REQUIRE_DEVICE=1"
    "GGML_GAUDI_REQUIRE_LUTS=1"
    "GGML_GAUDI_PASS_CACHE=1"
)

# perf resolution: container PATH first, then the host-perf bundle shipped in
# the build tree (perf_bundle/perf_host), matching the card host's perf 6.8.12.
PERF=""
if command -v perf >/dev/null 2>&1; then
    PERF="$(command -v perf)"
elif [ -x "$TREE_ABS/perf_bundle/perf_host" ]; then
    PERF="$TREE_ABS/perf_bundle/perf_host"
fi

PY_ANALYZE="$OUT/h1467_analyze.py"

write_header() {
    local lib_md5 perf_ver
    lib_md5="$(md5sum ./libggml-gaudi.so 2>/dev/null | awk '{print $1}')"
    perf_ver="none"
    [ -n "$PERF" ] && perf_ver="$("$PERF" --version 2>&1 | head -1)"
    {
        echo "=== $PFX $ARM @ rev=$REV $(date -u +%FT%TZ) container=$(hostname 2>/dev/null) ==="
        echo "tree=$TREE_ABS"
        echo "binary_md5: $(md5sum ./libggml-gaudi.so ./llama-bench ./llama-cli ./kernels/tpc_func_lut.bin ./kernels/tpc_func_lut32.bin ./libscal.so ./libhl_logger.so 2>/dev/null | tr '\n' ' ')"
        echo "perf_bin=${PERF:-NONE} perf_ver=$perf_ver"
        echo "perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>&1)"
        echo "env_policy: inherited GGML_GAUDI_*/GAUDI_SUBMIT unset per arm; arm env: LD_LIBRARY_PATH=$LD_LIBRARY_PATH ${RUN_ENV[*]}"
        echo "profiling_policy: one arm per invocation; cache ON; no in-tree timing knobs; profiled wall is diagnostic"
    } >> "$LOG" 2>&1
}

TMP="${TMPDIR:-/tmp}/h1467.$$"
cleanup() { rm -f "$TMP".*; }
trap cleanup EXIT

write_analyzer() {
    cat > "$PY_ANALYZE" <<'PYEOF'
#!/usr/bin/env python3
"""h1467 perf-script analyzer: unfiltered totals + filtered launch-path view.

Reads a `perf script` text file (samples with call chains, leaf frame first)
and writes:
  <prefix>.launchpath.summary.txt
  <prefix>.launchpath.self.txt
  <prefix>.launchpath.inclusive.txt
  <prefix>.launchpath.dso.txt
  <prefix>.launchpath.groups.txt
  <prefix>.launchpath.matched.txt
  <prefix>.launchpath.callgraph.txt
  <prefix>.launchpath.top15.txt
  <prefix>.launchpath.strip.txt
"""
import os
import re
import sys
from collections import Counter

script_path, prefix, arm = sys.argv[1], sys.argv[2], sys.argv[3]
model = sys.argv[4] if len(sys.argv) > 4 else ""

HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
OFF_RE = re.compile(r"[+-]0x[0-9a-fA-F]+$")

# Entry-point patterns: the backend's graph-compute, op-dispatch and
# launcher-submit/wait entries.  Matched names are quoted in matched.txt.
ENTRY_PATTERNS = [
    ("graph_compute", re.compile(r"ggml_backend_gaudi_context::graph_compute\b")),
    ("op_dispatch", re.compile(r"ggml_gaudi_compute_forward\b")),
    ("launcher_submit_wait", re.compile(
        r"hlthunk_launcher::(?:launch|synchronize|flush_pass|batch_flush|batch_flush_stage|"
        r"batch_wait_all|batch_wait_words_host_pass|batch_wait_inflight|end_graph|"
        r"drain_claim_cast|queue_mme_in_pass|restore_mme|mirror_pause)\b|"
        r"ggml::gaudi::wait_clock_due\b")),
    ("launcher_api", re.compile(r"\bgaudi_launcher_[a-z_]+\b")),
]

# Group classification rules (leaf-frame based; stated in groups.txt).
RE_LAUNCH_BUILD = re.compile(
    r"(prepared_pass_table|pass_cache_|pass_cache\b|commit_prepared_store|gaudi_pass_words|"
    r"gaudi_pass_graph|batch_flush_stage|build_pass|build_cb|batch_add|batch_append|build_batch|"
    r"pass_table|pass_words)")
RE_LAUNCH_SUBMIT = re.compile(
    r"(hlthunk_launcher::|gaudi_launcher_|::launch\(|::synchronize\(|flush_pass|"
    r"batch_flush\b|batch_wait_all|end_graph|drain_claim_cast|submit_|wait_clock_due|"
    r"batch_wait_words_host_pass|batch_wait_inflight)")

STRIP_KXN_RE = re.compile(r"mme_mul_mat_kxn_claim")
STRIP_STR_RE = re.compile(r"(?i)(dequant|kxn_strip|strip_dequant|dequant_q4_0)")


def basename_dso(dso):
    d = dso or ""
    d = d.replace(" (deleted)", "")
    return os.path.basename(d) if "/" in d else d


def classify(dso, sym, enclosing_sym=None):
    d = basename_dso(dso)
    if d.startswith("[kernel") or "kallsyms" in d or d == "[unknown]":
        return "kernel"
    if "libscal" in d:
        return "libscal"
    if (d.startswith("libc.") or d.startswith("libm.") or d.startswith("ld-linux")
            or d.startswith("libpthread") or d.startswith("librt") or d == "[vdso]"):
        return "libc"
    if "libggml-gaudi" in d:
        cands = [sym]
        if enclosing_sym and enclosing_sym != sym:
            cands.append(enclosing_sym)
        for s in cands:
            if RE_LAUNCH_BUILD.search(s):
                return "pass building"
        for s in cands:
            if RE_LAUNCH_SUBMIT.search(s):
                return "launcher submit and wait"
        return "Gaudi op dispatch"
    if "libhlthunk" in d or "libhl-thunk" in d:
        return "libhlthunk and other libraries"
    if ("libllama" in d or "libggml" in d or d.startswith("llama-bench")
            or d.startswith("llama-cli")):
        return "llama.cpp framework"
    return "libhlthunk and other libraries"


def parse_frame(line):
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    parts = s.split(None, 1)
    if len(parts) < 2:
        return None
    addr, rest = parts[0], parts[1].strip()
    if not HEX_RE.match(addr):
        return None
    dso = ""
    sym = rest
    if rest.endswith(")"):
        i = rest.rfind(" (")
        if i >= 0:
            sym = rest[:i].strip()
            dso = rest[i + 2:-1].strip()
    sym = OFF_RE.sub("", sym)
    return (sym, dso)


# perf script header (observed with perf 6.8.12, per-process record):
#   comm pid [cpu] timestamp: period event:
# the [cpu] field is absent for per-process (non -a) records, so it is optional.
HEADER_RE = re.compile(r"^(.*?)\s+(\d+)\s+(?:\[(\d+)\]\s+)?([0-9.]+):\s+(\d+)\s+(\S+)")


def parse_header(line):
    m = HEADER_RE.match(line)
    if not m:
        return (0.0, 1)
    try:
        t = float(m.group(4))
    except ValueError:
        t = 0.0
    try:
        w = int(m.group(5))
    except ValueError:
        w = 1
    return (t, w)


total_w = 0
total_n = 0
lp_w = 0
lp_n = 0
gc_w = 0
gc_n = 0

unf_self = Counter()
unf_dso = Counter()
unf_grp = Counter()
lp_self = Counter()
lp_dso = Counter()
lp_grp = Counter()
lp_incl = Counter()
matched_syms = {name: Counter() for name, _ in ENTRY_PATTERNS}
strip_syms = Counter()

t_all_min = None
t_all_max = None
t_lp_min = None

strip_kxn_w = 0
strip_kxn_n = 0
strip_dequant_direct_w = 0
strip_dequant_direct_n = 0
strip_cast_w = 0
strip_cast_n = 0
strip_other_launch_w = 0
strip_other_launch_n = 0
strip_other_caller = Counter()
strip_str_w = 0
strip_str_n = 0

# tree under graph_compute: node = [weight, self_weight, children dict]
tree_root = [0, 0, {}]

cur_frames = None
cur_time = 0.0
cur_w = 1


def flush_sample(frames, t, w):
    global total_w, total_n, lp_w, lp_n, gc_w, gc_n, t_all_min, t_all_max, t_lp_min
    global strip_kxn_w, strip_kxn_n, strip_dequant_direct_w, strip_dequant_direct_n
    global strip_cast_w, strip_cast_n, strip_other_launch_w, strip_other_launch_n
    global strip_str_w, strip_str_n
    if not frames:
        return
    # perf script prints DWARF inlined frames as `symbol (inlined)` at the same
    # address as the next real frame (leaf-first order).  Give each inlined
    # frame the dso of the next enclosing real frame, and remember the real
    # enclosing function for group classification.
    nfr = len(frames)
    resolved = [None] * nfr
    enclosing_sym = [frames[i][0] for i in range(nfr)]
    cur_dso = ""
    cur_sym = ""
    for i in range(nfr - 1, -1, -1):
        sym_i, dso_i = frames[i]
        if dso_i not in ("inlined", "(inlined)"):
            cur_dso = dso_i
            cur_sym = sym_i
            resolved[i] = (sym_i, dso_i)
            enclosing_sym[i] = sym_i
        else:
            resolved[i] = (sym_i, cur_dso if cur_dso else dso_i)
            enclosing_sym[i] = cur_sym if cur_sym else sym_i
    frames = resolved
    leaf_enclosing = enclosing_sym[0]
    total_w += w
    total_n += 1
    if t_all_min is None or (t and t < t_all_min):
        t_all_min = t if t else t_all_min
    if t and (t_all_max is None or t > t_all_max):
        t_all_max = t
    leaf_sym, leaf_dso = frames[0]
    unf_self[(leaf_sym, leaf_dso)] += w
    unf_dso[basename_dso(leaf_dso)] += w
    unf_grp[classify(leaf_dso, leaf_sym, leaf_enclosing)] += w

    cats_found = set()
    frame_syms = []
    for sym, dso in frames:
        frame_syms.append(sym)
        for name, rx in ENTRY_PATTERNS:
            if rx.search(sym):
                cats_found.add(name)
                matched_syms[name][(sym, dso)] += w

    if cats_found:
        lp_w += w
        lp_n += 1
        if t and (t_lp_min is None or t < t_lp_min):
            t_lp_min = t
        lp_self[(leaf_sym, leaf_dso)] += w
        lp_dso[basename_dso(leaf_dso)] += w
        lp_grp[classify(leaf_dso, leaf_sym, leaf_enclosing)] += w
        seen = set()
        for f in frames:
            if f not in seen:
                seen.add(f)
                lp_incl[f] += w

    # call-graph subtree under the backend graph_compute entry
    gidx = None
    for i, sym in enumerate(frame_syms):
        if ENTRY_PATTERNS[0][1].search(sym):
            gidx = i
            break
    if gidx is not None:
        gc_w += w
        gc_n += 1
        node = tree_root
        node[0] += w
        for i in range(gidx, -1, -1):  # entry -> ... -> leaf
            sym, dso = frames[i]
            key = (sym, basename_dso(dso))
            ch = node[2].get(key)
            if ch is None:
                ch = [0, 0, {}]
                node[2][key] = ch
            ch[0] += w
            node = ch
        node[1] += w  # self at leaf

    # strip dequant launch accounting
    if cats_found:
        has_kxn = any(STRIP_KXN_RE.search(s) for s in frame_syms)
        has_str = any(STRIP_STR_RE.search(s) for s in frame_syms)
        if has_kxn:
            strip_kxn_w += w
            strip_kxn_n += 1
        if has_str:
            strip_str_w += w
            strip_str_n += 1
            for s in frame_syms:
                if STRIP_STR_RE.search(s):
                    strip_syms[s] += w
        launch_idx = None
        for i, s in enumerate(frame_syms):
            if "hlthunk_launcher::launch" in s:
                launch_idx = i
                break
        if has_kxn and launch_idx is not None:
            caller = frame_syms[launch_idx + 1] if launch_idx + 1 < len(frame_syms) else ""
            if STRIP_KXN_RE.search(caller):
                strip_dequant_direct_w += w
                strip_dequant_direct_n += 1
            elif "desc_cast_f16_to_f32_strip" in caller:
                strip_cast_w += w
                strip_cast_n += 1
            else:
                strip_other_launch_w += w
                strip_other_launch_n += 1
                strip_other_caller[caller or "(none)"] += w


first_line = True
with open(script_path, "r", errors="replace") as fh:
    for raw in fh:
        line = raw.rstrip("\n")
        if not line.strip():
            continue
        if line[0].isspace():
            if cur_frames is None:
                continue
            fr = parse_frame(line)
            if fr is not None:
                cur_frames.append(fr)
        else:
            if cur_frames is not None:
                flush_sample(cur_frames, cur_time, cur_w)
            if line.startswith("#"):
                cur_frames = None
                continue
            cur_frames = []
            cur_time, cur_w = parse_header(line)
flush_sample(cur_frames, cur_time, cur_w)


def pct(x, base):
    return (100.0 * x / base) if base else 0.0


def fmt_table(title, counter, base_lp, base_tot, out_path, limit=25, sort_self=True):
    rows = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    with open(out_path, "w") as out:
        out.write("%s\n" % title)
        out.write("base_launchpath_weight=%d base_total_weight=%d rows=%d\n" % (lp_w, total_w, len(rows)))
        out.write("rank  pct_launchpath  pct_total      weight  symbol  (dso)\n")
        for i, ((sym, dso), w) in enumerate(rows[:limit], 1):
            out.write("%4d  %13.3f%%  %8.3f%%  %12d  %s  (%s)\n"
                      % (i, pct(w, base_lp), pct(w, base_tot), w, sym, dso))
    return rows


usable = 1 if (gc_n > 0 and lp_n > 0) else 0

self_rows = fmt_table("top 25 self symbols (launch-path filtered view)",
                      lp_self, lp_w, total_w, prefix + ".launchpath.self.txt", 25)
incl_rows = fmt_table("top 25 inclusive symbols (launch-path filtered view)",
                      lp_incl, lp_w, total_w, prefix + ".launchpath.inclusive.txt", 25)

with open(prefix + ".launchpath.top15.txt", "w") as out:
    out.write("=== h1467 launch-path TOP-15 SELF (%s, %s) ===\n" % (arm, model))
    for i, ((sym, dso), w) in enumerate(self_rows[:15], 1):
        out.write("%2d. %7.3f%%  %s  (%s)\n" % (i, pct(w, lp_w), sym, basename_dso(dso)))
    out.write("=== h1467 launch-path TOP-15 INCLUSIVE (%s, %s) ===\n" % (arm, model))
    for i, ((sym, dso), w) in enumerate(incl_rows[:15], 1):
        out.write("%2d. %7.3f%%  %s  (%s)\n" % (i, pct(w, lp_w), sym, basename_dso(dso)))

# by-dso
for tag, cnt, base_lp, base_tot, path in (
        ("launch-path", lp_dso, lp_w, total_w, prefix + ".launchpath.dso.txt"),
        ("unfiltered", unf_dso, total_w, total_w, prefix + ".launchpath.dso_unfiltered.txt")):
    rows = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    with open(path, "w") as out:
        out.write("by-dso (%s view; leaf dso) base_lp=%d base_tot=%d\n" % (tag, lp_w, total_w))
        out.write("rank  pct_launchpath  pct_total      weight  dso\n")
        for i, (d, w) in enumerate(rows, 1):
            out.write("%4d  %13.3f%%  %8.3f%%  %12d  %s\n"
                      % (i, pct(w, base_lp), pct(w, base_tot), w, d))

# groups
GROUPS = ["llama.cpp framework", "Gaudi op dispatch", "pass building",
          "launcher submit and wait", "libscal", "libhlthunk and other libraries",
          "libc", "kernel"]
with open(prefix + ".launchpath.groups.txt", "w") as out:
    out.write("sample grouping (leaf symbol/dso based)\n")
    out.write("rules: libscal dso -> libscal; libc/libm/ld-linux/libpthread/librt/[vdso] -> libc; "
              "libhlthunk or other non-framework dso -> libhlthunk and other libraries; "
              "libllama/libggml*/llama-bench/llama-cli -> llama.cpp framework; "
              "libggml-gaudi symbols: pass-building regex (%s) -> pass building, "
              "else launcher-submit regex (%s) -> launcher submit and wait, else Gaudi op dispatch; "
              "[kernel]* -> kernel\n" % (RE_LAUNCH_BUILD.pattern, RE_LAUNCH_SUBMIT.pattern))
    out.write("group  lp_weight  lp_pct  total_weight  total_pct\n")
    for g in GROUPS:
        lw = lp_grp.get(g, 0)
        tw = unf_grp.get(g, 0)
        out.write("%-32s %12d %8.3f%% %12d %8.3f%%\n"
                  % (g, lw, pct(lw, lp_w), tw, pct(tw, total_w)))

# matched entry symbols
with open(prefix + ".launchpath.matched.txt", "w") as out:
    out.write("entry-point symbols matched in call chains (quoted from perf script)\n")
    for name, _ in ENTRY_PATTERNS:
        out.write("== category %s ==\n" % name)
        for (sym, dso), w in matched_syms[name].most_common():
            out.write("  %12d  %s  (%s)\n" % (w, sym, dso))

# call-graph tree under graph_compute
def write_tree(out, node, depth, max_depth, max_children, label):
    # node = [incl, selfw, children]
    incl = node[0]
    if incl == 0:
        return
    selfw = node[1]
    pad = "  " * depth
    out.write("%s%s  incl=%.3f%%  self=%.3f%%  weight=%d\n"
              % (pad, label, pct(incl, lp_w), pct(selfw, lp_w), incl))
    if depth >= max_depth:
        if node[2]:
            out.write("%s  ... (%d children not expanded)\n" % (pad, len(node[2])))
        return
    kids = sorted(node[2].items(), key=lambda kv: (-kv[1][0], kv[0][0]))
    min_w = max(1, int(0.002 * max(1, lp_w)))
    shown = 0
    for (sym, dso), ch in kids:
        if shown >= max_children:
            out.write("%s  ... (%d more children below %.1f%% each)\n"
                      % (pad, len(kids) - shown, pct(ch[0], lp_w)))
            break
        if ch[0] < min_w and depth > 1:
            continue
        write_tree(out, ch, depth + 1, max_depth, max_children,
                   "%s  (%s)" % (sym, basename_dso(dso)))
        shown += 1

with open(prefix + ".launchpath.callgraph.txt", "w") as out:
    out.write("call graph under the backend graph_compute entry (%s, %s)\n" % (arm, model))
    out.write("launchpath_weight=%d launchpath_samples=%d graph_compute_weight=%d graph_compute_samples=%d\n"
              % (lp_w, lp_n, gc_w, gc_n))
    out.write("entry = %s (first frame matching /%s/)\n"
              % (ENTRY_PATTERNS[0][1].pattern, "graph_compute"))
    if tree_root[0] > 0:
        write_tree(out, tree_root, 0, 12, 12, "graph_compute [entry]")
    else:
        out.write("(no samples with a graph_compute frame)\n")

# strip dequant metrics
with open(prefix + ".launchpath.strip.txt", "w") as out:
    out.write("strip-route / strip dequant launch samples (%s, %s)\n" % (arm, model))
    out.write("launchpath_weight=%d launchpath_samples=%d graph_compute_weight=%d\n"
              % (lp_w, lp_n, gc_w))
    out.write("kernel_name_string_in_source=dequant_q4_0_f16_blk128 (runtime arg to l.launch, not a host symbol)\n")
    out.write("strip_claim_mme_mul_mat_kxn_claim_weight=%d pct_launchpath=%.3f%% samples=%d\n"
              % (strip_kxn_w, pct(strip_kxn_w, lp_w), strip_kxn_n))
    out.write("strip_dequant_direct_launch_weight=%d pct_launchpath=%.3f%% samples=%d "
              "(hlthunk_launcher::launch called directly by mme_mul_mat_kxn_claim)\n"
              % (strip_dequant_direct_w, pct(strip_dequant_direct_w, lp_w), strip_dequant_direct_n))
    out.write("strip_cast_store_launch_weight=%d pct_launchpath=%.3f%% samples=%d "
              "(desc_cast_f16_to_f32_strip -> launch)\n"
              % (strip_cast_w, pct(strip_cast_w, lp_w), strip_cast_n))
    out.write("strip_other_launch_weight=%d pct_launchpath=%.3f%% samples=%d\n"
              % (strip_other_launch_w, pct(strip_other_launch_w, lp_w), strip_other_launch_n))
    for caller, w in strip_other_caller.most_common(10):
        out.write("  other_caller %12d  %s\n" % (w, caller))
    out.write("strip_string_match_weight=%d pct_launchpath=%.3f%% samples=%d\n"
              % (strip_str_w, pct(strip_str_w, lp_w), strip_str_n))
    for sym, w in strip_syms.most_common(20):
        out.write("  strip_sym %12d  %s\n" % (w, sym))

# summary
with open(prefix + ".launchpath.summary.txt", "w") as out:
    out.write("arm=%s\nmodel=%s\n" % (arm, model))
    out.write("total_samples=%d\ntotal_weight=%d\n" % (total_n, total_w))
    out.write("launchpath_samples=%d\nlaunchpath_weight=%d\n" % (lp_n, lp_w))
    out.write("launchpath_share_samples=%.3f%%\n" % pct(lp_n, total_n))
    out.write("launchpath_share_weight=%.3f%%\n" % pct(lp_w, total_w))
    out.write("graph_compute_samples=%d\ngraph_compute_weight=%d\n" % (gc_n, gc_w))
    out.write("kernel_samples=%d\n" % unf_grp.get("kernel", 0))
    out.write("t_all_min=%s\nt_all_max=%s\nt_launchpath_min=%s\n"
              % (t_all_min, t_all_max, t_lp_min))
    out.write("strip_claim_weight=%d\nstrip_claim_pct_launchpath=%.3f%%\n"
              % (strip_kxn_w, pct(strip_kxn_w, lp_w)))
    out.write("strip_dequant_direct_launch_weight=%d\nstrip_dequant_direct_launch_pct_launchpath=%.3f%%\n"
              % (strip_dequant_direct_w, pct(strip_dequant_direct_w, lp_w)))
    out.write("usable=%d\n" % usable)

print("analyze_usable=%d total_samples=%d total_weight=%d launchpath_samples=%d launchpath_weight=%d "
      "launchpath_share_samples=%.2f%% launchpath_share_weight=%.2f%% graph_compute_samples=%d "
      "kernel_samples=%d strip_claim_pct=%.2f%% strip_dequant_direct_launch_pct=%.2f%%"
      % (usable, total_n, total_w, lp_n, lp_w, pct(lp_n, total_n), pct(lp_w, total_w),
         gc_n, unf_grp.get("kernel", 0), pct(strip_kxn_w, lp_w),
         pct(strip_dequant_direct_w, lp_w)))
PYEOF
    chmod +x "$PY_ANALYZE" 2>/dev/null || true
}

emit_core_summary() {
    local attr l10 l10_hits l10_census knobs faults sumfile pdata_note perf_note
    local arc_knob arc_dbg_lines arc_ok
    attr="$(grep -am1 "$ATTR" "$LOG" 2>/dev/null || true)"
    l10="$(grep -a 'L10 pass cache FINAL:' "$LOG" | tail -1 | sed 's/^\[gaudi-timing\] --- //' || true)"
    l10_hits="$(printf '%s' "$l10" | sed -n 's/.*FINAL: \([0-9][0-9]*\) hits.*/\1/p')"
    [ -n "$l10_hits" ] || l10_hits=0
    l10_census="$(grep -a 'L10 census:' "$LOG" | tail -1 | sed 's/^\[gaudi-timing\] --- //' || true)"
    knobs="$(grep -a '^\[gaudi-knobs\]' "$LOG" | tail -1 || true)"
    faults="$(grep -aEm1 "$FAULT_RE" "$LOG" 2>/dev/null || true)"
    arc_knob="$(printf '%s' "$knobs" | grep -o 'GGML_GAUDI_ARC_DEBUG=[^ ]*' | tail -1 || true)"
    if [ -z "$arc_knob" ]; then
        if env | grep -q '^GGML_GAUDI_ARC_DEBUG='; then
            arc_knob="GGML_GAUDI_ARC_DEBUG=SET_IN_ENV"
        else
            arc_knob="GGML_GAUDI_ARC_DEBUG=(unset; no gaudi-knobs line)"
        fi
    fi
    arc_dbg_lines="$(grep -a -c 'sched-arc: device in debug mode' "$LOG" 2>/dev/null || true)"
    arc_dbg_lines="${arc_dbg_lines:-0}"
    arc_ok=0
    if [ "$arc_dbg_lines" -eq 0 ] && printf '%s' "$arc_knob" | grep -q 'GGML_GAUDI_ARC_DEBUG=(unset'; then
        arc_ok=1
    fi
    sumfile="$BASE.summary.txt"
    {
        echo "arm=$ARM rev=$REV rc=$LAST_RC"
        echo "attestation=${attr:-NONE}"
        echo "l10_hits=$l10_hits"
        echo "l10_pass_cache=${l10:-NONE}"
        echo "l10_census=${l10_census:-NONE}"
        echo "gaudi_knobs=${knobs:-NONE}"
        echo "arc_debug_knob=$arc_knob"
        echo "sched_arc_debug_mode_lines=$arc_dbg_lines"
        echo "arc_debug_off_ok=$arc_ok"
        echo "device_fault_line=${faults:-NONE}"
        if [ -s "$BASE.perf_data_note.txt" ]; then cat "$BASE.perf_data_note.txt"; fi
    } > "$sumfile"
    say "ARM $ARM rev=$REV rc=$LAST_RC"
    say "  ATTR      ${attr:-none}"
    say "  L10       ${l10:-none} (hits=$l10_hits)"
    say "  L10CENSUS ${l10_census:-none}"
    say "  KNOBS     ${knobs:-none}"
    say "  ARCDEBUG  knob=$arc_knob debug_mode_lines=$arc_dbg_lines arc_debug_off_ok=$arc_ok"
    say "  FAULTS    ${faults:-none}"
    [ -s "$BASE.perf_data_note.txt" ] && say "  PERFDATA  $(cat "$BASE.perf_data_note.txt")"
}

write_header

# ---------------------------------------------------------------------------
# arm: toolcheck (read-only inventory; no model/device job)
# ---------------------------------------------------------------------------
if [ "$ARM" = "toolcheck" ]; then
    TC="$BASE.toolcheck.txt"
    : > "$TC"
    {
        echo "== h1467 container toolcheck $(date -u +%Y-%m-%dT%H:%M:%SZ) =="
        echo "host: $(hostname 2>/dev/null) user: $(id -un 2>/dev/null) uid=$(id -u 2>/dev/null)"
        echo "kernel: $(uname -a 2>&1)"
        echo "--- perf ---"
        if [ -n "$PERF" ]; then
            echo "perf_path: $PERF"
            "$PERF" --version 2>&1
        else
            echo "perf: NOT FOUND in container and no perf_bundle/perf_host"
        fi
        echo "perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid 2>&1)"
        echo "kptr_restrict: $(cat /proc/sys/kernel/kptr_restrict 2>&1)"
        echo "--- /proc/self/status caps ---"
        grep -E '^(Uid|Gid|Cap(Inh|Prm|Eff|Bnd|Amb)|NoNewPrivs|Seccomp)' /proc/self/status 2>&1
        echo "--- perf stat preflight (cycles,instructions,task-clock,context-switches,page-faults) ---"
        if [ -n "$PERF" ]; then
            timeout 20 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
                "$PERF" stat -e "$PERF_EVENTS" true >"$TMP.tcstat" 2>&1
            echo "perf_stat_preflight_rc=$?"
            cat "$TMP.tcstat"
            for cg in dwarf fp; do
                rm -f "$TMP.tcrec.$cg.data"
                timeout 20 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
                    "$PERF" record -F 999 -g --call-graph "$cg" -o "$TMP.tcrec.$cg.data" true \
                    >"$TMP.tcrec.$cg.out" 2>&1
                echo "perf_record_${cg}_preflight_rc=$? data_bytes=$(wc -c < "$TMP.tcrec.$cg.data" 2>/dev/null || echo 0)"
                cat "$TMP.tcrec.$cg.out"
            done
        else
            echo "perf_stat_preflight_rc=127 (perf absent)"
            echo "perf_record_dwarf_preflight_rc=127 (perf absent)"
            echo "perf_record_fp_preflight_rc=127 (perf absent)"
        fi
        echo "--- binary symbol/debug sections (binutils) ---"
        for f in libggml-gaudi.so llama-bench; do
            echo "== $f =="
            if command -v file >/dev/null 2>&1; then file "$f" 2>&1; fi
            if command -v readelf >/dev/null 2>&1; then
                readelf -S "$f" 2>/dev/null | grep -E '\.symtab|\.debug_info|\.debug_line|\.debug_frame|\.eh_frame|\.text'
            else
                echo "readelf: NOT FOUND"
            fi
        done
        echo "--- other tools ---"
        for t in strace valgrind python3 readelf nm addr2line; do
            printf '%-10s ' "$t"; command -v "$t" || echo "NOT FOUND"
        done
        echo "--- perf_bundle ---"
        ls -la "$TREE_ABS/perf_bundle" 2>/dev/null || echo "no perf_bundle/"
        echo "== end toolcheck =="
    } > "$TC" 2>&1
    cat "$TC" >> "$LOG"
    LAST_RC=0
    emit_core_summary
    say "== $PFX toolcheck rev=$REV done ($(wc -l < "$TC") lines in $TC) =="
    exit 0
fi

# ---------------------------------------------------------------------------
# common: perf preflight, load calibration, record/report helpers
# ---------------------------------------------------------------------------
[ -n "$PERF" ] || die "no perf binary (no PATH perf, no ./perf_bundle/perf_host)"
[ -x ./llama-bench ] || die "llama-bench missing/not executable"

run_target() { # run with the arm env; stdout->OUTFILE, stderr->LOG
    timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} "$@" \
        > "$OUTFILE" 2>> "$LOG"
}

cal_file() { echo "$OUT/load_cal.${REV}.$(basename "$1").txt"; }

measure_load_wall() { # <model> -> echoes wall seconds of unprofiled -p 0 -n 1 -r 1
    local model="$1" cal t0 t1 rc wall
    cal="$(cal_file "$model")"
    if [ -s "$cal" ]; then
        awk '{print $3}' "$cal" | sed -n 's/^wall_s=//p'
        return 0
    fi
    t0="$(date +%s.%N)"
    : > "$BASE.cal.log"
    timeout "$CAL_TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        ./llama-bench -m "$model" -p 0 -n 1 -r 1 -ngl 99 -nkvo 0 -lm dio \
        > "$BASE.cal.out" 2>> "$BASE.cal.log"
    rc=$?
    t1="$(date +%s.%N)"
    wall="$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b - a}')"
    printf 'model=%s rc=%s wall_s=%s (unprofiled -p 0 -n 1 -r 1; load-dominated)\n' \
        "$model" "$rc" "$wall" > "$cal"
    echo "$wall"
}

preflight_perf_stat() {
    timeout 20 env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
        "$PERF" stat -e "$PERF_EVENTS" true >"$TMP.pstat" 2>&1
    local rc=$?
    if [ "$rc" -eq 0 ] && grep -q 'Performance counter stats' "$TMP.pstat" 2>/dev/null; then
        return 0
    fi
    echo "[perf] stat preflight failed rc=$rc" >> "$LOG"
    cat "$TMP.pstat" >> "$LOG" 2>/dev/null || true
    return 1
}

generate_perf_reports() { # <perf.data>
    local pdata="$1"
    local err="$BASE.perf.report.err"
    : > "$err"
    timeout "$TMO" "$PERF" script -i "$pdata" > "$BASE.perf.script.txt" 2>> "$err" || \
        echo "perf script failed rc=$?" >> "$err"
    timeout "$TMO" "$PERF" report --stdio --no-children --sort symbol,dso --percent-limit 0 -i "$pdata" \
        > "$BASE.perf.report_self.txt" 2>> "$err" || echo "perf report self failed rc=$?" >> "$err"
    timeout "$TMO" "$PERF" report --stdio --children --sort symbol,dso --percent-limit 0 -i "$pdata" \
        > "$BASE.perf.report_children.txt" 2>> "$err" || echo "perf report children failed rc=$?" >> "$err"
    timeout "$TMO" "$PERF" report --stdio --no-children --sort dso --percent-limit 0 -i "$pdata" \
        > "$BASE.perf.report_dso.txt" 2>> "$err" || echo "perf report dso failed rc=$?" >> "$err"
    timeout "$TMO" "$PERF" report --stdio --no-children --sort symbol,dso \
        --call-graph graph,0.5,caller --percent-limit 0 -i "$pdata" \
        > "$BASE.perf.report_callgraph.txt" 2>> "$err" || echo "perf report callgraph failed rc=$?" >> "$err"
}

# ---------------------------------------------------------------------------
# arm: stat
# ---------------------------------------------------------------------------
if [ "$ARM" = "stat" ]; then
    CMD=(./llama-bench -m "$M27Q4" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio)
    [ -f "$M27Q4" ] || die "model missing: $TREE_ABS/$M27Q4"
    preflight_perf_stat || die "perf stat preflight failed (see log)"
    PSTAT="$BASE.perf_stat.txt"
    run_target "$PERF" stat -e "$PERF_EVENTS" -o "$PSTAT" -- "${CMD[@]}"
    LAST_RC=$?
    tc_ms="$(awk '/task-clock/ {gsub(/,/,"",$1); print $1}' "$PSTAT" 2>/dev/null | head -1)"
    per_tok="$(awk -v ms="${tc_ms:-0}" 'BEGIN{printf "%.4f", ms/256.0}')"
    say "  PERFSTAT  $(tr '\n' ' ' < "$PSTAT" 2>/dev/null | sed 's/  */ /g')"
    say "  TASKCLOCK task_clock_ms=${tc_ms:-?} decode_tokens=256 host_cpu_ms_per_decode_token=${per_tok}"
    # load calibration for the record arms (unprofiled, load-dominated)
    cal_wall="$(measure_load_wall "$M27Q4")"
    say "  LOADCAL   model=$M27Q4 wall_s=${cal_wall:-?} (unprofiled -p 0 -n 1 -r 1)"
    say "  STATDERIV task_clock_ms=${tc_ms:-?} host_cpu_ms_per_decode_token=${per_tok} load_wall_s=${cal_wall:-?}"
    emit_core_summary
    exit "$LAST_RC"
fi

# ---------------------------------------------------------------------------
# record arms: record, record_q8, record_pp512
# ---------------------------------------------------------------------------
case "$ARM" in
    record)
        MODEL="$M27Q4"
        CMD=(./llama-bench -m "$MODEL" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio) ;;
    record_q8)
        MODEL="$M27Q8"
        CMD=(./llama-bench -m "$MODEL" -p 0 -n 256 -r 1 -ngl 99 -nkvo 0 -lm dio) ;;
    record_pp512)
        MODEL="$M27Q4"
        CMD=(./llama-bench -m "$MODEL" -p 512 -n 0 -r 3 -ngl 99 -nkvo 0 -lm dio) ;;
esac

if [ "$ARM" = "record_q8" ]; then
    RSUM="$OUT/${PFX}_record.${REV}.launchpath.summary.txt"
    if [ ! -s "$RSUM" ] || ! grep -q '^usable=1$' "$RSUM"; then
        say "record_q8 skipped: arm 'record' produced no usable profile ($RSUM)"
        LAST_RC=2
        emit_core_summary
        exit 2
    fi
fi
[ -f "$MODEL" ] || die "model missing: $TREE_ABS/$MODEL"

# 1) load skip: unprofiled load-dominated calibration -> perf record --delay <ms>
cal_wall="$(measure_load_wall "$MODEL")"
if [ -z "${cal_wall:-}" ]; then
    say "LOADCAL failed; running perf record without --delay"
    DELAY_MS=""
else
    DELAY_MS="$(awk -v w="$cal_wall" -v f="$DELAY_FACTOR" -v m="$DELAY_MARGIN_S" \
        'BEGIN{printf "%d", int(w*1000*f + m*1000)}')"
    say "LOADCAL model=$MODEL calibrate_wall_s=$cal_wall delay_ms=$DELAY_MS (factor=$DELAY_FACTOR margin_s=$DELAY_MARGIN_S)"
fi

# 2) perf record; dwarf first, fp fallback
PDATA="$BASE.perf.data"
rm -f "$PDATA"
LAST_RC=1
CG_USED=""
for cg in dwarf fp; do
    rm -f "$PDATA"
    DELAY_ARG=()
    [ -n "${DELAY_MS:-}" ] && DELAY_ARG=(--delay "$DELAY_MS")
    run_target "$PERF" record -F 999 -g --call-graph "$cg" "${DELAY_ARG[@]}" -o "$PDATA" -- "${CMD[@]}"
    LAST_RC=$?
    if [ "$LAST_RC" -eq 0 ] && [ -s "$PDATA" ]; then
        CG_USED="$cg"
        break
    fi
    say "RECORD cg=$cg failed rc=$LAST_RC data_bytes=$(wc -c < "$PDATA" 2>/dev/null || echo 0); trying next"
done
if [ -z "$CG_USED" ]; then
    say "RECORD FAILED: no usable perf.data with dwarf or fp (rc=$LAST_RC)"
    emit_core_summary
    exit 1
fi
say "RECORD cg=$CG_USED rc=$LAST_RC data_bytes=$(stat -c %s "$PDATA" 2>/dev/null || echo 0) delay_ms=${DELAY_MS:-none}"

# 3) reports + launch-path analysis
generate_perf_reports "$PDATA"
write_analyzer
if command -v python3 >/dev/null 2>&1; then
    timeout "$TMO" python3 "$PY_ANALYZE" "$BASE.perf.script.txt" "$BASE" "$ARM" "$MODEL" \
        >"$BASE.analyze.out" 2>> "$LOG"
    arc=$?
    say "ANALYZE rc=$arc $(cat "$BASE.analyze.out" 2>/dev/null)"
else
    say "ANALYZE skipped: python3 not found"
fi

# 4) perf.data size policy: leave > ~200 MB on the card host, outside fetched tree
psz="$(stat -c %s "$PDATA" 2>/dev/null || echo 0)"
if [ "$psz" -gt "$LARGE_MAX" ]; then
    mkdir -p "$LARGE_OUT" 2>/dev/null || true
    if mv "$PDATA" "$LARGE_OUT/${PFX}_${ARM}.${REV}.perf.data" 2>/dev/null; then
        echo "perf_data=left_on_card_host:$LARGE_OUT/${PFX}_${ARM}.${REV}.perf.data size_bytes=$psz (>200MB, not in fetched run_logs/gaudi)" \
            > "$BASE.perf_data_note.txt"
    else
        echo "perf_data=kept:$PDATA size_bytes=$psz (move to $LARGE_OUT failed)" > "$BASE.perf_data_note.txt"
    fi
else
    echo "perf_data=fetched:$PDATA size_bytes=$psz" > "$BASE.perf_data_note.txt"
fi

# 5) summary
emit_core_summary
# copy the launch-path top-15 into the log for a compact forwardable record
if [ -s "$BASE.launchpath.top15.txt" ]; then
    cat "$BASE.launchpath.top15.txt" >> "$LOG"
fi
exit "$LAST_RC"
