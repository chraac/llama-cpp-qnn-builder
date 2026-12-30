#!/usr/bin/env python3
"""Offline summary + gate re-check for the h1477 Q8_0 dequant chain A/B.

Reads the raw probe logs fetched from the card into
<out-root>/{u2,un8}/<arm>.<rev>.log plus the launcher records, re-evaluates
the per-arm gates, and prints the pre-registered tables.  No card, no ssh.

Invoked by docker-gaudi/h1477chain_launch.sh `summary`; usable standalone on
synthetic logs for a dry run.
"""
import argparse
import hashlib
import os
import re
import statistics
import sys

FAULT_RE = re.compile(
    r"tpc_hbw_rresp_err|CS [0-9]+ not completed|not completed in|completion STALLED|"
    r"reset device|Going to reset|AXI HBW|RAZWI|PMMU page fault|Compute error|"
    r"kernel ELF not found|Segmentation fault|SIGSEGV|ggml_abort|exceeds LUT cache|"
    r"no usable device|alloc failed|allocation failed|host map failed|reading .* failed|"
    r"upload failed|repack failed|ARC0 DCCM|SET_MODE failed|ctx_init failed|scal_init failed|"
    r"DEVICE FAULT"
)
TIME_RE = re.compile(
    r"^\[PROF TIME\] shape=(\d+)x(\d+) N=(\d+) K=(\d+) n_tok=(\d+) arm=(\w+) "
    r"median=([0-9.]+) min=([0-9.]+) max=([0-9.]+) runs=(\d+) warmup=(\d+) ok=1$"
)
VER_RE = re.compile(
    r"^\[PROF VERIFY\] shape=(\d+)x(\d+) n_tok=(\d+) check=(\w+) result=(\w+)\s*(.*)$"
)
KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")

CHECK_ORDER = ["cast", "mme", "chain", "dequant", "dequant_sram", "mme_sram", "chain_sram"]
TIME_ARMS = ["dequant", "dequant_sram", "chain", "chain_sram"]


def dpath(p):
    return p.replace("\\", "/")


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_list(tree, files):
    if not files:
        return ""
    out = []
    for rel in files:
        p = os.path.join(tree, rel)
        if not os.path.isfile(p):
            return "MISSING:" + rel
        out.append(md5_file(p))
    return " ".join(out)


def parse_kv_line(line):
    return {k: v for k, v in KV_RE.findall(line)}


def parse_record(path):
    d = {}
    if not path or not os.path.isfile(path):
        return d
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if "=" in line:
                k, v = line.split("=", 1)
                d[k] = v
    return d


def parse_raw(text):
    """Parse a raw probe log into a structure."""
    lines = text.splitlines()
    hdr = {}
    body = []
    summary_lines = []
    in_body = False
    in_summary = False
    end_line = None
    for line in lines:
        if line.startswith("--- BEGIN "):
            in_body = True
            continue
        if line.startswith("--- Summary ") or line.startswith("--- SUMMARY "):
            in_summary = True
            in_body = False
            summary_lines.append(line)
            continue
        if line.startswith("--- END ") and " rc=" in line:
            end_line = line
            summary_lines.append(line)
            if in_body:
                in_body = False
            continue
        if in_summary:
            summary_lines.append(line)
            continue
        if in_body:
            body.append(line)
        else:
            m = re.match(r"^([A-Za-z0-9_]+): (.*)$", line)
            if m and m.group(1) in (
                "kernel_dequant", "kernel_object", "kernel_object_md5",
                "expect_kernel_object_md5", "pinned_kernel_object_md5",
                "expect_verify", "expect_time_lines", "expect_sram_lines",
                "binary_md5", "luts_md5",
            ):
                hdr[m.group(1)] = m.group(2).strip()
    times = []
    verifies = []
    regime = []
    dq = []
    sram = []
    passline = []
    gate_line = []
    for line in body + summary_lines:
        m = TIME_RE.match(line)
        if m:
            times.append({
                "shape": f"{m.group(1)}x{m.group(2)}",
                "N": int(m.group(3)), "K": int(m.group(4)), "n_tok": int(m.group(5)),
                "arm": m.group(6), "median": float(m.group(7)), "min": float(m.group(8)),
                "max": float(m.group(9)), "runs": int(m.group(10)), "warmup": int(m.group(11)),
            })
            continue
        m = VER_RE.match(line)
        if m:
            fields = parse_kv_line(m.group(6))
            verifies.append({
                "shape": f"{m.group(1)}x{m.group(2)}", "N": int(m.group(1)), "K": int(m.group(2)),
                "n_tok": int(m.group(3)), "check": m.group(4), "result": m.group(5),
                "fields": fields, "line": line,
            })
            continue
        if line.startswith("[PROF REGIME]"):
            regime.append(parse_kv_line(line))
        elif line.startswith("[PROF DQ]"):
            dq.append(parse_kv_line(line))
        elif line.startswith("[PROF SRAM]"):
            sram.append(parse_kv_line(line))
        elif line.startswith("[PROF PASS]"):
            passline.append(line)
        elif line.startswith("  gate: "):
            gate_line.append(line.strip())
    dequant_md5 = None
    m = re.search(r"dequant_md5 actual=([0-9a-f]{32}) expect=([0-9a-f]{32}) match=([01])", text)
    if m:
        dequant_md5 = m.group(1), m.group(2), m.group(3)
    return {
        "hdr": hdr, "end": end_line, "times": times, "verifies": verifies,
        "regime": regime, "dq": dq, "sram": sram, "passline": passline,
        "gate_line": gate_line, "dequant_md5": dequant_md5,
        "raw_has_fail": bool(re.search(r"^\[PROF FAIL\]", text, re.M)),
        "raw_has_refuse": bool(re.search(r"\[PROF REFUSE\]", text)),
        "raw_has_mock": ("MOCK launcher" in text),
        "raw_fault": bool(FAULT_RE.search(text)),
    }


def gate_arm(arm, label, N, K, nt, mode, tag, raw_text, console_text,
             local_md5, local_luts, pin, runs, warmup):
    reasons = []
    if raw_text is None:
        return False, ["raw log missing"], None
    p = parse_raw(raw_text)
    if not p["end"] or p["end"] != f"--- END {arm} rc=0 ---":
        reasons.append("END line missing or rc!=0 (%r)" % (p["end"],))
    exp_ver = 7 if mode == "verify" else 0
    exp_pass_ver = 6 if mode == "verify" else 0
    vexp = "run" if mode == "verify" else "skip"
    nover = "0" if mode == "verify" else "1"
    exp_runs = 1 if mode == "verify" else runs
    exp_warm = 0 if mode == "verify" else warmup
    if f"[PROF PASS] cells=1 refused=0 verified={exp_pass_ver}" not in p["passline"]:
        reasons.append(f"[PROF PASS] cells=1 refused=0 verified={exp_pass_ver} missing")
    if p["raw_has_fail"]:
        reasons.append("[PROF FAIL] present")
    if p["raw_has_refuse"]:
        reasons.append("[PROF REFUSE] present")
    if p["raw_has_mock"] or (console_text and "MOCK launcher" in console_text):
        reasons.append("MOCK launcher present")
    if p["raw_fault"] or (console_text and FAULT_RE.search(console_text)):
        reasons.append("hard fault line present")
    if "gate: PASS" not in (p["gate_line"] or []):
        reasons.append("probe gate line is not PASS")
    h = p["hdr"]
    if h.get("kernel_dequant") != "dequant_q8_0_f16":
        reasons.append("header kernel_dequant != dequant_q8_0_f16")
    if h.get("kernel_object_md5") != pin:
        reasons.append("header kernel_object_md5 %r != pin %s" % (h.get("kernel_object_md5"), pin))
    if h.get("expect_kernel_object_md5") != pin:
        reasons.append("header expect_kernel_object_md5 != pin")
    if h.get("pinned_kernel_object_md5") != pin:
        reasons.append("header pinned_kernel_object_md5 != pin")
    if p["dequant_md5"] != (pin, pin, "1"):
        reasons.append("dequant_md5 line %r != (%s,%s,1)" % (p["dequant_md5"], pin, pin))
    toks = re.findall(r"[0-9a-f]{32}", h.get("binary_md5", ""))
    if " ".join(toks) != local_md5:
        reasons.append("binary_md5 mismatch local=%s log=%s" % (local_md5, " ".join(toks)))
    ltoks = re.findall(r"[0-9a-f]{32}", h.get("luts_md5", ""))
    if " ".join(ltoks) != local_luts:
        reasons.append("luts_md5 mismatch local=%s log=%s" % (local_luts, " ".join(ltoks)))
    # REGIME
    reg_ok = False
    for r in p["regime"]:
        if (r.get("carrier") == "scal-pass-in-pass-mme" and r.get("mme_in_pass_ready") == "1"
                and r.get("mme_buffers_fenced") == "1" and r.get("kernel_dequant") == "dequant_q8_0_f16"
                and r.get("runs") == str(exp_runs) and r.get("warmup") == str(exp_warm)
                and r.get("sweep") == "grid" and r.get("noverify") == nover):
            reg_ok = True
    if not reg_ok:
        reasons.append("PROF REGIME mismatch (want runs=%s warmup=%s grid noverify=%s)" % (exp_runs, exp_warm, nover))
    # DQ
    dq_ok = False
    for r in p["dq"]:
        if (r.get("kernel_dequant") == "dequant_q8_0_f16" and r.get("verify") == vexp
                and r.get("noverify") == nover and r.get("shape_match") == "1"
                and r.get("verify_ntoks") == "1"):
            dq_ok = True
    if not dq_ok:
        reasons.append("PROF DQ mismatch (want verify=%s noverify=%s shape_match=1 verify_ntoks=1)" % (vexp, nover))
    # counts
    ntime = len(p["times"])
    if ntime != 4:
        reasons.append(f"[PROF TIME] lines={ntime} (want 4)")
    for bad_prefix, want in (("[PROF MME]", 0), ("[PROF SUM]", 0), ("[PROF REFUSE]", 0)):
        n = sum(1 for l in raw_text.splitlines() if l.startswith(bad_prefix))
        if n != want:
            reasons.append(f"{bad_prefix} lines={n} (want {want})")
    res_bytes = N * K * 2
    nsram = sum(1 for r in p["sram"]
                if r.get("base", "").startswith("0x") and r.get("base") != "0x0"
                and r.get("reserved_bytes") == str(res_bytes))
    if nsram != 1:
        reasons.append(f"[PROF SRAM] lines with reserved_bytes={res_bytes}={nsram} (want 1)")
    if len(p["verifies"]) != exp_ver:
        reasons.append(f"[PROF VERIFY] lines={len(p['verifies'])} (want {exp_ver})")
    npvt = sum(1 for v in p["verifies"] if v["result"] == "PASS")
    if npvt != exp_ver:
        reasons.append(f"[PROF VERIFY] PASS={npvt} (want {exp_ver})")
    # time arms exact
    for ta in TIME_ARMS:
        c = sum(1 for t in p["times"]
                if (t["shape"] == f"{N}x{K}" and t["N"] == N and t["K"] == K and t["n_tok"] == nt
                    and t["arm"] == ta and t["runs"] == exp_runs and t["warmup"] == exp_warm))
        if c != 1:
            reasons.append(f"TIME line arm={ta} count={c} (want 1, runs={exp_runs} warmup={exp_warm})")
    if mode == "verify":
        cmp_toks = nt if nt <= 128 else 4
        cmp_cast = nt * K
        cmp_dq = N * K
        cmp_mc = cmp_toks * N
        vmap = {}
        for v in p["verifies"]:
            vmap.setdefault(v["check"], []).append(v)
        for chk in CHECK_ORDER:
            vs = vmap.get(chk, [])
            if len(vs) != 1:
                reasons.append(f"verify check {chk} count={len(vs)} (want 1)")
                continue
            v = vs[0]
            f = v["fields"]
            if v["result"] != "PASS":
                reasons.append(f"verify {chk} result={v['result']}")
            if v["shape"] != f"{N}x{K}" or v["n_tok"] != nt:
                reasons.append(f"verify {chk} shape/n_tok mismatch")
            try:
                if chk == "cast":
                    if int(f.get("compared", -1)) != cmp_cast or int(f.get("mismatches", -1)) != 0:
                        reasons.append(f"verify cast compared/mismatches {f.get('compared')}/{f.get('mismatches')}")
                elif chk in ("dequant", "dequant_sram"):
                    if int(f.get("compared", -1)) != cmp_dq or int(f.get("mismatches", -1)) != 0:
                        reasons.append(f"verify {chk} compared/mismatches {f.get('compared')}/{f.get('mismatches')}")
                    if chk == "dequant_sram" and int(f.get("hbm_mismatches", -1)) != 0:
                        reasons.append("verify dequant_sram hbm_mismatches!=0")
                else:
                    exp_tokens = f"{cmp_toks}/{nt}"
                    if int(f.get("compared", -1)) != cmp_mc or int(f.get("mismatches", -1)) != 0:
                        reasons.append(f"verify {chk} compared/mismatches {f.get('compared')}/{f.get('mismatches')}")
                    want_fields = {
                        "mme": [("nans", 0), ("sentinel_left", 0)],
                        "chain": [("outside_bad", 0), ("nans", 0)],
                        "mme_sram": [("hbm_bitdiff", 0), ("nans", 0), ("sentinel_left", 0)],
                        "chain_sram": [("outside_bad", 0), ("hbm_bitdiff", 0), ("nans", 0)],
                    }[chk]
                    for fk, fv in want_fields:
                        if int(f.get(fk, -1)) != fv:
                            reasons.append(f"verify {chk} {fk}={f.get(fk)}!=0")
                    if f.get("tokens") != exp_tokens:
                        reasons.append(f"verify {chk} tokens={f.get('tokens')} want {exp_tokens}")
            except ValueError:
                reasons.append(f"verify {chk} unparsable numeric field")
    return (len(reasons) == 0), reasons, p


def med_range(vals):
    if not vals:
        return None, None, None
    return statistics.median(vals), min(vals), max(vals)


def fmt_stat(vals):
    if not vals:
        return "n/a"
    m, lo, hi = med_range(vals)
    return f"{m:.3f} ({lo:.3f}-{hi:.3f})"


def pct(base, cand):
    if base is None or cand is None or base <= 0:
        return None
    return (cand - base) / base * 100.0


def pct_series(base_map, cand_map):
    """Paired per-pass percentages where both passes exist."""
    ps = sorted(set(base_map or {}) & set(cand_map or {}))
    out = []
    for p in ps:
        x = pct(base_map[p], cand_map[p])
        if x is not None:
            out.append(x)
    return out


def fmt_pct_series(xs):
    if not xs:
        return "n/a"
    m = statistics.median(xs)
    return f"{m:+.2f}% ({min(xs):+.2f}..{max(xs):+.2f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--rev-u2", required=True)
    ap.add_argument("--rev-un8", required=True)
    ap.add_argument("--tree-u2", required=True)
    ap.add_argument("--tree-un8", required=True)
    ap.add_argument("--pin-u2", required=True)
    ap.add_argument("--pin-un8", required=True)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--md5-files", default="")
    ap.add_argument("--lut-files", default="")
    ap.add_argument("--plan", nargs="+", required=True)
    args = ap.parse_args()

    out_root = args.out_root
    md5_files = args.md5_files.split()
    lut_files = args.lut_files.split()
    local = {
        "u2": (md5_list(args.tree_u2, md5_files), md5_list(args.tree_u2, lut_files), args.pin_u2),
        "un8": (md5_list(args.tree_un8, md5_files), md5_list(args.tree_un8, lut_files), args.pin_un8),
    }
    rev = {"u2": args.rev_u2, "un8": args.rev_un8}

    arms = []
    for pe in args.plan:
        label, n, k, nt, mode, tag = pe.split(":")
        n, k, nt = int(n), int(k), int(nt)
        arm = f"{label}_{n}x{k}_nt{nt}_{mode}_{tag}"
        raw = os.path.join(out_root, label, f"{arm}.{rev[label]}.log")
        clog = os.path.join(out_root, label, f"console_{arm}.{rev[label]}.log")
        recp = os.path.join(out_root, label, f"record_{arm}.txt")
        arms.append({
            "label": label, "N": n, "K": k, "n_tok": nt, "mode": mode, "tag": tag,
            "arm": arm, "raw": raw, "clog": clog, "recp": recp,
        })

    out = []
    A = out.append
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    A(f"=== h1477chain summary {now} ===")
    A(f"out_root={dpath(out_root)}")
    A(f"u2 tree={args.tree_u2} rev={args.rev_u2} pin={args.pin_u2}")
    A(f"un8 tree={args.tree_un8} rev={args.rev_un8} pin={args.pin_un8}")
    A(f"host code shared: gaudi-bringup and libggml-gaudi.so are byte-identical between the trees (only kernels/dequant_q8_0_f16_gaudi2.o differs)")
    A(f"plan: {len(arms)} arms; initial verify v0 (n_tok=2) -> timed passes p1,p2,p3 interleaved u2/un8/un8/u2/u2/un8, N=2048,4096, n_tok=2,32,128,512 -> final verify v512 (n_tok=512)")
    A(f"timed: runs={args.runs} warmup={args.warmup}, GAUDI_PROF_NOVERIFY=1; verify: runs=1 warmup=0, 7 [PROF VERIFY] checks; arms=dequant,dequant_sram,chain,chain_sram per process")
    A(f"SRAM strip N*K*2: N=2048 20 MiB, N=4096 40 MiB; N=17408 never used")
    A("")

    # ---------------- gates ----------------
    gate_pass = 0
    gate_fail = 0
    not_run = 0
    failed_arms = []
    found = {}
    resets_rows = []
    faults_total = 0
    obj_ok_count = 0
    obj_bad = []
    for a in arms:
        raw_text = None
        if os.path.isfile(a["raw"]):
            with open(a["raw"], "r", encoding="utf-8", errors="replace") as fh:
                raw_text = fh.read()
        clog_text = None
        if os.path.isfile(a["clog"]):
            with open(a["clog"], "r", encoding="utf-8", errors="replace") as fh:
                clog_text = fh.read()
        rec = parse_record(a["recp"])
        a["rec"] = rec
        if raw_text is None:
            not_run += 1
            a["gate"] = None
            a["reasons"] = ["raw log missing (not run)"]
            a["parsed"] = None
            continue
        ok, reasons, parsed = gate_arm(
            a["arm"], a["label"], a["N"], a["K"], a["n_tok"], a["mode"], a["tag"],
            raw_text, clog_text, local[a["label"]][0], local[a["label"]][1],
            local[a["label"]][2], args.runs, args.warmup)
        a["gate"] = ok
        a["reasons"] = reasons
        a["parsed"] = parsed
        found[a["arm"]] = a
        if ok:
            gate_pass += 1
        else:
            gate_fail += 1
            failed_arms.append((a["arm"], reasons))
        h = parsed["hdr"]
        kmd = h.get("kernel_object_md5", "")
        if kmd == local[a["label"]][2]:
            obj_ok_count += 1
        else:
            obj_bad.append((a["arm"], kmd, local[a["label"]][2]))
        faults_total += int(rec.get("fault_lines", "0") or 0)
        if parsed["raw_fault"]:
            faults_total += 1
        resets_rows.append((a["arm"], a["label"], rec.get("resets_before", ""), rec.get("resets_after", "")))

    A("== GATES ==")
    A(f"arms in plan={len(arms)} raw logs found={len(arms) - not_run} not_run={not_run} gate PASS={gate_pass} gate FAIL={gate_fail}")
    if failed_arms:
        for arm, rs in failed_arms:
            A(f"  FAIL {arm}: {'; '.join(rs)}")
    elif gate_pass == 0:
        A(f"  no arms run yet (not_run={not_run})")
    else:
        A("  all found arms PASS; 0 FAIL")
    A(f"per-arm object md5 gate: {obj_ok_count}/{len(arms) - not_run} found arms header kernel_object_md5 == tree pin"
      + (" (100% PASS)" if obj_ok_count == len(arms) - not_run and not obj_bad else " !! MISMATCH"))
    for arm, got, want in obj_bad:
        A(f"  OBJ MISMATCH {arm}: log={got} pin={want}")
    A(f"faults: raw/record fault lines total={faults_total}")
    # resets
    rb = [r for _, _, r, _ in resets_rows if r]
    ra = [r for _, _, _, r in resets_rows if r]
    anomalies = []
    baseline = rb[0] if rb else None
    for arm, lab, r0, r1 in resets_rows:
        if not r0 or not r1 or r0 != r1 or (baseline is not None and (r0 != baseline or r1 != baseline)):
            anomalies.append(f"{arm}({r0 or '?'}->{r1 or '?'})")
    A(f"RESETS first_before={rb[0] if rb else '?'} last_after={ra[-1] if ra else '?'} baseline={baseline or '?'} anomalies={' '.join(anomalies) if anomalies else 'none'}")

    # lock / preflight evidence from launch.log
    launch_log = os.path.join(out_root, "launch.log")
    if os.path.isfile(launch_log):
        with open(launch_log, "r", encoding="utf-8", errors="replace") as fh:
            ll = [l.rstrip("\r\n") for l in fh]
        pre = [l for l in ll if "PREFLIGHT OK" in l or "LOCAL_TREES_OK" in l or "LOCAL_HOST_MD5" in l]
        lock_lines = [l for l in ll if "LOCK_STATE" in l]
        done_lines = [l for l in ll if "PLAN_DONE" in l or "PLAN_STOP" in l]
        A("launch.log evidence:")
        for l in pre[-6:]:
            A("  " + l)
        for l in lock_lines[-2:]:
            A("  " + l)
        for l in done_lines[-2:]:
            A("  " + l)
    A("")

    # verify table
    A("== VERIFY CELLS ==")
    hdr_v = ["label", "shape", "n_tok", "tag"] + CHECK_ORDER + ["deq(mism/neg0)", "deq_sram(mism/hbm)", "mme_sram(mism/hbmbit)", "chain_sram(mism/out/hbmbit)"]
    widths = [5, 10, 6, 5, 5, 5, 5, 7, 12, 8, 8, 15, 17, 20, 24]
    def rowfmt(cells):
        return "  " + " | ".join(str(c).ljust(w) for c, w in zip(cells, widths))
    A(rowfmt(hdr_v))
    verify_arms = [a for a in arms if a["mode"] == "verify"]
    for a in verify_arms:
        if a["arm"] not in found:
            A(rowfmt([a["label"], f"{a['N']}x{a['K']}", a["n_tok"], a["tag"]] + ["NOT RUN"] * (len(hdr_v) - 4)))
            continue
        p = a["parsed"]
        vmap = {}
        for v in p["verifies"]:
            vmap.setdefault(v["check"], []).append(v)
        results = []
        for chk in CHECK_ORDER:
            vs = vmap.get(chk, [])
            results.append(vs[0]["result"] if vs else "MISSING")
        f = {chk: (vmap[chk][0]["fields"] if vmap.get(chk) else {}) for chk in CHECK_ORDER}
        deq = f["dequant"]; dqs = f["dequant_sram"]; ms = f["mme_sram"]; cs = f["chain_sram"]
        A(rowfmt([a["label"], f"{a['N']}x{a['K']}", a["n_tok"], a["tag"]] + results + [
            f"{deq.get('mismatches','?')}/{deq.get('negzero_to_poszero','?')}",
            f"{dqs.get('mismatches','?')}/{dqs.get('hbm_mismatches','?')}",
            f"{ms.get('mismatches','?')}/{ms.get('hbm_bitdiff','?')}",
            f"{cs.get('mismatches','?')}/{cs.get('outside_bad','?')}/{cs.get('hbm_bitdiff','?')}",
        ]))
    A("  (deq = check=dequant mismatches/negzero_to_poszero; deq_sram = check=dequant_sram mismatches/hbm_mismatches; mme_sram = check=mme_sram mismatches/hbm_bitdiff; chain_sram = check=chain_sram mismatches/outside_bad/hbm_bitdiff)")
    A("")

    # ---------------- timing tables ----------------
    timed = {}
    for a in arms:
        if a["mode"] != "timed" or a["arm"] not in found:
            continue
        p = a["parsed"]
        for t in p["times"]:
            timed[(a["label"], a["N"], a["n_tok"], t["arm"], a["tag"])] = t
    cells = sorted({(N, nt) for (_, N, nt, _, _) in timed}, key=lambda x: (x[0], x[1]))
    col_map = {
        "u2_dequant_hbm": ("u2", "dequant"),
        "u2_dequant_sram": ("u2", "dequant_sram"),
        "u8_dequant_hbm": ("un8", "dequant"),
        "u8_dequant_sram": ("un8", "dequant_sram"),
        "u2_chain_hbm": ("u2", "chain"),
        "u8_chain_hbm": ("un8", "chain"),
        "u2_chain_sram": ("u2", "chain_sram"),
        "u8_chain_sram": ("un8", "chain_sram"),
    }
    cols = list(col_map.keys())

    def series(col, N, nt):
        lab, arm = col_map[col]
        d = {}
        for p in ("p1", "p2", "p3"):
            t = timed.get((lab, N, nt, arm, p))
            if t is not None:
                d[p] = t["median"]
        return d

    A("== TIMING == (us/run; each cell shows median across the 3 passes' medians (min-max of the 3 pass medians))")
    A("-- table 1: chain arms (primary) --")
    A("  N    | n_tok | u2_chain_hbm (r2)      | u8_chain_hbm (un8)     | u2_chain_sram (r2)     | u8_chain_sram (un8)")
    for (N, nt) in cells:
        vals = [fmt_stat(list(series(c, N, nt).values())) for c in ("u2_chain_hbm", "u8_chain_hbm", "u2_chain_sram", "u8_chain_sram")]
        A(f"  {N:<4} | {nt:<5} | " + " | ".join(v.ljust(23) for v in vals))
    A("")
    A("-- table 2: dequant-only arms (context) --")
    A("  N    | n_tok | u2_dequant_hbm (r2)    | u2_dequant_sram (r2)   | u8_dequant_hbm (un8)   | u8_dequant_sram (un8)")
    for (N, nt) in cells:
        vals = [fmt_stat(list(series(c, N, nt).values())) for c in ("u2_dequant_hbm", "u2_dequant_sram", "u8_dequant_hbm", "u8_dequant_sram")]
        A(f"  {N:<4} | {nt:<5} | " + " | ".join(v.ljust(23) for v in vals))
    A("")

    A("-- table 3: candidate vs shipped, (u8_chain_sram - u2_chain_hbm)/u2_chain_hbm --")
    A("  (improvement % positive = candidate faster; formula % negative = faster; pass range = paired per-pass improvement)")
    A("  N    | n_tok | u2_chain_hbm | u8_chain_sram | delta_us | formula_pct | improve_pct | pass_range_improve | >=10% | >=15%")
    for (N, nt) in cells:
        b = series("u2_chain_hbm", N, nt)
        c = series("u8_chain_sram", N, nt)
        bmed = med_range(list(b.values()))[0]
        cmed = med_range(list(c.values()))[0]
        if bmed is None or cmed is None:
            A(f"  {N:<4} | {nt:<5} | n/a")
            continue
        d = cmed - bmed
        fp = pct(bmed, cmed)
        imp = -fp if fp is not None else None
        pcts = [-x for x in pct_series(b, c)]
        A(f"  {N:<4} | {nt:<5} | {bmed:>12.3f} | {cmed:>13.3f} | {d:+8.3f} | {fp:+10.2f}% | {imp:+10.2f}% | {fmt_pct_series(pcts):<18} | "
          f"{'YES' if imp is not None and imp >= 10.0 - 1e-9 else 'NO ':<5} | {'YES' if imp is not None and imp >= 15.0 - 1e-9 else 'NO'}")
    A("")

    A("-- table 4: SRAM effect alone on chain, (chain_sram - chain)/chain --")
    A("  N    | n_tok | body | chain_us | chain_sram_us | improve_pct | pass_range_improve")
    for (N, nt) in cells:
        for body, c_hbm, c_sram in (("u2", "u2_chain_hbm", "u2_chain_sram"), ("un8", "u8_chain_hbm", "u8_chain_sram")):
            b = series(c_hbm, N, nt); c = series(c_sram, N, nt)
            bmed = med_range(list(b.values()))[0]; cmed = med_range(list(c.values()))[0]
            if bmed is None or cmed is None:
                continue
            imp = -pct(bmed, cmed)
            pcts = [-x for x in pct_series(b, c)]
            A(f"  {N:<4} | {nt:<5} | {body:<4} | {bmed:>8.3f} | {cmed:>13.3f} | {imp:+10.2f}% | {fmt_pct_series(pcts)}")
    A("")

    A("-- table 5: unroll-8 effect alone on chain, (un8 - u2)/u2 --")
    A("  N    | n_tok | target | u2_us | un8_us | improve_pct | pass_range_improve")
    for (N, nt) in cells:
        for tgt, c_u2, c_u8 in (("hbm", "u2_chain_hbm", "u8_chain_hbm"), ("sram", "u2_chain_sram", "u8_chain_sram")):
            b = series(c_u2, N, nt); c = series(c_u8, N, nt)
            bmed = med_range(list(b.values()))[0]; cmed = med_range(list(c.values()))[0]
            if bmed is None or cmed is None:
                continue
            imp = -pct(bmed, cmed)
            pcts = [-x for x in pct_series(b, c)]
            A(f"  {N:<4} | {nt:<5} | {tgt:<6} | {bmed:>7.3f} | {cmed:>7.3f} | {imp:+10.2f}% | {fmt_pct_series(pcts)}")
    A("")

    A("-- table 6: dequant-only effects and chain residual / additivity --")
    A("  N    | n_tok | u2_deq_hbm | u2_deq_sram | u8_deq_hbm | u8_deq_sram | unroll_deq_hbm_imp | unroll_deq_sram_imp | sram_deq_u2_imp | sram_deq_u8_imp | chain_hbm-deq_u2 | chain_sram-deq_u2 | step_sum_imp | candidate_imp | diff_pp")
    for (N, nt) in cells:
        d = {c: med_range(list(series(c, N, nt).values()))[0] for c in
             ("u2_dequant_hbm", "u2_dequant_sram", "u8_dequant_hbm", "u8_dequant_sram",
              "u2_chain_hbm", "u8_chain_hbm", "u2_chain_sram", "u8_chain_sram")}
        if any(d[c] is None for c in d):
            continue
        def imp(base, cand):
            x = pct(base, cand)
            return -x if x is not None else float("nan")
        udh = imp(d["u2_dequant_hbm"], d["u8_dequant_hbm"])
        uds = imp(d["u2_dequant_sram"], d["u8_dequant_sram"])
        sdu2 = imp(d["u2_dequant_hbm"], d["u2_dequant_sram"])
        sdu8 = imp(d["u8_dequant_hbm"], d["u8_dequant_sram"])
        ovh_h = d["u2_chain_hbm"] - d["u2_dequant_hbm"]
        ovh_s = d["u2_chain_sram"] - d["u2_dequant_sram"]
        unroll_chain_hbm = imp(d["u2_chain_hbm"], d["u8_chain_hbm"])
        sram_chain_u2 = imp(d["u2_chain_hbm"], d["u2_chain_sram"])
        step_sum = unroll_chain_hbm + sram_chain_u2
        cand = imp(d["u2_chain_hbm"], d["u8_chain_sram"])
        A(f"  {N:<4} | {nt:<5} | {d['u2_dequant_hbm']:>10.3f} | {d['u2_dequant_sram']:>11.3f} | {d['u8_dequant_hbm']:>10.3f} | {d['u8_dequant_sram']:>11.3f} | "
          f"{udh:+8.2f}%          | {uds:+8.2f}%           | {sdu2:+7.2f}%        | {sdu8:+7.2f}%        | {ovh_h:+8.3f}        | {ovh_s:+9.3f}        | "
          f"{step_sum:+7.2f}%     | {cand:+7.2f}%      | {cand - step_sum:+6.2f}")
    A("  (chain_hbm-deq_u2 = u2_chain_hbm - u2_dequant_hbm; chain_sram-deq_u2 = u2_chain_sram - u2_dequant_sram: residual carries cast pass+signal, MME, widen fence, store, flush)")
    A("  (step_sum_imp = unroll_chain_hbm_imp + sram_chain_u2_imp; diff_pp = candidate_imp - step_sum_imp)")
    A("")

    A("-- table 7: per-pass timed medians (raw per-process medians; min/max within process) --")
    A("  N    | n_tok | pass | column              | median   | min      | max      | runs | warmup")
    for (N, nt) in cells:
        for p in ("p1", "p2", "p3"):
            for col in cols:
                lab, arm = col_map[col]
                t = timed.get((lab, N, nt, arm, p))
                if t is None:
                    continue
                A(f"  {N:<4} | {nt:<5} | {p:<4} | {col:<19} | {t['median']:>8.3f} | {t['min']:>8.3f} | {t['max']:>8.3f} | {t['runs']:<4} | {t['warmup']}")
    A("")

    A("-- per-arm gate/object/reset table --")
    A("  arm                              | label | N    | n_tok | mode   | tag  | gate | obj_md5_log                      | resets    | raw_log")
    for a in arms:
        if a["arm"] not in found:
            A(f"  {a['arm']:<32} | {a['label']:<5} | {a['N']:<4} | {a['n_tok']:<5} | {a['mode']:<6} | {a['tag']:<4} | NOT RUN | -                                | -         | {dpath(a['raw'])}")
            continue
        kmd = a["parsed"]["hdr"].get("kernel_object_md5", "")
        resets = f"{a['rec'].get('resets_before','?')}->{a['rec'].get('resets_after','?')}"
        A(f"  {a['arm']:<32} | {a['label']:<5} | {a['N']:<4} | {a['n_tok']:<5} | {a['mode']:<6} | {a['tag']:<4} | {'PASS' if a['gate'] else 'FAIL'} | {kmd:<32} | {resets:<9} | {dpath(a['raw'])}")
    A("")
    A(f"raw logs: {dpath(out_root)}/u2/ and {dpath(out_root)}/un8/ (console_*.log beside each raw); records beside them")
    A(f"summary written: {dpath(os.path.join(out_root, 'summary.txt'))}")

    text = "\n".join(out) + "\n"
    sys.stdout.write(text)
    return 0 if gate_fail == 0 and not obj_bad else 1


if __name__ == "__main__":
    sys.exit(main())
