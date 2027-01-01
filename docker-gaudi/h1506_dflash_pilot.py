#!/usr/bin/env python3
"""h1506/h1507 DFlash2 pilot HTTP client, parser and verdict engine.

Python 3 standard library ONLY (urllib.request, json, hashlib, argparse, time,
statistics, math, socket, re, os, sys, tempfile, threading, http.server).

This script NEVER signals any process: the bash wrapper (dflash_pilot.sh) owns
process lifecycle (start / health / teardown).  The runner returns special exit
codes so the wrapper can apply the teardown policy:
    0  every prompt returned a valid 200 response and timings
    3  HTTP timeout (client gave up after --http-timeout; wrapper prints
       HTTP_TIMEOUT_HOLD, runs the grace check and only then sends SIGTERM)
    4  any other failure (connection refused, HTTP error, bad JSON, bad
       timings, empty text ...); the server is idle, wrapper may TERM at once
    5  prompt-set validation failure (duplicates / too few)

Subcommands:
    run       send the fixed prompt set to a running llama-server, save raw
              responses + timings + /metrics deltas + per-arm summary
    smoke     one health / models / short-chat probe against a running server
    verdict   combine arm summaries + server logs -> PROBE1_* / PROBE2_* lines
    --self-test  built-in parser / decision-matrix self-tests (>= 12 cases)

Source anchors spoken by this client (dev 88fbf15234):
  * timings JSON: tools/server/server-common.cpp:156-169
    (predicted_n, predicted_ms, predicted_per_second, draft_n, draft_n_accepted)
  * server log "draft acceptance = ... mean len = ...":
    tools/server/server-context.cpp:934-936
  * /metrics counters spec_decode_num_{draft,accepted,drafts}_total:
    tools/server/server-task.cpp:1580-1591; prefix rendered as "llamacpp:"
    (server-task.cpp:1658-1660), parsed here by SUFFIX so a prefix change
    ("llama:" / "llamacpp:") does not break the parser.
  * /health, /v1/models, /v1/chat/completions, /metrics routes:
    tools/server/server.cpp:201-212; health handler server-context.cpp:6237.
"""

import argparse
import hashlib
import http.server
import json
import math
import os
import re
import socket
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------
# Fixed prompt set (>= 16; deterministic; greedy / temperature 0 at runtime).
# Order and text are part of the apparatus: never edit between arms.
# ---------------------------------------------------------------------------
FIXED_PROMPTS = [
    "What is the capital of France?",
    "Write a Python function that returns the sum of two integers.",
    "Explain in one sentence what a hash table is.",
    "Convert 25 degrees Celsius to Fahrenheit.",
    "List three prime numbers greater than 10.",
    "What does HTTP status code 404 mean?",
    "Write a bash one-liner to count lines in a file named data.txt.",
    "Name the largest planet in the Solar System.",
    "Explain what a binary search tree is in one sentence.",
    "Give the output of 7 * 8.",
    "Write a SQL query that selects all rows from a table named users.",
    "What is the boiling point of water at sea level in Celsius?",
    "Explain what a compiler does.",
    "Write a C function that swaps two integers using pointers.",
    "What is the chemical symbol for gold?",
    "Summarize the plot of Romeo and Juliet in one sentence.",
    "What is 1024 divided by 16?",
    "Explain the difference between TCP and UDP in one sentence.",
]
MIN_PROMPTS = 16
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()

# Chat request defaults (temperature 0 = greedy; same for every arm).
DEFAULT_MAX_TOKENS = 32
DEFAULT_HTTP_TIMEOUT = 600.0
REQUEST_SEED = 1234

# Prometheus counter suffixes (suffix-matched; prefix-agnostic).
METRIC_SUFFIXES = {
    "draft_tokens": "spec_decode_num_draft_tokens_total",
    "accepted": "spec_decode_num_accepted_tokens_total",
    "drafts": "spec_decode_num_drafts_total",
}

# "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f"
DRAFT_ACCEPTANCE_RE = re.compile(
    r"draft acceptance\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*"
    r"\(\s*(\d+)\s+accepted\s*/\s*(\d+)\s+generated\)\s*,\s*"
    r"mean len\s*=\s*([0-9]+(?:\.[0-9]+)?)"
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def sha256_text(text):
    """sha256 of the exact UTF-8 bytes of a string."""
    if not isinstance(text, str):
        raise ValueError("sha256_text expects str")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_non_empty(text):
    """Return (ok, reason, sha256).  Whitespace-only is empty."""
    if not isinstance(text, str):
        return False, "TEXT_NOT_STR", None
    sha = sha256_text(text)
    if not text.strip():
        return False, "EMPTY_TEXT", sha
    if sha == EMPTY_SHA256:
        return False, "EMPTY_TEXT", sha
    return True, None, sha


def validate_prompt_set(prompts):
    """Return (ok, reason).  Enforces >= MIN_PROMPTS, non-empty, no duplicates."""
    if not isinstance(prompts, list) or len(prompts) < MIN_PROMPTS:
        return False, "TOO_FEW_PROMPTS:%d<%d" % (
            len(prompts) if isinstance(prompts, list) else -1, MIN_PROMPTS)
    seen = set()
    seen_sha = set()
    for i, p in enumerate(prompts):
        if not isinstance(p, str) or not p.strip():
            return False, "EMPTY_PROMPT:%d" % i
        s = sha256_text(p)
        if p in seen or s in seen_sha:
            return False, "DUPLICATE_PROMPT:%d" % i
        seen.add(p)
        seen_sha.add(s)
    return True, None


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


# ---------------------------------------------------------------------------
# /metrics parsing
# ---------------------------------------------------------------------------
def parse_metrics(text):
    """Parse Prometheus text; return (dict, bad_lines).

    Only the three speculative-decode counters are extracted, by SUFFIX match
    on the metric name before any '{' label set.  Any prefix ("llamacpp:",
    "llama:", "") matches.
    """
    out = {}
    bad = []
    if not isinstance(text, str):
        return out, ["METRICS_NOT_TEXT"]
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name_part = parts[0]
        value_str = parts[1]
        metric_name = name_part.split("{", 1)[0]
        for key, suffix in METRIC_SUFFIXES.items():
            if metric_name.endswith(suffix):
                try:
                    val = float(value_str)
                except (TypeError, ValueError):
                    bad.append(line)
                    continue
                if not math.isfinite(val) or val < 0:
                    bad.append(line)
                    continue
                out[key] = val
                break
    return out, bad


def compute_metrics_delta(before, after):
    """Return (delta_dict, error_str_or_None) for the three spec counters."""
    if before is None or after is None:
        return None, "METRICS_UNAVAILABLE"
    missing = []
    for key in METRIC_SUFFIXES:
        if key not in before:
            missing.append("before:" + key)
        if key not in after:
            missing.append("after:" + key)
    if missing:
        return None, "METRICS_MISSING:" + ",".join(missing)
    delta = {}
    for key in METRIC_SUFFIXES:
        d = after[key] - before[key]
        if d < -1e-9:
            return None, "METRICS_DECREASED:%s:%g->%g" % (key, before[key], after[key])
        delta[key] = 0.0 if d < 0 else d
    return delta, None


# ---------------------------------------------------------------------------
# Server-log "draft acceptance" parsing
# ---------------------------------------------------------------------------
def parse_draft_acceptance_log(log_text):
    """Return (entries, invalid_count).

    Each entry: {"ratio", "accepted", "generated", "mean_len"}.
    A line containing "draft acceptance" that does not parse to physically
    possible values counts as invalid.
    """
    entries = []
    invalid = 0
    if not isinstance(log_text, str):
        return entries, invalid
    for line in log_text.splitlines():
        if "draft acceptance" not in line:
            continue
        m = DRAFT_ACCEPTANCE_RE.search(line)
        if not m:
            invalid += 1
            continue
        ratio = float(m.group(1))
        accepted = int(m.group(2))
        generated = int(m.group(3))
        mean_len = float(m.group(4))
        ok = True
        if generated <= 0 or accepted > generated or accepted < 0:
            ok = False
        if ratio < 0.0 or ratio > 1.0:
            ok = False
        if generated > 0 and abs(ratio - (accepted / generated)) > 0.001:
            ok = False
        if mean_len < 1.0:
            ok = False
        # mean len = 1 + accepted/drafts <= 1 + accepted (drafts >= 1)
        if mean_len > 1.0 + max(1, accepted) + 0.01:
            ok = False
        if not ok:
            invalid += 1
            continue
        entries.append({
            "ratio": ratio,
            "accepted": accepted,
            "generated": generated,
            "mean_len": mean_len,
        })
    return entries, invalid


# ---------------------------------------------------------------------------
# Response / timing validation
# ---------------------------------------------------------------------------
def extract_chat_text(resp):
    """Return (info_dict, error_or_None) from a chat-completions JSON dict."""
    if not isinstance(resp, dict):
        return None, "BAD_JSON"
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        return None, "NO_CHOICES"
    ch = choices[0]
    if not isinstance(ch, dict):
        return None, "BAD_CHOICE"
    msg = ch.get("message")
    if not isinstance(msg, dict):
        return None, "NO_CONTENT"
    c = msg.get("content")
    r = msg.get("reasoning_content")
    if (c is not None and not isinstance(c, str)) or (r is not None and not isinstance(r, str)):
        return None, "NO_CONTENT"
    # Muse-Glimmer is a reasoning model: tokens first fill reasoning_content
    # before content; concatenate in emission order for non-empty/text gates.
    content = (r if isinstance(r, str) else "") + (c if isinstance(c, str) else "")
    ok, reason, sha = text_non_empty(content)
    if not ok:
        return None, reason
    return {
        "text": content,
        "content": c if isinstance(c, str) else "",
        "reasoning_content": r if isinstance(r, str) else "",
        "sha256": sha,
        "len": len(content),
        "finish_reason": ch.get("finish_reason"),
    }, None


def validate_timings(timings, expect_spec):
    """Return (info_dict, errors list).

    Spec arm gate: every response must carry timings with predicted_n > 0,
    predicted_per_second > 0, draft_n > 0 and draft_n_accepted > 0 (with
    accepted <= draft_n).  draft_n == 0 or accepted == 0 is a FAIL.
    Control arm: predicted fields required; draft fields absent or zero.
    """
    errs = []
    info = {}
    if timings is None:
        return info, ["MISSING_TIMINGS"]
    if not isinstance(timings, dict):
        return info, ["TIMINGS_NOT_OBJECT"]

    for k in ("predicted_n", "predicted_ms", "predicted_per_second"):
        if k not in timings:
            errs.append("MISSING_TIMING:" + k)
    if errs:
        return info, errs

    pn = timings["predicted_n"]
    pms = timings["predicted_ms"]
    tps = timings["predicted_per_second"]
    if not _is_num(pn) or not float(pn).is_integer():
        errs.append("BAD_TIMING:predicted_n")
    elif pn <= 0:
        errs.append("PREDICTED_N_ZERO")
    if not _is_num(pms) or pms < 0:
        errs.append("BAD_TIMING:predicted_ms")
    if not _is_num(tps):
        errs.append("BAD_TIMING:predicted_per_second")
    elif tps <= 0:
        errs.append("PREDICTED_TPS_NONPOSITIVE")
    if not errs:
        info["predicted_n"] = int(pn)
        info["predicted_ms"] = float(pms)
        info["predicted_per_second"] = float(tps)

    dn = timings.get("draft_n")
    da = timings.get("draft_n_accepted")
    if expect_spec:
        if dn is None:
            errs.append("MISSING_DRAFT_N")
        elif not _is_num(dn) or not float(dn).is_integer():
            errs.append("BAD_DRAFT_N")
        elif dn < 0:
            errs.append("NEG_DRAFT_N")
        elif dn == 0:
            errs.append("DRAFT_N_ZERO")
        if da is None:
            errs.append("MISSING_DRAFT_N_ACCEPTED")
        elif not _is_num(da) or not float(da).is_integer():
            errs.append("BAD_DRAFT_N_ACCEPTED")
        elif da < 0:
            errs.append("NEG_DRAFT_N_ACCEPTED")
        if not errs:
            if da > dn:
                errs.append("ACCEPTED_GT_DRAFT")
            elif da == 0:
                errs.append("DRAFT_N_ACCEPTED_ZERO")
        if not errs:
            info["draft_n"] = int(dn)
            info["draft_n_accepted"] = int(da)
    else:
        if dn is not None:
            if not _is_num(dn) or not float(dn).is_integer() or dn < 0:
                errs.append("BAD_DRAFT_N")
            elif dn != 0:
                errs.append("CONTROL_HAS_DRAFT_N")
        if da is not None:
            if not _is_num(da) or not float(da).is_integer() or da < 0:
                errs.append("BAD_DRAFT_N_ACCEPTED")
            elif da != 0:
                errs.append("CONTROL_HAS_DRAFT_N_ACCEPTED")
        if not errs:
            info["draft_n"] = 0 if dn is None else int(dn)
            info["draft_n_accepted"] = 0 if da is None else int(da)
    return info, errs


# ---------------------------------------------------------------------------
# Per-arm evaluation
# ---------------------------------------------------------------------------
def evaluate_arm(label, expect_spec, nmax, records, metrics_before, metrics_after,
                 metrics_scrape_error=None):
    """Build the serialisable arm summary from per-prompt records.

    records: list of {prompt_idx, prompt, prompt_sha, http_rc, response(dict|None), error}
    """
    rows = []
    errs = []
    tps_list = []
    total_pred_n = 0
    total_pred_ms = 0.0
    total_draft_n = 0
    total_draft_acc = 0
    for rec in records:
        r_errs = []
        if rec.get("error"):
            r_errs.append(str(rec["error"]))
        resp = rec.get("response")
        text_info = None
        timings_info = {}
        if resp is None:
            if not r_errs:
                r_errs.append("NO_RESPONSE")
        else:
            text_info, t_err = extract_chat_text(resp)
            if t_err:
                r_errs.append(t_err)
            timings = resp.get("timings") if isinstance(resp, dict) else None
            timings_info, t_errs = validate_timings(timings, expect_spec)
            r_errs.extend(t_errs)
        row = {
            "prompt_idx": rec.get("prompt_idx"),
            "prompt": rec.get("prompt"),
            "prompt_sha": rec.get("prompt_sha"),
            "http_rc": rec.get("http_rc"),
            "errors": r_errs,
            "text_sha256": text_info["sha256"] if text_info else None,
            "text_len": text_info["len"] if text_info else None,
            "non_empty": text_info is not None,
            "finish_reason": text_info["finish_reason"] if text_info else None,
            "predicted_n": timings_info.get("predicted_n"),
            "predicted_ms": timings_info.get("predicted_ms"),
            "predicted_per_second": timings_info.get("predicted_per_second"),
            "draft_n": timings_info.get("draft_n"),
            "draft_n_accepted": timings_info.get("draft_n_accepted"),
        }
        rows.append(row)
        if r_errs:
            errs.extend(r_errs)
        else:
            tps_list.append(row["predicted_per_second"])
            total_pred_n += row["predicted_n"]
            total_pred_ms += row["predicted_ms"]
            total_draft_n += row["draft_n"] or 0
            total_draft_acc += row["draft_n_accepted"] or 0

    delta, m_err = compute_metrics_delta(metrics_before, metrics_after)
    if metrics_scrape_error:
        m_err = metrics_scrape_error

    valid = len(records) > 0 and not errs
    summary = {
        "label": label,
        "expect_spec": bool(expect_spec),
        "nmax": nmax,
        "n_prompts": len(records),
        "records": rows,
        "errors": errs,
        "valid": valid,
        "median_tps": statistics.median(tps_list) if tps_list else None,
        "mean_tps": statistics.mean(tps_list) if tps_list else None,
        "total_predicted_n": total_pred_n,
        "total_predicted_ms": total_pred_ms,
        "total_draft_n": total_draft_n,
        "total_draft_n_accepted": total_draft_acc,
        "acceptance": (total_draft_acc / total_draft_n) if total_draft_n > 0 else None,
        "metrics_ok": delta is not None,
        "metrics_error": m_err,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "metrics_delta": delta,
        "mean_accepted_per_block": None,
        "mean_len": None,
    }
    if delta is not None and delta.get("drafts", 0) > 0:
        summary["mean_accepted_per_block"] = delta["accepted"] / delta["drafts"]
        summary["mean_len"] = 1.0 + delta["accepted"] / delta["drafts"]
    return summary


def compare_texts(control_summary, spec_summary):
    """Compare greedy text sha between two arms, paired by prompt_idx."""
    spec_by_idx = {r["prompt_idx"]: r for r in spec_summary["records"]}
    matched = 0
    mismatches = []
    total = len(control_summary["records"])
    for cr in control_summary["records"]:
        sr = spec_by_idx.get(cr["prompt_idx"])
        if (cr.get("non_empty") and sr is not None and sr.get("non_empty")
                and cr.get("text_sha256") and cr.get("text_sha256") == sr.get("text_sha256")):
            matched += 1
        else:
            mismatches.append(cr["prompt_idx"])
    return {"matched": matched, "total": total, "mismatches": mismatches}


# ---------------------------------------------------------------------------
# Consistency checks (shared between probe1 / probe2)
# ---------------------------------------------------------------------------
def _err_summary(summary, limit=8):
    seen = []
    for r in summary.get("records", []):
        for e in r.get("errors", []):
            if e not in seen:
                seen.append(e)
    return ",".join(seen[:limit]) if seen else "none"


def _metrics_consistency(summary, expect_spec):
    reasons = []
    if not summary.get("metrics_ok"):
        reasons.append("METRICS_UNAVAILABLE:" + str(summary.get("metrics_error")))
        return reasons
    d = summary["metrics_delta"]
    if expect_spec:
        if d["drafts"] <= 0:
            reasons.append("SPEC_DRAFTS_METRIC_ZERO")
        if abs(d["draft_tokens"] - summary["total_draft_n"]) > 1e-6:
            reasons.append("METRIC_DRAFT_TOKENS_MISMATCH:%g/%d" % (
                d["draft_tokens"], summary["total_draft_n"]))
        if abs(d["accepted"] - summary["total_draft_n_accepted"]) > 1e-6:
            reasons.append("METRIC_ACCEPTED_MISMATCH:%g/%d" % (
                d["accepted"], summary["total_draft_n_accepted"]))
    else:
        for k in ("draft_tokens", "accepted", "drafts"):
            if abs(d[k]) > 1e-9:
                reasons.append("CONTROL_SPEC_METRIC_NONZERO:%s=%g" % (k, d[k]))
    return reasons


def _log_consistency(summary, log_text, expect_spec):
    entries, invalid = parse_draft_acceptance_log(log_text or "")
    reasons = []
    n = summary["n_prompts"]
    if expect_spec:
        if invalid:
            reasons.append("ACCEPTANCE_LOG_MALFORMED:%d" % invalid)
        if len(entries) != n:
            reasons.append("ACCEPTANCE_LOG_COUNT_MISMATCH:%d/%d" % (len(entries), n))
        if entries:
            sa = sum(e["accepted"] for e in entries)
            sg = sum(e["generated"] for e in entries)
            if sa != summary["total_draft_n_accepted"]:
                reasons.append("ACCEPTANCE_LOG_ACCEPTED_MISMATCH:%d/%d" % (
                    sa, summary["total_draft_n_accepted"]))
            if sg != summary["total_draft_n"]:
                reasons.append("ACCEPTANCE_LOG_GENERATED_MISMATCH:%d/%d" % (
                    sg, summary["total_draft_n"]))
            if any(e["mean_len"] < 1.0 for e in entries):
                reasons.append("MEAN_LEN_LT_ONE")
    else:
        if entries:
            reasons.append("CONTROL_ACCEPTANCE_LOG_PRESENT:%d" % len(entries))
        if invalid:
            reasons.append("CONTROL_ACCEPTANCE_LOG_MALFORMED:%d" % invalid)
    return reasons, entries


def _fmt(x, spec="%.3f"):
    return "none" if x is None else (spec % x)


def _ratio_pct(spec_tps, ctrl_tps):
    if spec_tps is None or ctrl_tps is None or ctrl_tps <= 0:
        return None
    return (spec_tps / ctrl_tps - 1.0) * 100.0


# ---------------------------------------------------------------------------
# Probe 1 decision matrix
# ---------------------------------------------------------------------------
def decide_probe1(control_summary, spec_summary, control_log_text, spec_log_text,
                  min_prompts=0):
    """Return dict(lines, verdict, reasons, validity_reasons, value_reasons)."""
    validity = []
    value_reasons = []
    n_ctrl = control_summary["n_prompts"]
    n_spec = spec_summary["n_prompts"]
    if min_prompts and (n_ctrl < min_prompts or n_spec < min_prompts):
        validity.append("TOO_FEW_PROMPTS:%d/%d<%d" % (n_ctrl, n_spec, min_prompts))
    if n_ctrl != n_spec:
        validity.append("PROMPT_COUNT_MISMATCH:%d/%d" % (n_ctrl, n_spec))
    if len({r["prompt_sha"] for r in control_summary["records"]}) != n_ctrl:
        validity.append("DUPLICATE_PROMPT_CONTROL")
    if len({r["prompt_sha"] for r in spec_summary["records"]}) != n_spec:
        validity.append("DUPLICATE_PROMPT_SPEC")
    if [r["prompt_sha"] for r in control_summary["records"]] != \
            [r["prompt_sha"] for r in spec_summary["records"]]:
        validity.append("PROMPT_SET_MISMATCH")
    if not control_summary["valid"]:
        validity.append("CONTROL_INVALID:" + _err_summary(control_summary))
    if not spec_summary["valid"]:
        validity.append("SPEC_INVALID:" + _err_summary(spec_summary))
    if spec_summary["total_draft_n"] <= 0:
        validity.append("DRAFT_N_ZERO_TOTAL")
    if spec_summary["total_draft_n_accepted"] <= 0:
        validity.append("DRAFT_N_ACCEPTED_ZERO_TOTAL")

    validity.extend(_metrics_consistency(control_summary, expect_spec=False))
    validity.extend(_metrics_consistency(spec_summary, expect_spec=True))
    lr_c, _ = _log_consistency(control_summary, control_log_text, expect_spec=False)
    validity.extend(lr_c)
    lr_s, spec_entries = _log_consistency(spec_summary, spec_log_text, expect_spec=True)
    validity.extend(lr_s)

    cmp = compare_texts(control_summary, spec_summary)
    if (cmp["mismatches"] or cmp["matched"] != n_ctrl or cmp["matched"] != n_spec
            or n_ctrl != n_spec):
        value_reasons.append("VALUE_MISMATCH:%d/%d" % (cmp["matched"], n_ctrl))

    reasons = validity + value_reasons
    verdict = "PASS" if not reasons else "FAIL"

    ctrl_med = control_summary["median_tps"]
    spec_med = spec_summary["median_tps"]
    ratio = _ratio_pct(spec_med, ctrl_med)
    md = spec_summary.get("metrics_delta") if spec_summary.get("metrics_ok") else None
    lines = [
        "PROBE1_CONTROL: label=%s n_prompts=%d valid=%s median_tps=%s mean_tps=%s total_predicted_n=%d" % (
            control_summary["label"], n_ctrl, "yes" if control_summary["valid"] else "no",
            _fmt(ctrl_med), _fmt(control_summary["mean_tps"]),
            control_summary["total_predicted_n"]),
        "PROBE1_SPEC: label=%s nmax=%s n_prompts=%d valid=%s median_tps=%s mean_tps=%s "
        "total_predicted_n=%d draft_n=%d draft_n_accepted=%d acceptance=%s "
        "drafts=%s mean_accepted_per_block=%s mean_len=%s" % (
            spec_summary["label"], spec_summary.get("nmax"), n_spec,
            "yes" if spec_summary["valid"] else "no",
            _fmt(spec_med), _fmt(spec_summary["mean_tps"]),
            spec_summary["total_predicted_n"],
            spec_summary["total_draft_n"], spec_summary["total_draft_n_accepted"],
            _fmt(spec_summary["acceptance"], "%.5f"),
            _fmt(md["drafts"] if md else None, "%.0f"),
            _fmt(spec_summary["mean_accepted_per_block"], "%.3f"),
            _fmt(spec_summary["mean_len"], "%.3f")),
        "PROBE1_LOG: acceptance_lines=%d accepted=%d generated=%d log_mean_len_mean=%s log_invalid=%d" % (
            len(spec_entries),
            sum(e["accepted"] for e in spec_entries),
            sum(e["generated"] for e in spec_entries),
            _fmt(statistics.mean([e["mean_len"] for e in spec_entries]) if spec_entries else None, "%.3f"),
            parse_draft_acceptance_log(spec_log_text or "")[1]),
        "PROBE1_VALUE: %s %d/%d indices=%s" % (
            "MATCH" if not cmp["mismatches"] and cmp["matched"] == n_ctrl and n_ctrl == n_spec
            else "MISMATCH",
            cmp["matched"], n_ctrl,
            ",".join(str(i) for i in cmp["mismatches"]) if cmp["mismatches"] else "none"),
        "PROBE1_SPEED: control_median_tps=%s spec_median_tps=%s ratio=%s" % (
            _fmt(ctrl_med), _fmt(spec_med),
            "none" if ratio is None else "%+.2f%%" % ratio),
        "PROBE1_VALIDITY: %s reasons=%s" % (
            "PASS" if not validity else "FAIL",
            ",".join(validity) if validity else "none"),
        "PROBE1_VERDICT: %s reasons=%s" % (
            verdict, ",".join(reasons) if reasons else "none"),
    ]
    return {
        "lines": lines,
        "verdict": verdict,
        "reasons": reasons,
        "validity_reasons": validity,
        "value_reasons": value_reasons,
    }


# ---------------------------------------------------------------------------
# Probe 2 decision matrix (n_max report vs same-session control, ABCCBA order)
# ---------------------------------------------------------------------------
def decide_probe2(order, arm_kinds, summaries, logs, primary_nmax=15, bar_pct=20.0,
                  min_prompts=0):
    """order: list of arm labels in run order.
    arm_kinds: label -> ("control", None) or ("spec", nmax)
    summaries: label -> summary dict; logs: label -> server log text.
    """
    validity = []
    value_reasons = []
    speed_reasons = []
    lines = []

    positions = {lbl: i for i, lbl in enumerate(order)}
    controls = [l for l in order if arm_kinds[l][0] == "control"]
    specs = [l for l in order if arm_kinds[l][0] == "spec"]
    if not controls:
        validity.append("NO_CONTROL_ARM")
    if not specs:
        validity.append("NO_SPEC_ARM")
    ref = None
    if controls:
        ref = summaries.get(controls[0])
    if ref is None:
        return {
            "lines": ["PROBE2_VERDICT: FAIL reasons=NO_CONTROL_SUMMARY"],
            "verdict": "FAIL", "reasons": ["NO_CONTROL_SUMMARY"],
            "validity_reasons": ["NO_CONTROL_SUMMARY"], "value_reasons": [],
        }

    # Every arm valid, same prompt set, duplicates absent
    ref_sha = [r["prompt_sha"] for r in ref["records"]]
    for lbl in order:
        s = summaries.get(lbl)
        if s is None:
            validity.append("MISSING_SUMMARY:" + lbl)
            continue
        if min_prompts and s["n_prompts"] < min_prompts:
            validity.append("TOO_FEW_PROMPTS:%s:%d<%d" % (lbl, s["n_prompts"], min_prompts))
        if len({r["prompt_sha"] for r in s["records"]}) != s["n_prompts"]:
            validity.append("DUPLICATE_PROMPT:" + lbl)
        if [r["prompt_sha"] for r in s["records"]] != ref_sha:
            validity.append("PROMPT_SET_MISMATCH:" + lbl)
        if not s["valid"]:
            validity.append("ARM_INVALID:%s:%s" % (lbl, _err_summary(s)))
        kind, nmax = arm_kinds[lbl]
        if kind == "spec":
            if s["total_draft_n"] <= 0:
                validity.append("DRAFT_N_ZERO_TOTAL:" + lbl)
            if s["total_draft_n_accepted"] <= 0:
                validity.append("DRAFT_N_ACCEPTED_ZERO_TOTAL:" + lbl)
        validity.extend(["%s:%s" % (lbl, r) for r in _metrics_consistency(s, kind == "spec")])
        lr, _ = _log_consistency(s, logs.get(lbl, ""), kind == "spec")
        validity.extend(["%s:%s" % (lbl, r) for r in lr])
        lines.append(
            "PROBE2_ARM: label=%s kind=%s nmax=%s valid=%s median_tps=%s mean_tps=%s "
            "draft_n=%d draft_n_accepted=%d acceptance=%s drafts=%s "
            "mean_accepted_per_block=%s mean_len=%s" % (
                lbl, kind, nmax if kind == "spec" else "-",
                "yes" if s["valid"] else "no",
                _fmt(s["median_tps"]), _fmt(s["mean_tps"]),
                s["total_draft_n"], s["total_draft_n_accepted"],
                _fmt(s["acceptance"], "%.5f"),
                _fmt(s["metrics_delta"]["drafts"] if s.get("metrics_delta") else None, "%.0f"),
                _fmt(s["mean_accepted_per_block"], "%.3f"),
                _fmt(s["mean_len"], "%.3f")))

    primary_seen = 0
    for lbl in specs:
        s = summaries.get(lbl)
        if s is None or not controls:
            continue
        kind, nmax = arm_kinds[lbl]
        # nearest control in run order
        pos = positions[lbl]
        ctrl_lbl = min(controls, key=lambda c: (abs(positions[c] - pos), positions[c]))
        cs = summaries.get(ctrl_lbl)
        if cs is None:
            validity.append("MISSING_CONTROL_SUMMARY:" + ctrl_lbl)
            continue
        cmp = compare_texts(cs, s)
        vok = (not cmp["mismatches"] and cmp["matched"] == cmp["total"]
               and cmp["total"] == s["n_prompts"])
        if not vok:
            value_reasons.append("VALUE_MISMATCH:%s:%d/%d" % (
                lbl, cmp["matched"], cmp["total"]))
        ratio = _ratio_pct(s["median_tps"], cs["median_tps"])
        lines.append(
            "PROBE2_PAIR: label=%s nmax=%s paired_control=%s value=%s %d/%d "
            "control_median_tps=%s spec_median_tps=%s speedup=%s" % (
                lbl, nmax, ctrl_lbl,
                "MATCH" if vok else "MISMATCH",
                cmp["matched"], cmp["total"],
                _fmt(cs["median_tps"]), _fmt(s["median_tps"]),
                "none" if ratio is None else "%+.2f%%" % ratio))
        if nmax == primary_nmax:
            primary_seen += 1
            if ratio is None or ratio < bar_pct:
                speed_reasons.append("SPEEDUP_BELOW_BAR:%s:%s<+%.0f%%" % (
                    lbl, "none" if ratio is None else "%+.2f%%" % ratio, bar_pct))
    if primary_seen == 0:
        speed_reasons.append("NO_PRIMARY_ARM:nmax=%s" % primary_nmax)

    reasons = validity + value_reasons + speed_reasons
    verdict = "PASS" if not reasons else "FAIL"
    lines.append("PROBE2_BAR: primary_nmax=%s bar=+%.0f%%" % (primary_nmax, bar_pct))
    lines.append("PROBE2_VERDICT: %s reasons=%s" % (
        verdict, ",".join(reasons) if reasons else "none"))
    return {
        "lines": lines,
        "verdict": verdict,
        "reasons": reasons,
        "validity_reasons": validity,
        "value_reasons": value_reasons,
        "speed_reasons": speed_reasons,
    }


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
class RequestTimeout(Exception):
    pass


class RequestConnectionError(Exception):
    pass


def http_request(url, data=None, method="GET", timeout=DEFAULT_HTTP_TIMEOUT):
    """Return (status, body_text).  Raises RequestTimeout / RequestConnectionError."""
    headers = {}
    body_bytes = None
    if data is not None:
        body_bytes = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            body = ""
        return exc.code, body
    except (socket.timeout, TimeoutError) as exc:
        raise RequestTimeout(str(exc))
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, (socket.timeout, TimeoutError)) or "timed out" in str(reason).lower():
            raise RequestTimeout(str(reason))
        raise RequestConnectionError(str(reason))


def _chat_payload(prompt, max_tokens):
    return {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "cache_prompt": False,
        "seed": REQUEST_SEED,
    }


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")


def _scrape_metrics(base_url, timeout):
    """Return (dict_or_None, raw_or_None, error_or_None)."""
    try:
        status, body = http_request(base_url + "/metrics", timeout=timeout)
    except (RequestTimeout, RequestConnectionError) as exc:
        return None, None, "METRICS_SCRAPE_ERROR:" + str(exc)
    if status != 200:
        return None, body, "METRICS_HTTP_%d" % status
    metrics, bad = parse_metrics(body)
    if bad:
        return None, body, "METRICS_PARSE_ERROR:" + ";".join(bad[:2])
    return metrics, body, None


# ---------------------------------------------------------------------------
# run subcommand: drive the prompt set against a live server
# ---------------------------------------------------------------------------
def run_arm_http(label, expect_spec, nmax, base_url, outdir, prompts,
                 max_tokens, http_timeout, allow_short_timeout=False):
    """Run all prompts sequentially; write raw JSON + summary.  Returns rc."""
    if http_timeout < 600.0 and not allow_short_timeout:
        print("RUN_ERROR: --http-timeout %.1f < 600 s refused (no mid-compute timeout)"
              % http_timeout)
        return 5
    os.makedirs(outdir, exist_ok=True)
    base_url = base_url.rstrip("/")
    metrics_before, raw_before, mb_err = _scrape_metrics(base_url, 60.0)
    if raw_before is not None:
        with open(os.path.join(outdir, label + "_metrics_before.txt"), "w",
                  encoding="utf-8") as f:
            f.write(raw_before)
    if mb_err:
        print("ARM_METRICS: label=%s before=%s" % (label, mb_err))

    records = []
    rc = 0
    timed_out = False
    for i, prompt in enumerate(prompts):
        rec = {
            "prompt_idx": i,
            "prompt": prompt,
            "prompt_sha": sha256_text(prompt),
            "http_rc": None,
            "response": None,
            "error": None,
        }
        payload = _chat_payload(prompt, max_tokens)
        try:
            status, body = http_request(base_url + "/v1/chat/completions",
                                        data=payload, method="POST",
                                        timeout=http_timeout)
        except RequestTimeout as exc:
            rec["error"] = "HTTP_TIMEOUT"
            records.append(rec)
            with open(os.path.join(outdir, "%s_p%02d_timeout.json" % (label, i)),
                      "w", encoding="utf-8") as f:
                json.dump({"prompt_idx": i, "error": "HTTP_TIMEOUT",
                           "detail": str(exc), "timeout_s": http_timeout}, f, indent=1)
            with open(os.path.join(outdir, label + ".timeout_hold"), "w",
                      encoding="utf-8") as f:
                f.write("HTTP_TIMEOUT prompt_idx=%d timeout_s=%s\n" % (i, http_timeout))
            print("ARM_RESULT: label=%s status=HTTP_TIMEOUT prompt_idx=%d timeout_s=%s"
                  % (label, i, http_timeout))
            timed_out = True
            break
        except RequestConnectionError as exc:
            rec["http_rc"] = 0
            rec["error"] = "CONNECTION_ERROR:" + str(exc)
            records.append(rec)
            if rc == 0:
                rc = 4
            print("ARM_PROMPT: label=%s idx=%d CONNECTION_ERROR=%s" % (label, i, exc))
            continue

        rec["http_rc"] = status
        raw_json_path = os.path.join(outdir, "%s_p%02d_response.json" % (label, i))
        if status == 200:
            with open(raw_json_path, "w", encoding="utf-8") as f:
                f.write(body)
            try:
                parsed = json.loads(body)
            except Exception as exc:
                rec["error"] = "BAD_JSON"
                with open(raw_json_path.replace("_response.json", "_bad.json"),
                          "w", encoding="utf-8") as f:
                    f.write(body)
                print("ARM_PROMPT: label=%s idx=%d BAD_JSON=%s" % (label, i, exc))
            else:
                if isinstance(parsed, dict) and "choices" in parsed:
                    rec["response"] = parsed
                else:
                    rec["error"] = "BAD_JSON"
                    if isinstance(parsed, dict) and "error" in parsed:
                        rec["error"] = "SERVER_ERROR_JSON"
                    print("ARM_PROMPT: label=%s idx=%d %s" % (label, i, rec["error"]))
        else:
            err_path = raw_json_path.replace("_response.json", "_error.json")
            with open(err_path, "w", encoding="utf-8") as f:
                f.write(body)
            rec["error"] = "HTTP_%d" % status
            print("ARM_PROMPT: label=%s idx=%d HTTP_%d" % (label, i, status))
        records.append(rec)

    metrics_after = None
    ma_err = None
    if not timed_out:
        metrics_after, raw_after, ma_err = _scrape_metrics(base_url, 60.0)
        if raw_after is not None:
            with open(os.path.join(outdir, label + "_metrics_after.txt"), "w",
                      encoding="utf-8") as f:
                f.write(raw_after)
        if ma_err:
            print("ARM_METRICS: label=%s after=%s" % (label, ma_err))

    scrape_err = None
    if not timed_out and (mb_err or ma_err):
        scrape_err = ";".join([e for e in (mb_err, ma_err) if e])
    summary = evaluate_arm(label, expect_spec, nmax, records, metrics_before,
                           metrics_after, scrape_err)
    if timed_out:
        summary["errors"].append("HTTP_TIMEOUT")
        summary["valid"] = False
    _write_json(os.path.join(outdir, label + "_summary.json"), summary)
    with open(os.path.join(outdir, label + "_raw.tsv"), "w", encoding="utf-8") as f:
        cols = ["prompt_idx", "http_rc", "non_empty", "text_len", "text_sha256",
                "prompt_n", "predicted_n", "predicted_ms", "predicted_per_second",
                "draft_n", "draft_n_accepted", "acceptance", "finish_reason", "errors"]
        f.write("\t".join(cols) + "\n")
        for r in summary["records"]:
            acc = None
            if r.get("draft_n") and r.get("draft_n", 0) > 0:
                acc = (r.get("draft_n_accepted") or 0) / r["draft_n"]
            vals = [
                str(r["prompt_idx"]), str(r["http_rc"]), "1" if r["non_empty"] else "0",
                str(r["text_len"]), str(r["text_sha256"]),
                "", str(r["predicted_n"]), str(r["predicted_ms"]),
                str(r["predicted_per_second"]), str(r["draft_n"]),
                str(r["draft_n_accepted"]), "" if acc is None else "%.5f" % acc,
                str(r["finish_reason"]), ",".join(r["errors"]),
            ]
            f.write("\t".join(vals) + "\n")
    with open(os.path.join(outdir, label + "_summary.txt"), "w", encoding="utf-8") as f:
        f.write("ARM_RUN: label=%s expect_spec=%s nmax=%s prompts=%d\n" % (
            label, "yes" if expect_spec else "no", nmax, len(prompts)))
        f.write("ARM_RESULT: label=%s valid=%s median_tps=%s mean_tps=%s "
                "total_predicted_n=%d draft_n=%d draft_n_accepted=%d acceptance=%s "
                "mean_len=%s metrics_ok=%s metrics_error=%s errors=%s\n" % (
                    label, "yes" if summary["valid"] else "no",
                    _fmt(summary["median_tps"]), _fmt(summary["mean_tps"]),
                    summary["total_predicted_n"], summary["total_draft_n"],
                    summary["total_draft_n_accepted"],
                    _fmt(summary["acceptance"], "%.5f"),
                    _fmt(summary["mean_len"]),
                    "yes" if summary["metrics_ok"] else "no",
                    summary["metrics_error"] or "none",
                    ",".join(summary["errors"][:8]) or "none"))
    print("ARM_RESULT: label=%s valid=%s prompts=%d median_tps=%s mean_tps=%s "
          "total_predicted_n=%d draft_n=%d draft_n_accepted=%d acceptance=%s "
          "metrics_ok=%s errors=%s" % (
              label, "yes" if summary["valid"] else "no", len(prompts),
              _fmt(summary["median_tps"]), _fmt(summary["mean_tps"]),
              summary["total_predicted_n"], summary["total_draft_n"],
              summary["total_draft_n_accepted"],
              _fmt(summary["acceptance"], "%.5f"),
              "yes" if summary["metrics_ok"] else "no",
              ",".join(summary["errors"][:8]) or "none"))
    if timed_out:
        return 3
    if rc != 0 or not summary["valid"]:
        return 4
    return 0


def cmd_run(args):
    if args.prompts_file:
        try:
            with open(args.prompts_file, "r", encoding="utf-8") as f:
                prompts = json.load(f)
        except Exception as exc:
            print("RUN_ERROR: cannot load prompts file: %s" % exc)
            return 5
        if args.max_prompts and args.max_prompts > 0:
            prompts = prompts[:args.max_prompts]
        ok, reason = validate_prompt_set(prompts)
        if not ok:
            print("RUN_ERROR: prompt set invalid: %s" % reason)
            return 5
    else:
        prompts = FIXED_PROMPTS
        if args.max_prompts and args.max_prompts > 0:
            prompts = prompts[:args.max_prompts]
            ok, reason = validate_prompt_set(prompts)
            if not ok:
                print("RUN_ERROR: mock/short prompt set invalid: %s" % reason)
                return 5
    return run_arm_http(
        label=args.arm, expect_spec=args.expect_spec, nmax=args.nmax,
        base_url=args.base_url, outdir=args.outdir, prompts=prompts,
        max_tokens=args.max_tokens, http_timeout=args.http_timeout,
        allow_short_timeout=args.allow_short_timeout)


# ---------------------------------------------------------------------------
# smoke subcommand
# ---------------------------------------------------------------------------
def cmd_smoke(args):
    os.makedirs(args.outdir, exist_ok=True)
    base = args.base_url.rstrip("/")
    ok_all = True
    try:
        status, body = http_request(base + "/health", timeout=30.0)
    except (RequestTimeout, RequestConnectionError) as exc:
        print("SMOKE_HEALTH: FAIL %s" % exc)
        return 4
    health_ok = (status == 200)
    print("SMOKE_HEALTH: %s http_rc=%d" % ("OK" if health_ok else "FAIL", status))
    ok_all = ok_all and health_ok

    try:
        status, body = http_request(base + "/v1/models", timeout=30.0)
        models_ok = (status == 200)
        n_models = 0
        if status == 200:
            try:
                n_models = len(json.loads(body).get("data", []))
            except Exception:
                models_ok = False
        print("SMOKE_MODELS: %s http_rc=%d n_models=%d" % (
            "OK" if models_ok else "FAIL", status, n_models))
        ok_all = ok_all and models_ok
    except (RequestTimeout, RequestConnectionError) as exc:
        print("SMOKE_MODELS: FAIL %s" % exc)
        return 4

    payload = _chat_payload(FIXED_PROMPTS[0], args.max_tokens)
    try:
        status, body = http_request(base + "/v1/chat/completions", data=payload,
                                    method="POST", timeout=args.http_timeout)
    except RequestTimeout:
        print("SMOKE_CHAT: FAIL HTTP_TIMEOUT")
        return 3
    except RequestConnectionError as exc:
        print("SMOKE_CHAT: FAIL %s" % exc)
        return 4
    if status != 200:
        with open(os.path.join(args.outdir, "smoke_response_error.txt"), "w",
                  encoding="utf-8") as f:
            f.write(body)
        print("SMOKE_CHAT: FAIL http_rc=%d" % status)
        return 4
    with open(os.path.join(args.outdir, "smoke_response.json"), "w",
              encoding="utf-8") as f:
        f.write(body)
    try:
        resp = json.loads(body)
    except Exception as exc:
        print("SMOKE_CHAT: FAIL BAD_JSON %s" % exc)
        return 4
    text_info, terr = extract_chat_text(resp)
    if terr:
        print("SMOKE_CHAT: FAIL %s" % terr)
        return 4
    tinfo, terrs = validate_timings(resp.get("timings"), expect_spec=False)
    if terrs:
        print("SMOKE_CHAT: FAIL timings=%s" % ",".join(terrs))
        return 4
    print("SMOKE_CHAT: ok text_len=%d text_sha256=%s predicted_n=%d "
          "predicted_per_second=%.3f" % (
              text_info["len"], text_info["sha256"], tinfo["predicted_n"],
              tinfo["predicted_per_second"]))
    print("SMOKE_VERDICT: %s" % ("PASS" if ok_all else "FAIL"))
    return 0 if ok_all else 4


# ---------------------------------------------------------------------------
# verdict subcommand
# ---------------------------------------------------------------------------
def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def cmd_verdict(args):
    outdir = args.outdir
    summaries = {}
    logs = {}
    for spec in args.control:
        p = os.path.join(outdir, spec + "_summary.json")
        if os.path.exists(p):
            summaries[spec] = _load_json(p)
    spec_kinds = {}
    for spec in args.spec:
        if ":" not in spec:
            print("VERDICT_ERROR: --spec expects LABEL:NMAX")
            return 1
        lbl, nmax_s = spec.rsplit(":", 1)
        spec_kinds[lbl] = int(nmax_s)
        p = os.path.join(outdir, lbl + "_summary.json")
        if os.path.exists(p):
            summaries[lbl] = _load_json(p)
    for item in args.server_log:
        if "=" not in item:
            print("VERDICT_ERROR: --server-log expects LABEL=PATH")
            return 1
        lbl, path = item.split("=", 1)
        logs[lbl] = _read_text(path)
    for lbl in list(args.control) + list(spec_kinds):
        logs.setdefault(lbl, "")

    missing = [l for l in list(args.control) + list(spec_kinds) if l not in summaries]
    if missing:
        lines = ["%s_VERDICT: FAIL reasons=MISSING_SUMMARY:%s" % (
            args.mode.upper(), ",".join(missing))]
        _emit_verdict(outdir, args.mode, lines, {"verdict": "FAIL", "missing": missing})
        return 1

    if args.mode == "probe1":
        if len(args.control) != 1 or len(spec_kinds) != 1:
            lines = ["PROBE1_VERDICT: FAIL reasons=PROBE1_NEEDS_ONE_CONTROL_ONE_SPEC"]
            _emit_verdict(outdir, args.mode, lines, {"verdict": "FAIL"})
            return 1
        ctrl_lbl = args.control[0]
        spec_lbl = next(iter(spec_kinds))
        nmax = spec_kinds[spec_lbl]
        res = decide_probe1(summaries[ctrl_lbl], summaries[spec_lbl],
                            logs.get(ctrl_lbl, ""), logs.get(spec_lbl, ""),
                            min_prompts=args.min_prompts)
    elif args.mode == "probe2":
        order = list(args.order) if args.order else (
            list(args.control) + list(spec_kinds))
        arm_kinds = {}
        for lbl in args.control:
            arm_kinds[lbl] = ("control", None)
        for lbl, nmax in spec_kinds.items():
            arm_kinds[lbl] = ("spec", nmax)
        for lbl in order:
            arm_kinds.setdefault(lbl, ("unknown", None))
        res = decide_probe2(order, arm_kinds, summaries, logs,
                            primary_nmax=args.primary_nmax, bar_pct=args.bar,
                            min_prompts=args.min_prompts)
    else:
        print("VERDICT_ERROR: unknown mode %s" % args.mode)
        return 1

    _emit_verdict(outdir, args.mode, res["lines"], res)
    return 0 if res["verdict"] == "PASS" else 1


def _emit_verdict(outdir, mode, lines, detail):
    os.makedirs(outdir, exist_ok=True)
    summary_path = os.path.join(outdir, "pilot_summary.txt")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write("\n# %s mode=%s\n" % (stamp, mode))
        for line in lines:
            f.write(line + "\n")
    _write_json(os.path.join(outdir, "verdict_%s.json" % mode), detail)
    for line in lines:
        print(line)


# ---------------------------------------------------------------------------
# Built-in self-tests (>= 12 named cases)
# ---------------------------------------------------------------------------
def _mk_record(idx, prompt, resp, http_rc=200, error=None):
    return {
        "prompt_idx": idx,
        "prompt": prompt,
        "prompt_sha": sha256_text(prompt),
        "http_rc": http_rc,
        "response": resp,
        "error": error,
    }


def _mk_chat_resp(text, tps=16.0, pred_n=32, draft_n=None, draft_acc=None,
                  pred_ms=None, finish="length"):
    timings = {
        "predicted_n": pred_n,
        "predicted_ms": pred_ms if pred_ms is not None else (pred_n / tps * 1000.0),
        "predicted_per_second": tps,
    }
    if draft_n is not None:
        timings["draft_n"] = draft_n
    if draft_acc is not None:
        timings["draft_n_accepted"] = draft_acc
    return {
        "choices": [{"finish_reason": finish, "index": 0,
                     "message": {"role": "assistant", "content": text}}],
        "timings": timings,
    }


def _metrics_text(prefix, draft_tokens, accepted, drafts):
    return (
        "# HELP %s:spec_decode_num_draft_tokens_total Speculative: Total draft tokens generated\n"
        "# TYPE %s:spec_decode_num_draft_tokens_total counter\n"
        "%s:spec_decode_num_draft_tokens_total %s\n"
        "%s:spec_decode_num_accepted_tokens_total %s\n"
        "%s:spec_decode_num_drafts_total %s\n"
        "%s:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 999\n"
    ) % (prefix, prefix, prefix, draft_tokens, prefix, accepted, prefix, drafts, prefix)


def _mk_summary(label, expect_spec, nmax, prompts, texts, tps, draft_n, draft_acc,
                metrics_ok=True, metrics_delta=None):
    recs = []
    for i, (p, t) in enumerate(zip(prompts, texts)):
        tn = draft_n[i] if isinstance(draft_n, list) else draft_n
        ta = draft_acc[i] if isinstance(draft_acc, list) else draft_acc
        resp = _mk_chat_resp(t, tps=tps[i] if isinstance(tps, list) else tps,
                             draft_n=tn, draft_acc=ta) if expect_spec else \
            _mk_chat_resp(t, tps=tps[i] if isinstance(tps, list) else tps)
        recs.append(_mk_record(i, p, resp))
    mb = {"draft_tokens": 0.0, "accepted": 0.0, "drafts": 0.0}
    if metrics_delta is None:
        if expect_spec:
            sum_dn = sum(draft_n) if isinstance(draft_n, list) else draft_n * len(prompts)
            sum_da = sum(draft_acc) if isinstance(draft_acc, list) else draft_acc * len(prompts)
            metrics_delta = {"draft_tokens": float(sum_dn),
                             "accepted": float(sum_da),
                             "drafts": float(len(prompts))}
        else:
            metrics_delta = {"draft_tokens": 0.0, "accepted": 0.0, "drafts": 0.0}
    ma = {k: mb[k] + metrics_delta[k] for k in mb}
    return evaluate_arm(label, expect_spec, nmax, recs, mb, ma,
                        None if metrics_ok else "METRICS_UNAVAILABLE:test")


def _mk_log_text(spec_summary, mean_len=1.5):
    """Build server-log lines matching the per-prompt draft totals."""
    lines = []
    for r in spec_summary["records"]:
        dn = r["draft_n"]
        da = r["draft_n_accepted"]
        if dn and dn > 0:
            lines.append(
                "[Slot] draft acceptance = %.5f (%5d accepted / %5d generated), mean len = %.2f"
                % (da / dn, da, dn, mean_len))
    return "\n".join(lines) + "\n"


def _st_text_non_empty():
    ok, reason, sha = text_non_empty("hello")
    assert ok and reason is None
    assert sha == hashlib.sha256(b"hello").hexdigest()
    assert EMPTY_SHA256 == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def _st_text_empty_rejected():
    for bad in ("", "   \n\t"):
        ok, reason, sha = text_non_empty(bad)
        assert not ok and reason == "EMPTY_TEXT", (bad, ok, reason)
    ok, reason, _ = text_non_empty(None)
    assert not ok and reason == "TEXT_NOT_STR"
    # empty sha equals EMPTY_SHA256
    assert sha256_text("") == EMPTY_SHA256




def _st_reasoning_content():
    r_only = {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "", "reasoning_content": "We need to answer:"}}]}
    info, err = extract_chat_text(r_only)
    assert err is None and info is not None and info["text"] == "We need to answer:", (info, err)
    both = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Final.", "reasoning_content": "Think "}}]}
    info2, err2 = extract_chat_text(both)
    assert err2 is None and info2["text"] == "Think Final.", (info2, err2)
    empty_both = {"choices": [{"message": {"role": "assistant", "content": "", "reasoning_content": ""}}]}
    info3, err3 = extract_chat_text(empty_both)
    assert info3 is None and err3 == "EMPTY_TEXT", (info3, err3)


def _st_timings_missing():
    info, errs = validate_timings(None, expect_spec=True)
    assert errs == ["MISSING_TIMINGS"], errs
    info, errs = validate_timings({"predicted_n": 32}, expect_spec=False)
    assert any(e.startswith("MISSING_TIMING:") for e in errs), errs


def _st_spec_draft_n_zero():
    info, errs = validate_timings(
        {"predicted_n": 32, "predicted_ms": 100.0, "predicted_per_second": 10.0,
         "draft_n": 0, "draft_n_accepted": 0}, expect_spec=True)
    assert "DRAFT_N_ZERO" in errs, errs
    assert "draft_n" not in info


def _st_spec_accepted_zero_gate_fail():
    prompts = FIXED_PROMPTS[:3]
    texts = ["ans%d" % i for i in range(3)]
    ctrl = _mk_summary("control", False, 0, prompts, texts, 16.0, None, None)
    spec = _mk_summary("spec", True, 1, prompts, texts, 26.0, 4, 0)
    log = _mk_log_text(spec)
    res = decide_probe1(ctrl, spec, "", log)
    assert res["verdict"] == "FAIL", res["lines"]
    assert any("DRAFT_N_ACCEPTED_ZERO" in r for r in res["reasons"]), res["reasons"]


def _st_all_accepted_math():
    prompts = FIXED_PROMPTS[:4]
    texts = ["answer %d" % i for i in range(4)]
    ctrl = _mk_summary("control", False, 0, prompts, texts, 15.0, None, None)
    spec = _mk_summary("spec", True, 1, prompts, texts, 24.0, 1, 1,
                       metrics_delta={"draft_tokens": 4.0, "accepted": 4.0,
                                      "drafts": 4.0})
    log = "[Slot] draft acceptance = 1.00000 (    1 accepted /     1 generated), mean len = 2.00\n" * 4
    res = decide_probe1(ctrl, spec, "", log)
    assert res["verdict"] == "PASS", res["lines"]
    assert spec["acceptance"] == 1.0
    assert spec["mean_len"] == 2.0
    assert spec["mean_accepted_per_block"] == 1.0
    assert any("acceptance=1.00000" in l for l in res["lines"])


def _st_partial_acceptance_exact():
    info, errs = validate_timings(
        {"predicted_n": 32, "predicted_ms": 1000.0, "predicted_per_second": 32.0,
         "draft_n": 4, "draft_n_accepted": 3}, expect_spec=True)
    assert not errs, errs
    assert info["draft_n"] == 4 and info["draft_n_accepted"] == 3
    prompts = FIXED_PROMPTS[:3]
    texts = ["t%d" % i for i in range(3)]
    ctrl = _mk_summary("control", False, 0, prompts, texts, 10.0, None, None)
    spec = _mk_summary("spec", True, 1, prompts, texts, 20.0, [4, 4, 4], [2, 3, 4],
                       metrics_delta={"draft_tokens": 12.0, "accepted": 9.0,
                                      "drafts": 3.0})
    assert spec["total_draft_n"] == 12
    assert spec["total_draft_n_accepted"] == 9
    assert abs(spec["acceptance"] - 0.75) < 1e-12
    assert abs(spec["mean_accepted_per_block"] - 3.0) < 1e-12
    assert abs(spec["mean_len"] - 4.0) < 1e-12
    log = _mk_log_text(spec)
    res = decide_probe1(ctrl, spec, "", log)
    assert res["verdict"] == "PASS", res["lines"]


def _st_accepted_gt_draft_rejected():
    info, errs = validate_timings(
        {"predicted_n": 32, "predicted_ms": 100.0, "predicted_per_second": 10.0,
         "draft_n": 4, "draft_n_accepted": 8}, expect_spec=True)
    assert "ACCEPTED_GT_DRAFT" in errs, errs


def _st_negative_and_zero_rejected():
    info, errs = validate_timings(
        {"predicted_n": 0, "predicted_ms": -1.0, "predicted_per_second": -5.0},
        expect_spec=False)
    assert "PREDICTED_N_ZERO" in errs and "BAD_TIMING:predicted_ms" in errs
    assert "PREDICTED_TPS_NONPOSITIVE" in errs, errs
    info, errs = validate_timings(
        {"predicted_n": 32, "predicted_ms": 100.0, "predicted_per_second": 10.0,
         "draft_n": -1, "draft_n_accepted": -2}, expect_spec=True)
    assert "NEG_DRAFT_N" in errs and "NEG_DRAFT_N_ACCEPTED" in errs, errs
    info, errs = validate_timings(
        {"predicted_n": 32, "predicted_ms": 100.0, "predicted_per_second": 0.0},
        expect_spec=False)
    assert "PREDICTED_TPS_NONPOSITIVE" in errs
    info, errs = validate_timings(
        {"predicted_n": 32, "predicted_ms": 100.0, "predicted_per_second": 10.0,
         "draft_n": 0, "draft_n_accepted": 0}, expect_spec=True)
    assert "DRAFT_N_ZERO" in errs


def _st_duplicate_prompt_handling():
    ok, reason = validate_prompt_set(FIXED_PROMPTS)
    assert ok, reason
    assert len(FIXED_PROMPTS) >= MIN_PROMPTS and len(set(FIXED_PROMPTS)) == len(FIXED_PROMPTS)
    dup = FIXED_PROMPTS[:MIN_PROMPTS] + [FIXED_PROMPTS[0]]
    ok, reason = validate_prompt_set(dup)
    assert not ok and reason.startswith("DUPLICATE_PROMPT"), (ok, reason)
    # duplicate in arm summaries is caught by decide_probe1
    prompts = FIXED_PROMPTS[:2]
    prompts_bad = [FIXED_PROMPTS[0], FIXED_PROMPTS[0]]
    texts = ["a", "b"]
    ctrl = _mk_summary("control", False, 0, prompts_bad, texts, 10.0, None, None)
    spec = _mk_summary("spec", True, 1, prompts_bad, texts, 15.0, 1, 1)
    res = decide_probe1(ctrl, spec, "", _mk_log_text(spec))
    assert res["verdict"] == "FAIL"
    assert any("DUPLICATE_PROMPT" in r for r in res["reasons"]), res["reasons"]


def _st_metric_suffix_both_prefixes():
    txt = _metrics_text("llamacpp", 100, 50, 10)
    m, bad = parse_metrics(txt)
    assert not bad, bad
    assert m == {"draft_tokens": 100.0, "accepted": 50.0, "drafts": 10.0}, m
    txt2 = _metrics_text("llama", 7, 3, 2)
    m2, bad2 = parse_metrics(txt2)
    assert not bad2, bad2
    assert m2 == {"draft_tokens": 7.0, "accepted": 3.0, "drafts": 2.0}, m2
    # the per-position counter must NOT be captured as accepted
    assert m["accepted"] == 50.0
    # decreasing deltas rejected
    d, err = compute_metrics_delta({"draft_tokens": 10, "accepted": 5, "drafts": 2},
                                   {"draft_tokens": 9, "accepted": 5, "drafts": 2})
    assert d is None and err.startswith("METRICS_DECREASED"), (d, err)
    d, err = compute_metrics_delta(None, {"draft_tokens": 1, "accepted": 1, "drafts": 1})
    assert d is None and err == "METRICS_UNAVAILABLE"


def _st_log_regex_parse():
    sample = ("slot 1: draft acceptance = 0.46667 (    7 accepted /    15 generated), "
              "mean len = 1.47\n")
    entries, invalid = parse_draft_acceptance_log(sample)
    assert invalid == 0 and len(entries) == 1, (entries, invalid)
    e = entries[0]
    assert e["accepted"] == 7 and e["generated"] == 15
    assert abs(e["ratio"] - 0.46667) < 1e-9
    assert abs(e["mean_len"] - 1.47) < 1e-9
    # invalid: accepted > generated, generated 0, mean len 0, ratio mismatch
    bad_lines = [
        "draft acceptance = 0.50000 (   20 accepted /    10 generated), mean len = 1.50",
        "draft acceptance = 0.50000 (    5 accepted /     0 generated), mean len = 1.50",
        "draft acceptance = 0.50000 (    5 accepted /    10 generated), mean len = 0.00",
        "draft acceptance = 0.90000 (    5 accepted /    10 generated), mean len = 1.50",
        "draft acceptance = garbage",
    ]
    entries2, invalid2 = parse_draft_acceptance_log("\n".join(bad_lines))
    assert entries2 == [] and invalid2 == 5, (entries2, invalid2)


def _st_text_compare():
    prompts = FIXED_PROMPTS[:4]
    texts = ["alpha", "beta", "gamma", "delta"]
    ctrl = _mk_summary("control", False, 0, prompts, texts, 10.0, None, None)
    spec_same = _mk_summary("spec", True, 1, prompts, texts, 15.0, 1, 1)
    cmp = compare_texts(ctrl, spec_same)
    assert cmp == {"matched": 4, "total": 4, "mismatches": []}, cmp
    texts2 = ["alpha", "BETA", "gamma", "delta"]
    spec_diff = _mk_summary("spec", True, 1, prompts, texts2, 15.0, 1, 1)
    cmp2 = compare_texts(ctrl, spec_diff)
    assert cmp2["matched"] == 3 and cmp2["mismatches"] == [1], cmp2
    res = decide_probe1(ctrl, spec_diff, "", _mk_log_text(spec_diff))
    assert res["verdict"] == "FAIL" and any("VALUE_MISMATCH" in r for r in res["reasons"])
    # non-empty sha equality/mismatch on raw text
    assert sha256_text("x") == sha256_text("x") and sha256_text("x") != sha256_text("y")


def _st_median_calculation():
    assert statistics.median([10.0, 20.0, 30.0]) == 20.0
    assert statistics.median([10.0, 20.0, 30.0, 40.0]) == 25.0
    prompts = FIXED_PROMPTS[:4]
    texts = ["m%d" % i for i in range(4)]
    ctrl = _mk_summary("control", False, 0, prompts, texts, [10.0, 20.0, 30.0, 40.0],
                       None, None)
    assert ctrl["median_tps"] == 25.0 and ctrl["mean_tps"] == 25.0
    spec = _mk_summary("spec", True, 1, prompts, texts, [30.0, 50.0, 70.0, 90.0], 1, 1)
    assert spec["median_tps"] == 60.0


def _st_probe1_pass():
    prompts = FIXED_PROMPTS[:4]
    texts = ["answer %d" % i for i in range(4)]
    ctrl = _mk_summary("control", False, 0, prompts, texts, 15.0, None, None)
    spec = _mk_summary("spec", True, 1, prompts, texts, 21.0, [4, 4, 4, 4],
                       [2, 2, 2, 2], metrics_delta={"draft_tokens": 16.0,
                                                    "accepted": 8.0, "drafts": 4.0})
    log = _mk_log_text(spec)
    res = decide_probe1(ctrl, spec, "", log)
    assert res["verdict"] == "PASS", res["lines"]
    assert any(l.startswith("PROBE1_VERDICT: PASS") for l in res["lines"])
    assert any("ratio=+40.00%" in l for l in res["lines"]), res["lines"]
    # control acceptance log must be empty for PASS
    res2 = decide_probe1(ctrl, spec, log, log)
    assert res2["verdict"] == "FAIL"
    assert any("CONTROL_ACCEPTANCE_LOG_PRESENT" in r for r in res2["reasons"])


def _st_probe1_fail_missing_timings():
    prompts = FIXED_PROMPTS[:3]
    texts = ["a", "b", "c"]
    ctrl = _mk_summary("control", False, 0, prompts, texts, 15.0, None, None)
    spec = _mk_summary("spec", True, 1, prompts, texts, 21.0, 1, 1)
    spec["records"][1]["errors"].append("MISSING_TIMINGS")
    spec["valid"] = False
    res = decide_probe1(ctrl, spec, "", _mk_log_text(spec))
    assert res["verdict"] == "FAIL" and any("SPEC_INVALID" in r for r in res["reasons"])


def _st_probe1_fail_no_response_and_bad_json():
    prompts = FIXED_PROMPTS[:3]
    texts = ["a", "b", "c"]
    ctrl = _mk_summary("control", False, 0, prompts, texts, 15.0, None, None)
    # no response (http 500)
    recs = [_mk_record(i, prompts[i], _mk_chat_resp(texts[i], draft_n=1, draft_acc=1))
            for i in range(3)]
    recs[0] = _mk_record(0, prompts[0], None, http_rc=500, error="HTTP_500")
    spec = evaluate_arm("spec", True, 1, recs,
                        {"draft_tokens": 0, "accepted": 0, "drafts": 0},
                        {"draft_tokens": 2, "accepted": 2, "drafts": 2})
    res = decide_probe1(ctrl, spec, "", "")
    assert res["verdict"] == "FAIL" and any("SPEC_INVALID" in r for r in res["reasons"])
    # bad / short JSON body: extract_chat_text / evaluate_arm rejects
    recs2 = [_mk_record(i, prompts[i], _mk_chat_resp(texts[i], draft_n=1, draft_acc=1))
             for i in range(3)]
    recs2[1] = _mk_record(1, prompts[1], None, http_rc=200, error="BAD_JSON")
    spec2 = evaluate_arm("spec", True, 1, recs2,
                         {"draft_tokens": 0, "accepted": 0, "drafts": 0},
                         {"draft_tokens": 2, "accepted": 2, "drafts": 2})
    res2 = decide_probe1(ctrl, spec2, "", "")
    assert res2["verdict"] == "FAIL"
    for short in ("{", "{}", "not json"):
        try:
            parsed = json.loads(short)
        except Exception:
            parsed = None
        if parsed is not None:
            info, err = extract_chat_text(parsed)
            assert err == "NO_CHOICES", (short, err)


def _st_probe1_fail_empty_text():
    prompts = FIXED_PROMPTS[:3]
    texts = ["a", "  ", "c"]
    ctrl = _mk_summary("control", False, 0, prompts, ["a", "b", "c"], 15.0, None, None)
    spec = _mk_summary("spec", True, 1, prompts, texts, 21.0, 1, 1)
    res = decide_probe1(ctrl, spec, "", _mk_log_text(spec))
    assert res["verdict"] == "FAIL"
    assert any("EMPTY_TEXT" in r for r in res["reasons"]), res["reasons"]
    info, err = extract_chat_text(_mk_chat_resp(""))
    assert info is None and err == "EMPTY_TEXT"


def _st_probe1_fail_metrics_and_log_mismatch():
    prompts = FIXED_PROMPTS[:3]
    texts = ["a", "b", "c"]
    ctrl = _mk_summary("control", False, 0, prompts, texts, 15.0, None, None)
    spec = _mk_summary("spec", True, 1, prompts, texts, 21.0, 2, 1)
    # metrics unavailable
    spec_nm = dict(spec)
    spec_nm["metrics_ok"] = False
    spec_nm["metrics_error"] = "METRICS_UNAVAILABLE:test"
    spec_nm["metrics_delta"] = None
    res = decide_probe1(ctrl, spec_nm, "", _mk_log_text(spec))
    assert res["verdict"] == "FAIL" and any("METRICS_UNAVAILABLE" in r for r in res["reasons"])
    # metric delta mismatch
    spec_bad = dict(spec)
    spec_bad["metrics_delta"] = {"draft_tokens": 5.0, "accepted": 3.0, "drafts": 3.0}
    res2 = decide_probe1(ctrl, spec_bad, "", _mk_log_text(spec))
    assert res2["verdict"] == "FAIL"
    assert any("METRIC_DRAFT_TOKENS_MISMATCH" in r for r in res2["reasons"])
    # log mismatch (missing one line)
    log_lines = _mk_log_text(spec).splitlines()
    res3 = decide_probe1(ctrl, spec, "", "\n".join(log_lines[:-1]) + "\n")
    assert res3["verdict"] == "FAIL"
    assert any("ACCEPTANCE_LOG_COUNT_MISMATCH" in r for r in res3["reasons"])
    # control spec metrics nonzero
    ctrl_bad = dict(ctrl)
    ctrl_bad["metrics_delta"] = {"draft_tokens": 1.0, "accepted": 0.0, "drafts": 0.0}
    res4 = decide_probe1(ctrl_bad, spec, "", _mk_log_text(spec))
    assert res4["verdict"] == "FAIL"
    assert any("CONTROL_SPEC_METRIC_NONZERO" in r for r in res4["reasons"])


def _st_probe1_fail_control_drafts():
    prompt = FIXED_PROMPTS[0]
    rec = _mk_record(0, prompt, _mk_chat_resp("x", draft_n=2, draft_acc=1))
    s = evaluate_arm("control", False, 0, [rec],
                     {"draft_tokens": 0, "accepted": 0, "drafts": 0},
                     {"draft_tokens": 2, "accepted": 1, "drafts": 1})
    assert not s["valid"]
    assert any("CONTROL_HAS_DRAFT_N" in e for e in s["errors"]) or \
        any("CONTROL_HAS_DRAFT_N" in e for e in s["records"][0]["errors"])


def _st_probe2_basic():
    prompts = FIXED_PROMPTS[:4]
    texts = ["p%d" % i for i in range(4)]
    ctrl = _mk_summary("A", False, 0, prompts, texts, 10.0, None, None)
    ctrl2 = _mk_summary("A2", False, 0, prompts, texts, 10.0, None, None)
    spec15 = _mk_summary("B15a", True, 15, prompts, texts, 13.0, 15, 6)
    spec15b = _mk_summary("B15b", True, 15, prompts, texts, 13.0, 15, 6)
    spec7 = _mk_summary("B7a", True, 7, prompts, texts, 11.0, 7, 3)
    spec7b = _mk_summary("B7b", True, 7, prompts, texts, 11.0, 7, 3)
    order = ["A", "B15a", "B7a", "B7b", "B15b", "A2"]
    kinds = {"A": ("control", None), "A2": ("control", None),
             "B15a": ("spec", 15), "B15b": ("spec", 15),
             "B7a": ("spec", 7), "B7b": ("spec", 7)}
    sums = {"A": ctrl, "A2": ctrl2, "B15a": spec15, "B15b": spec15b,
            "B7a": spec7, "B7b": spec7b}
    logs = {lbl: _mk_log_text(s) for lbl, s in sums.items() if lbl.startswith("B")}
    res = decide_probe2(order, kinds, sums, logs, primary_nmax=15, bar_pct=20.0)
    assert res["verdict"] == "PASS", res["lines"]
    assert any("speedup=+30.00%" in l for l in res["lines"]), res["lines"]
    # below bar at nmax=15 -> FAIL
    spec15_slow = _mk_summary("B15a", True, 15, prompts, texts, 11.0, 15, 6)
    spec15b_slow = _mk_summary("B15b", True, 15, prompts, texts, 11.0, 15, 6)
    sums2 = dict(sums)
    sums2["B15a"] = spec15_slow
    sums2["B15b"] = spec15b_slow
    logs2 = {lbl: _mk_log_text(s) for lbl, s in sums2.items() if lbl.startswith("B")}
    res2 = decide_probe2(order, kinds, sums2, logs2, primary_nmax=15, bar_pct=20.0)
    assert res2["verdict"] == "FAIL"
    assert any("SPEEDUP_BELOW_BAR" in r for r in res2["reasons"]), res2["reasons"]
    # value mismatch in one spec arm -> FAIL
    spec15_bad = _mk_summary("B15a", True, 15, prompts, ["diff0"] + texts[1:], 13.0, 15, 6)
    sums3 = dict(sums)
    sums3["B15a"] = spec15_bad
    logs3 = dict(logs)
    logs3["B15a"] = _mk_log_text(spec15_bad)
    res3 = decide_probe2(order, kinds, sums3, logs3, primary_nmax=15, bar_pct=20.0)
    assert res3["verdict"] == "FAIL"
    assert any("VALUE_MISMATCH:B15a" in r for r in res3["reasons"]), res3["reasons"]


def _st_runner_local_http():
    """Exercise run_arm_http + smoke against an in-process mock server."""
    state = {"draft": 0.0, "accepted": 0.0, "drafts": 0.0, "spec": True}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

        def _send(self, code, body, ctype="application/json"):
            raw = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, json.dumps({"status": "ok"}))
            elif self.path == "/v1/models":
                self._send(200, json.dumps({"object": "list", "data": [{"id": "mock"}]}))
            elif self.path == "/metrics":
                txt = _metrics_text("llamacpp", state["draft"], state["accepted"],
                                    state["drafts"])
                self._send(200, txt, "text/plain; version=0.0.4")
            else:
                self._send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            prompt = req["messages"][0]["content"]
            if prompt.startswith("SLEEP"):
                time.sleep(0.5)
            if state["spec"]:
                state["draft"] += 4.0
                state["accepted"] += 2.0
                state["drafts"] += 1.0
                resp = _mk_chat_resp("reply:" + prompt, tps=20.0, draft_n=4, draft_acc=2)
            else:
                resp = _mk_chat_resp("reply:" + prompt, tps=10.0)
            self._send(200, json.dumps(resp))

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            prompts = FIXED_PROMPTS[:MIN_PROMPTS]
            rc = run_arm_http("spec", True, 1, "http://127.0.0.1:%d" % port,
                              td, prompts, 32, 5.0, allow_short_timeout=True)
            assert rc == 0, rc
            s = _load_json(os.path.join(td, "spec_summary.json"))
            assert s["valid"] and s["n_prompts"] == MIN_PROMPTS
            assert s["total_draft_n"] == 4 * MIN_PROMPTS
            assert s["total_draft_n_accepted"] == 2 * MIN_PROMPTS
            assert abs(s["median_tps"] - 20.0) < 1e-9
            assert s["metrics_delta"] == {"draft_tokens": 4.0 * MIN_PROMPTS,
                                          "accepted": 2.0 * MIN_PROMPTS,
                                          "drafts": float(MIN_PROMPTS)}
            assert os.path.exists(os.path.join(td, "spec_p00_response.json"))
            # timeout path: slow prompt + short timeout (allow flag for self-test)
            state["spec"] = False
            rc_to = run_arm_http("to", False, 0, "http://127.0.0.1:%d" % port,
                                 td, ["SLEEP please"], 32, 0.05,
                                 allow_short_timeout=True)
            assert rc_to == 3, rc_to
            assert os.path.exists(os.path.join(td, "to.timeout_hold"))
            # short timeout refused without allow flag
            rc_ref = run_arm_http("ref", False, 0, "http://127.0.0.1:%d" % port,
                                  td, prompts[:1], 32, 5.0, allow_short_timeout=False)
            assert rc_ref == 5, rc_ref
            # smoke command
            ns = argparse.Namespace(base_url="http://127.0.0.1:%d" % port,
                                    outdir=td, max_tokens=8, http_timeout=5.0)
            assert cmd_smoke(ns) == 0
            assert os.path.exists(os.path.join(td, "smoke_response.json"))
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


SELF_TESTS = [
    ("text_non_empty_sha", _st_text_non_empty),
    ("text_empty_rejected", _st_text_empty_rejected),
    ("reasoning_content_combined", _st_reasoning_content),
    ("timings_missing_rejected", _st_timings_missing),
    ("spec_draft_n_zero_rejected", _st_spec_draft_n_zero),
    ("spec_accepted_zero_gate_fail", _st_spec_accepted_zero_gate_fail),
    ("all_accepted_math", _st_all_accepted_math),
    ("partial_acceptance_exact", _st_partial_acceptance_exact),
    ("accepted_gt_draft_rejected", _st_accepted_gt_draft_rejected),
    ("negative_and_zero_rejected", _st_negative_and_zero_rejected),
    ("duplicate_prompt_handling", _st_duplicate_prompt_handling),
    ("metric_suffix_both_prefixes", _st_metric_suffix_both_prefixes),
    ("log_regex_parse", _st_log_regex_parse),
    ("text_compare_sha", _st_text_compare),
    ("median_calculation", _st_median_calculation),
    ("probe1_pass_matrix", _st_probe1_pass),
    ("probe1_fail_missing_timings", _st_probe1_fail_missing_timings),
    ("probe1_fail_no_response_bad_json", _st_probe1_fail_no_response_and_bad_json),
    ("probe1_fail_empty_text", _st_probe1_fail_empty_text),
    ("probe1_fail_metrics_log_mismatch", _st_probe1_fail_metrics_and_log_mismatch),
    ("probe1_fail_control_drafts", _st_probe1_fail_control_drafts),
    ("probe2_basic", _st_probe2_basic),
    ("runner_local_http", _st_runner_local_http),
]


def run_self_tests():
    passed = 0
    total = len(SELF_TESTS)
    for name, fn in SELF_TESTS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report every failure
            print("FAIL %s: %s: %s" % (name, type(exc).__name__, exc))
        else:
            passed += 1
            print("PASS %s" % name)
    print("SELF_TEST %d/%d" % (passed, total))
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(description="h1506/h1507 DFlash2 pilot parser/runner")
    p.add_argument("--self-test", action="store_true",
                   help="run the built-in self-tests and exit")
    sub = p.add_subparsers(dest="cmd")

    pr = sub.add_parser("run", help="drive the prompt set against a running server")
    pr.add_argument("--arm", required=True)
    pr.add_argument("--base-url", required=True)
    pr.add_argument("--outdir", required=True)
    pr.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    pr.add_argument("--http-timeout", type=float, default=DEFAULT_HTTP_TIMEOUT)
    pr.add_argument("--expect-spec", action="store_true")
    pr.add_argument("--nmax", type=int, default=0)
    pr.add_argument("--prompts-file", default=None)
    pr.add_argument("--max-prompts", type=int, default=0)
    pr.add_argument("--allow-short-timeout", action="store_true",
                    help="self-test only: allow --http-timeout < 600")

    ps = sub.add_parser("smoke", help="health + models + one short chat probe")
    ps.add_argument("--base-url", required=True)
    ps.add_argument("--outdir", required=True)
    ps.add_argument("--max-tokens", type=int, default=8)
    ps.add_argument("--http-timeout", type=float, default=120.0)

    pv = sub.add_parser("verdict", help="combine arm summaries + logs into verdicts")
    pv.add_argument("--outdir", required=True)
    pv.add_argument("--mode", required=True, choices=["probe1", "probe2"])
    pv.add_argument("--control", action="append", default=[])
    pv.add_argument("--spec", action="append", default=[],
                    help="LABEL:NMAX (repeatable)")
    pv.add_argument("--order", action="append", default=[])
    pv.add_argument("--server-log", action="append", default=[],
                    help="LABEL=PATH (repeatable)")
    pv.add_argument("--primary-nmax", type=int, default=15)
    pv.add_argument("--bar", type=float, default=20.0)
    pv.add_argument("--min-prompts", type=int, default=MIN_PROMPTS)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_tests()
    if not args.cmd:
        parser.print_help()
        return 2
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "smoke":
        return cmd_smoke(args)
    if args.cmd == "verdict":
        return cmd_verdict(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
