#!/usr/bin/env python3
"""retired_selector_check.py -- h1280: the retired-selector gate.

The stage-probe body selector has ONE source of truth:
`ggml/src/ggml-gaudi/tests/stage-probe-selector.h` accepts only `shuf|bias|xdrow`;
empty, `stage`, `half`, and any staged number are REFUSED (retired at h1265).
This checker flags a LIVE *pass* of a retired selector in the builder scripts --
a token assigned in the environment of a `gaudi-bringup stage_probe` (or
`spmu_probe`) invocation, or wired into one through a `run`/`run_one` helper.
A comment, a log grep, or a kernel-name census list is a *mention*, never a hit.

Rules (the h1280 plan's (a)-(d) plus the empty body):

  a. `GAUDI_STAGE_BODY=<retired literal>`            half|stage|look|const|bf16|<digits>
  b. a `run`/`run_one` call whose body positional arg -- the one a helper wires
     into `GAUDI_STAGE_BODY="$x"` -- is a retired literal or an empty string
  c. `GAUDI_STAGE=<anything>` on a command with no `GAUDI_STAGE_BODY` in the
     same logical statement (the empty body -> refused; a number is a staged ELF)
  d. `GAUDI_SPMU_Q4X_KERNEL=...blk128c4` and any `GGML_GAUDI_Q4_HALF` assignment

Exit: 0 = no live pass, 1 = at least one, 2 = usage/scan error.

`--selftest` plants a `run half 10 10` helper, a literal `GAUDI_STAGE_BODY=stage`,
and a kernel-name census list; it asserts 1 / 1 / 0 so the gate cannot go quiet.
It also proves the refusal-test exemption both ways: a marked `run half` with no
non-zero-rc assertion still exits 1, and a marked refusal test with one exits 0.
"""
import argparse
import glob
import os
import re
import shlex
import shutil
import sys
import tempfile

ACCEPTED_BODY = {"shuf", "bias", "xdrow"}
# h1280 exemption: a line carrying this marker is a DELIBERATE refusal test -- the
# driver asks the selector for a retired name and asserts it refuses. The marker
# must sit on the same line as the assignment, and it only exempts when the
# surrounding block asserts a non-zero rc within the next 12 raw lines (a marker
# alone does not turn a live pass into a mention).
REFUSAL_MARKER = "retired-selector-check: refusal-test"
RC_ASSERT_RE = re.compile(
    r"\brc\b[^\n]{0,60}(?:-ne\s*0|-gt\s*0|!=\s*0|>\s*0)"
    r"|(?:-ne\s*0|-gt\s*0|!=\s*0)[^\n]{0,60}\brc\b"
    r"|\b(?:expect_fail|refus)\w*",
    re.IGNORECASE)
# a retired body literal (the plan's set + any bare stage number)
RETIRED_BODY_RE = re.compile(r"^(half|stage|look|const|bf16|[0-9]+)$")
# call-site fallback labels (an arm name that selects a retired body); bare digits
# are deliberately excluded here -- a helper's other positional args are geometry.
RETIRED_CALL_RE = re.compile(r"^(half|look|const|bf16|stage|stage[0-9]+)$")
KERNEL_RETIRED = "blk128c4"
RETIRED_KNOB = "GGML_GAUDI_Q4_HALF"

_VAL = r'"(?:[^"\\]|\\.)*"|\'[^\']*\'|\$\([^)]*\)|[^\s]+'
KERNEL_ASSIGN_RE = re.compile(r"GAUDI_SPMU_Q4X_KERNEL=(" + _VAL + ")")
BODY_ASSIGN_RE = re.compile(r"GAUDI_STAGE_BODY=(" + _VAL + ")")
STAGE_ASSIGN_RE = re.compile(r"GAUDI_STAGE=(" + _VAL + ")")
LOCAL_PARAM_RE = re.compile(r"\blocal\s+([^\n;]+)")
PARAM_N_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)=\$([0-9]+)\b")


def strip_comment(line):
    """Return the line with an unquoted shell comment removed."""
    out = []
    quote = None
    i = 0
    n = len(line)
    while i < n:
        c = line[i]
        if quote:
            out.append(c)
            if c == "\\" and quote == '"' and i + 1 < n:
                out.append(line[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c in ("'", '"'):
            quote = c
            out.append(c)
            i += 1
            continue
        if c == "#" and (i == 0 or line[i - 1] in " \t"):
            break
        out.append(c)
        i += 1
    return "".join(out)


def paren_balance(text):
    depth = 0
    quote = None
    for c in text:
        if quote:
            if c == quote:
                quote = None
            continue
        if c in ("'", '"'):
            quote = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
    return depth


def logical_lines(path):
    """Yield (start_line_no, joined_text): comments stripped and lines joined across
    a trailing backslash or an unclosed parenthesis (an env array literal)."""
    with open(path, "r", errors="replace") as fh:
        raw = fh.readlines()
    i = 0
    n = len(raw)
    while i < n:
        start = i + 1
        buf = strip_comment(raw[i].rstrip("\n"))
        while True:
            cont = buf.rstrip().endswith("\\")
            if cont:
                buf = buf.rstrip()[:-1]
            if cont or paren_balance(buf) > 0:
                i += 1
                if i >= n:
                    break
                buf += "\n" + strip_comment(raw[i].rstrip("\n"))
                continue
            break
        yield start, buf
        i += 1


def unquote(word):
    w = word.strip()
    if len(w) >= 2 and w[0] == w[-1] and w[0] in ("'", '"'):
        return w[1:-1]
    return w


def word_values(word, consts):
    """Literal values of a shell word (a list), or None if unresolvable."""
    w = unquote(word)
    m = re.fullmatch(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", w)
    if m:
        return consts.get(m.group(1))
    if w.startswith("$") or "$(" in w or "`" in w:
        return None
    return [w]


def collect_consts(lines):
    """`for VAR in a b c` and simple `VAR=literal` -> name -> [words] (best effort)."""
    consts = {}
    for _ln, text in lines:
        for m in re.finditer(r"\bfor\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+([^;]+);", text):
            words = m.group(2).split()
            if words and not any(w.startswith("$") for w in words):
                consts[m.group(1)] = [unquote(w) for w in words]
        m = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)=\"\$\{[^}]*:-\s*([^}]*)\}\"", text)
        if m:
            consts[m.group(1)] = m.group(2).split()
        for m in re.finditer(r"(?:^|\s)([A-Za-z_][A-Za-z0-9_]*)=([A-Za-z0-9_./-]+)(?=\s|$)", text):
            name, val = m.group(1), m.group(2)
            if name.startswith("GAUDI_") or name.startswith("GGML_"):
                continue
            consts.setdefault(name, [val])
    return consts


def scan_functions(path):
    """Map function name -> {"body": text, "params": {var: N}}, using the column-0
    `}` that ends every helper in these drivers (a single-line `say(){...;}` too)."""
    with open(path, "r", errors="replace") as fh:
        raw = fh.readlines()
    funcs = {}
    name_re = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(\)\s*\{")
    i = 0
    n = len(raw)
    while i < n:
        line = strip_comment(raw[i])
        m = name_re.match(line)
        if not m:
            i += 1
            continue
        name = m.group(1)
        body = [line]
        if line.rstrip().endswith("}") and line.count("{") <= line.count("}"):
            j = i + 1
        else:
            j = i + 1
            while j < n and strip_comment(raw[j]).strip() != "}":
                body.append(strip_comment(raw[j]))
                j += 1
                if len(body) > 400:
                    break
            if j < n:
                j += 1  # consume the closing }
        text = "\n".join(body)
        params = {}
        for lm in LOCAL_PARAM_RE.finditer(text):
            for pm in PARAM_N_RE.finditer(lm.group(1)):
                params[pm.group(1)] = int(pm.group(2))
        funcs[name] = {"body": text, "params": params}
        i = j
    return funcs


def var_index(word, params):
    w = word.strip().strip("\"'")
    vm = re.fullmatch(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", w)
    return params.get(vm.group(1)) if vm else None


def helper_indices(info):
    """Return (body_idx, unres, stage_idx) for a helper.

    body_idx : $N wired into `GAUDI_STAGE_BODY="$var"` (the body argument).
    unres    : True when that var is assigned by a case, not a parameter.
    stage_idx: $N wired into a *body-less* `GAUDI_STAGE="$var"` (the body arg,
               e.g. h1224/h1225/h1220 select by stage number).
    """
    body_idx = None
    unres = False
    stage_idx = None
    for rawline in info["body"].split("\n"):
        m = BODY_ASSIGN_RE.search(rawline)
        if m:
            vm = re.fullmatch(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", unquote(m.group(1)))
            if vm:
                n = info["params"].get(vm.group(1))
                if n is not None:
                    body_idx = n
                else:
                    unres = True
        if "GAUDI_STAGE_BODY" not in rawline:
            for sm in STAGE_ASSIGN_RE.finditer(rawline):
                n = var_index(sm.group(1), info["params"])
                if n is not None:
                    stage_idx = n
    return body_idx, unres, stage_idx


def marker_context(path):
    """line_no -> True when that raw line carries REFUSAL_MARKER AND the block
    it opens asserts a non-zero rc (or calls an expect_fail/refus helper) within
    the next 12 raw lines. The marker must be on the assignment's own line."""
    with open(path, "r", errors="replace") as fh:
        raw = fh.readlines()
    out = {}
    for i, line in enumerate(raw):
        if REFUSAL_MARKER not in line:
            continue
        window = raw[i + 1:i + 13]
        out[i + 1] = any(RC_ASSERT_RE.search(w) for w in window)
    return out


def scan_file(path):
    findings = []
    lines = list(logical_lines(path))
    consts = collect_consts(lines)
    funcs = scan_functions(path)
    hinfo = {name: helper_indices(info) for name, info in funcs.items()}
    exempt = marker_context(path)

    def add(ln, why):
        # h1280: a deliberate refusal-test mention (marker + a non-zero-rc
        # assertion nearby) is not a live pass.
        if not exempt.get(ln):
            findings.append((ln, why))

    for ln, text in lines:
        # (d) retired SPMU kernel name
        for m in KERNEL_ASSIGN_RE.finditer(text):
            vals = word_values(m.group(1), consts)
            if vals and any(KERNEL_RETIRED in v for v in vals):
                add(ln, "GAUDI_SPMU_Q4X_KERNEL names retired " + KERNEL_RETIRED)
        # (d) the retired half knob (an assignment, never a comment -- stripped)
        if re.search(r"\b" + RETIRED_KNOB + r"=", text):
            add(ln, RETIRED_KNOB + "= (retired half-body knob)")
        # (a) a literal retired GAUDI_STAGE_BODY
        for m in BODY_ASSIGN_RE.finditer(text):
            vals = word_values(m.group(1), consts)
            if vals is not None and any(RETIRED_BODY_RE.match(v) for v in vals):
                add(ln, "GAUDI_STAGE_BODY=" + ",".join(vals) + " (retired body)")
        # (c) GAUDI_STAGE with no GAUDI_STAGE_BODY on the same logical statement
        if "GAUDI_STAGE_BODY" not in text and STAGE_ASSIGN_RE.search(text):
            add(ln, "GAUDI_STAGE with no GAUDI_STAGE_BODY (empty body refused)")
        # (b) a helper call whose body argument is retired or empty
        call = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+(.*)$", text)
        if not call:
            continue
        fname, argtext = call.group(1), call.group(2)
        if fname not in funcs or "GAUDI_STAGE_BODY" not in funcs[fname]["body"]:
            continue
        try:
            args = shlex.split(argtext, posix=True)
        except ValueError:
            continue
        body_idx, unres, stage_idx = hinfo[fname]
        idx = body_idx if body_idx is not None else stage_idx
        if idx is not None and 1 <= idx <= len(args):
            arg = args[idx - 1]
            vals = word_values(arg, consts)
            if arg == "":
                add(ln, "%s body arg #%d is empty (retired)" % (fname, idx))
            elif vals is not None and any(RETIRED_BODY_RE.match(v) for v in vals):
                add(ln, "%s body arg #%d=%s (retired)" % (fname, idx, ",".join(vals)))
        elif unres:
            # body wired through a case-assigned var; fall back to an arm label in
            # the call, e.g. `run stage3 ...` (resolving a `for b in ...` list).
            hit = []
            for a in args:
                vals = word_values(a, consts)
                if vals:
                    hit.extend(v for v in vals if RETIRED_CALL_RE.match(v))
            if hit:
                add(ln, "%s arm '%s' (retired body)" % (fname, hit[0]))
    return findings


def iter_scripts(root):
    seen = []
    for pattern in (os.path.join(root, "*.sh"), os.path.join(root, "tools", "*.sh")):
        seen.extend(sorted(glob.glob(pattern)))
    return seen


def run_check(root, quiet_ok=False):
    scripts = iter_scripts(root)
    if not scripts:
        print("retired_selector_check: no *.sh under %s" % root, file=sys.stderr)
        return 2
    total = 0
    for path in scripts:
        for ln, why in scan_file(path):
            print("%s:%d: %s" % (os.path.relpath(path, root), ln, why))
            total += 1
    if total:
        print("retired_selector_check: FAIL -- %d live retired-selector pass(es)" % total)
        return 1
    if not quiet_ok:
        print("retired_selector_check: OK -- 0 live retired-selector passes (%d scripts)" % len(scripts))
    return 0


def selftest():
    ok = 0
    tmp = tempfile.mkdtemp(prefix="retired_sel_")
    try:
        d1 = os.path.join(tmp, "plant_run_half")
        os.makedirs(d1)
        with open(os.path.join(d1, "driver.sh"), "w") as fh:
            fh.write("#!/bin/bash\n"
                     "run() { # body parts mask\n"
                     "    local body=$1 parts=$2 mask=$3\n"
                     "    env GAUDI_STAGE=4 GAUDI_STAGE_BODY=\"$body\" GAUDI_STAGE_PARTS=\"$parts\" \\\n"
                     "        ./gaudi-bringup stage_probe\n"
                     "}\n"
                     "run half 10 10\n")
        rc = run_check(d1, quiet_ok=True)
        if rc != 1:
            print("selftest: planted 'run half 10 10' did not exit 1 (got %d)" % rc, file=sys.stderr)
            ok = 1
        d2 = os.path.join(tmp, "plant_stage")
        os.makedirs(d2)
        with open(os.path.join(d2, "driver.sh"), "w") as fh:
            fh.write("#!/bin/bash\n"
                     "env GAUDI_STAGE=4 GAUDI_STAGE_BODY=stage ./gaudi-bringup stage_probe\n")
        rc = run_check(d2, quiet_ok=True)
        if rc != 1:
            print("selftest: planted 'GAUDI_STAGE_BODY=stage' did not exit 1 (got %d)" % rc, file=sys.stderr)
            ok = 1
        d3 = os.path.join(tmp, "plant_census")
        os.makedirs(d3)
        with open(os.path.join(d3, "driver.sh"), "w") as fh:
            fh.write("#!/bin/bash\n"
                     "# a census of kernel names, not a selector\n"
                     "for n in blk128bias_xr blk128shuf_xr blk128shuf_rot blk128bias blk128half lanes_gu bias; do\n"
                     "    echo \"$n\"\n"
                     "done\n")
        rc = run_check(d3, quiet_ok=True)
        if rc != 0:
            print("selftest: the census list was flagged (got %d), it is a mention" % rc, file=sys.stderr)
            ok = 1
        # (a) the marker alone does NOT exempt: a live `run half` carrying it with
        #     no non-zero-rc assertion nearby is still a pass.
        d4 = os.path.join(tmp, "plant_marker_no_context")
        os.makedirs(d4)
        with open(os.path.join(d4, "driver.sh"), "w") as fh:
            fh.write("#!/bin/bash\n"
                     "run() { # body parts mask\n"
                     "    local body=$1 parts=$2 mask=$3\n"
                     "    env GAUDI_STAGE=4 GAUDI_STAGE_BODY=\"$body\" GAUDI_STAGE_PARTS=\"$parts\" \\\n"
                     "        ./gaudi-bringup stage_probe\n"
                     "}\n"
                     "run half 10 10  # retired-selector-check: refusal-test\n")
        rc = run_check(d4, quiet_ok=True)
        if rc != 1:
            print("selftest: a marked 'run half' without a non-zero-rc assertion did not exit 1 "
                  "(got %d) -- the marker is not an unconditional exemption" % rc, file=sys.stderr)
            ok = 1
        # (b) a deliberate refusal test -- marker + the selector-refused assertion --
        #     is a mention and passes.
        d5 = os.path.join(tmp, "plant_marker_context")
        os.makedirs(d5)
        with open(os.path.join(d5, "driver.sh"), "w") as fh:
            fh.write("#!/bin/bash\n"
                     "run() { # body parts mask\n"
                     "    local body=$1 parts=$2 mask=$3\n"
                     "    env GAUDI_STAGE=4 GAUDI_STAGE_BODY=\"$body\" GAUDI_STAGE_PARTS=\"$parts\" \\\n"
                     "        ./gaudi-bringup stage_probe\n"
                     "}\n"
                     "# the DELIBERATE refusal test: the selector must refuse the retired body\n"
                     "run half 10 10  # retired-selector-check: refusal-test\n"
                     "rc=$?\n"
                     "[ \"$rc\" -ne 0 ] || { echo 'accepted a retired body'; exit 1; }\n")
        rc = run_check(d5, quiet_ok=True)
        if rc != 0:
            print("selftest: a marked refusal test with a non-zero-rc assertion was flagged "
                  "(got %d), it is a mention" % rc, file=sys.stderr)
            ok = 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if ok:
        print("selftest: FAIL", file=sys.stderr)
        return 1
    print("selftest: PASS (run half -> 1, GAUDI_STAGE_BODY=stage -> 1, census -> 0, "
          "marked run half without rc assertion -> 1, marked refusal test -> 0)")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description="h1280 retired-selector gate")
    ap.add_argument("--root", default=None, help="docker-gaudi dir to scan (default: parent of tools/)")
    ap.add_argument("--selftest", action="store_true", help="run the three plants")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    root = args.root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return run_check(root)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
