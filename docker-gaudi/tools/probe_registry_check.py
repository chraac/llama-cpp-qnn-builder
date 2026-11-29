#!/usr/bin/env python3
"""probe_registry_check.py -- h247: the gaudi-bringup probe registry validator.

The probe's body table lives in
`ggml/src/ggml-gaudi/tests/probe_bodies.def` (X-macro-included by
`tests/gaudi-bringup.cpp`, so the dispatch and this check read ONE file).
This script ties that registry to the two facts it can drift from:

  A. every registry row's kernel name resolves to a row in
     `kernels/elf_manifest.cmake` (the truth for "does this ELF exist");
  B. every env knob `tests/gaudi-bringup.cpp` actually READS is carried by a
     `${VAR:-}` row in BOTH run services of `docker-compose-run.yml`
     (`gaudi-run` and `gaudi-device`), or is listed in
     `tools/probe_registry_card_only.def` with a reason. A card-only row is
     stale unless the probe READS or SETS (`setenv`) the knob, or a round
     driver names it -- h702: the h667 rung setenv's GGML_GAUDI_BATCH_WAIT /
     _TRACE (the launcher reads them), so a write still counts as touching.

     That file has two row forms:
        NAME | reason                    one knob, exact
        PREFIX* | reason                 a declared class: every knob whose
                                         name starts with PREFIX is card-only.
     A class is allowed only when its prefix matches a knob the probe or a
     round driver actually reads (a class nothing reads is stale), and it never
     licenses a knob a run service forwards (forwarded + classified is still a
     contradiction). This
     is the mechanical half: `GAUDI_MCARR_*` / `GAUDI_MMEMAT_*` / `GAUDI_H628_*`
     grew 21 ad-hoc knobs across three rungs, and a class absorbs the next one
     without another hand row. A knob OUTSIDE every class still fails -- the
     class mechanism narrows, never silences, the check.
  C. every `GGML_GAUDI_*` / `GAUDI_*` (and the band instrument's `BAND_*`) name
     a ROUND probe driver names (`docker-gaudi/h4[5-6][0-9]_probe.sh`, and
     `docker-gaudi/tools/band.sh` once h461 lands) obeys the same
     forwarding/card-only rule. h463 added this because the round's drivers set
     knobs the dev probe never touches; a knob added to a driver and not to the
     compose allowlist is silently dropped by `--env` on the card.
  D. when the band instrument exists, `tools/band.sh` and `tools/band_bar.def`
     exist together and every bar row is `NAME | numeric value | reason`.
     Absent (h461 not run yet) is not an error; half-present is.
  E. (h701) every round-probe driver that INVOKES the `mme_scal_carrier` rung
     also calls `carrier_assert` (from `tools/carrier_env.sh`) before printing
     a verdict. Without it a pristine image / wrong operand pool is
     indistinguishable from a non-retire. A new skipping probe FAILS; the two
     drivers h692 excluded by name (`h627`, `h648`) are legacy WARNs.

A lexical GAUDI_* hit is not a read (h231's caveat): only `getenv`/`env_*`
call sites count, and the constructible `GAUDI_SPMU_EV%u` family is expanded
from its snprintf.

h1124 closed the two warn-only holes h1117 surfaced. `tools/probe_registry_card_only.def`
also carries two annotation tables:
    KERNEL <name> | <bucket> | <reason>   bucket = shipped | optin | test | dead
    LEGACY <name> | <reason>
Every manifest kernel with no PROBE_BODY row must have a KERNEL row, and a
`shipped` row must name its bite (a manifest SIM_TEST, or "test-backend-ops");
every knob the probe reads that only gaudi-device forwards must have a LEGACY
row. An un-annotated one of either is now a hard FAIL -- a genuinely shipped,
unprobed kernel, or a knob the dev reader cannot reach through the service that
runs it, can no longer pass the gate silently.

Exit: 0 = agree, 1 = drift, 2 = the checker could not run.

`--selftest` proves the check is live: it runs this same CLI against a
throwaway copy of the inputs, where a PLANTED bogus probe read, a planted stale
card-only row, a planted round-driver knob nothing forwards, a band script
without its bar file, and (h701) a carrier probe that runs `mme_scal_carrier`
without `carrier_assert` must each produce exit 1. The build gate
(docker-gaudi/check_gates.sh) runs it, so a checker that has gone vacuous —
e.g. one whose read regex stopped matching — fails the build instead of
reporting OK forever.

The two holes h440 once accepted in writing are now closed, not warned (h1124):
  * "N manifest kernel(s) with no probe row": the probe table is a curated
    fixture set, so most remaining ELFs are A/B ablations, test bodies, dead
    registrations, or shipped defaults covered by another bite. Each is now
    CLASSIFIED with a reason in probe_registry_card_only.def (KERNEL rows); an
    un-classified manifest kernel fails.
  * "N probe knob(s) forwarded only by gaudi-device": these predate h247 and are
    diagnostic-rung knobs whose only reader is tests/gaudi-bringup.cpp;
    gaudi-device is the service that runs the probe. Each is annotated (LEGACY
    rows); an un-annotated device-only knob fails. The dangerous direction
    (gaudi-run only) was and remains a hard FAIL.

Usage:
  python3 -I docker-gaudi/tools/probe_registry_check.py [--dev <llama.cpp>]
      [--builder <llama-cpp-qnn-builder>] [--selftest]
"""

import argparse
import glob
import os
import re
import sys

PF_VALUES = {
    "PF_GEMV_PROBE", "PF_GEMV", "PF_SPMU_Q4X", "PF_Q4X_VARIANT",
    "PF_SPMU_Q6K", "PF_Q8_PERF", "PF_SPMU_Q8", "PF_SPMU_MX",
    "PF_FA_KV", "PF_SPMU_FA", "PF_GDN", "PF_STREAM",
}
PB_VALUES = {
    "PB_STREAM", "PB_LANES", "PB_WIDE", "PB_HALFW", "PB_F16",
    "PB_ACC16", "PB_BLK128", "PB_SPLIT1", "PB_NAMED_KERNEL",
}
PR_VALUES = {"PR_NONE", "PR_KROW", "PR_ROW", "PR_KDIM", "PR_WSEL",
             "PR_LDDUMP", "PR_FLAT"}
RUN_SERVICES = ("gaudi-run", "gaudi-device")
FIELDS = 10  # manifest pipe fields

READ_CALL_RE = re.compile(
    r"\b(?:getenv|env_u32|env_u64|env_flag|env_flag_default_on|"
    r"gemv_env_u32|counters_env_u64|s11_kernel_path|stage_env_u64)\s*\(\s*"
    r"\"([A-Z][A-Z0-9_]+)\"")
BODY_RE = re.compile(
    r"^\s*PROBE_BODY\(\s*([A-Za-z0-9_]+)\s*,\s*\"([^\"]+)\"\s*,\s*"
    r"(PF_[A-Z0-9_]+)\s*,\s*([A-Za-z0-9_|]+)\s*,\s*(PR_[A-Z0-9_]+)\s*,\s*"
    r"(\d+)\s*,\s*(\d+)\s*\)")
KNOB_RE = re.compile(
    r"^\s*PROBE_KNOB\(\s*([A-Z0-9_]+)\s*,\s*([A-Za-z0-9_|]+)\s*\)")

# Round probe drivers (h463; widened h483 to h450-h489; h701 to h600-h699;
# h795 to h700-h899). The four-digit h4[5-8]N / h6NN / h7NN / h8NN forms exclude
# the old two-digit h45/h46/h60/h65/h66/h70/h71 session scripts and reach the
# round's h4xx, h6xx, h7xx and h8xx drivers, whose knobs the dev probe never
# reads. h701 added the h6xx glob so the carrier probes (and the
# carrier-assertion rule below, fact E) are scanned instead of audited by hand;
# h795 added h7xx/h8xx for the same reason -- the h772/h780/h781/h782/h788
# drivers were never scanned, so a one-service knob or a carrier probe without
# carrier_assert would have shipped unexamined. The band tool is added when
# h461 lands. BAND_* is included because the band instrument's path knobs are
# read from the environment the same way (and were silently dropped before
# h463's rows).
BUILDER_PROBE_GLOBS = ("h4[5-8][0-9]_probe.sh", "h6[0-9][0-9]_probe.sh",
                       "h7[0-9][0-9]_probe.sh", "h8[0-9][0-9]_probe.sh")
BUILDER_BAND_SCRIPT = os.path.join("tools", "band.sh")
BUILDER_BAND_DEF = os.path.join("tools", "band_bar.def")
# Probe-driver namespace. BAND_* is deliberately NOT here: it is the band
# instrument's namespace (fact C's parenthetical), and the round drivers use
# plain shell locals named BAND_DECODE/BAND_PREFILL (h478:94-95) that are not
# environment knobs. Scanning them as knobs is a false positive.
ROUND_KNOB_RE = re.compile(
    r"\b(GGML_GAUDI_[A-Z0-9_]+|GAUDI_[A-Z0-9_]+)\b")
BAND_KNOB_RE = re.compile(r"\b(BAND_[A-Z0-9_]+)\b")

# E. Carrier-assertion rule (h701). A probe that INVOKES the `mme_scal_carrier`
# rung must call `carrier_assert` (from tools/carrier_env.sh) before its verdict:
# without it a pristine image / a wrong operand pool is indistinguishable from a
# non-retire (h679's MME_CMD 0x0). Probes here predate carrier_env.sh and are
# excluded by NAME with a reason (h692 Outcome) -- they are reported as legacy
# WARNs, never silently passed. Any OTHER probe that runs the carrier without
# asserting is a hard FAIL, which is what makes the guard non-vacuous.
CARRIER_RUNG = "mme_scal_carrier"
CARRIER_ASSERT = "carrier_assert"
LEGACY_CARRIER_PROBES = {
    "h627_probe.sh": "the carrier *development* ladder: no single recorded env "
                     "(its price*/m* arms never seed) -- h692 excluded by name",
    "h648_probe.sh": "a different pool/op experiment (GAUDI_H648_OPS=hlthunk, "
                     "no image by design) -- h692 excluded by name",
    "h749_probe.sh": "bf16 on the carrier (h749): one dtype variable, its env "
                     "set inline and recorded in its own header; it predates "
                     "carrier_assert and its result is superseded by h627/h781 "
                     "-- excluded by name",
}

# Round-driver tokens that name a knob only inside a diagnostic string (a
# `need_edit` note), not an env read; the dev probe does not read them, so they
# are neither forwarded nor classifiable. Legacy -> WARN, never FAIL. (h692's
# manual sweep named this one; the wider h6xx glob surfaced it, h701.)
LEGACY_ROUND_READS = {
    "GGML_GAUDI_MME_SSC": "h606_probe.sh line 96 names it in a `need_edit` "
                          "note; gaudi-bringup.cpp never reads it (h692 sweep)",
}


class CheckError(Exception):
    pass


def read(path):
    return open(path, encoding="utf-8", errors="replace").read()


def strip_comments_c(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def norm_kernel(name):
    """probe/ELF spelling -> manifest NAME (gaudi-kernel-loader strips ggml_)."""
    if name.startswith("ggml_"):
        name = name[5:]
    if name.endswith("_gaudi2"):
        name = name[:-len("_gaudi2")]
    return name


def parse_registry(path):
    bodies, knobs = [], []
    for ln in read(path).splitlines():
        m = BODY_RE.match(ln)
        if m:
            bodies.append({
                "alias": m.group(1), "kernel": m.group(2),
                "fixture": m.group(3),
                "flags": [f for f in m.group(4).split("|") if f and f != "0"],
                "ref": m.group(5), "kind": int(m.group(6)),
                "rows": int(m.group(7)),
            })
            continue
        m = KNOB_RE.match(ln)
        if m:
            knobs.append({"name": m.group(1),
                          "flags": [f for f in m.group(2).split("|")
                                    if f and f != "0"]})
    if not bodies:
        raise CheckError("registry: no PROBE_BODY row in %s" % path)
    return bodies, knobs


def parse_manifest(path):
    """-> ({NAME: SIM_TEST}) -- the manifest rows and each row's kernel sim test.

    Named keys are the ELF base names; the value is field 5 (SIM_TEST): the
    kernels/tests/<t>_test.cpp that instantiates the ELF, or "" when none does.
    h1124 reads the sim-test column so a `shipped` KERNEL annotation can be
    checked against a real kernel-level bite instead of trusted.
    """
    text = read(path)
    m = re.search(r"set\(\s*ELF_MANIFEST_ROWS\b(.*?)\n\)", text, re.S)
    if not m:
        raise CheckError("manifest: set(ELF_MANIFEST_ROWS ...) not found")
    rows = {}
    for raw in re.findall(r'"([^"]*)"', m.group(1)):
        fields = raw.split("|")
        if len(fields) == FIELDS:
            rows[fields[0]] = fields[4]
    if not rows:
        raise CheckError("manifest: no rows in %s" % path)
    return rows


def probe_reads(path):
    text = strip_comments_c(read(path))
    names = set(READ_CALL_RE.findall(text))
    # constructed read: snprintf(nm, ..., "GAUDI_SPMU_EV%u", i) -> _EV0.._EV5
    if re.search(r'"GAUDI_SPMU_EV%u"', text):
        nevents = 6  # SPMU_MAX_COUNTERS clamp in rung_spmu_probe
        names |= {"GAUDI_SPMU_EV%d" % i for i in range(nevents)}
    if not names:
        raise CheckError("probe: no env read call sites found in %s" % path)
    return names


WRITE_CALL_RE = re.compile(
    r"\bsetenv\s*\(\s*\"([A-Z][A-Z0-9_]+)\"")


def probe_writes(path):
    """Names the probe SETS (`setenv`), comment-stripped.

    h702: a card-only knob the probe itself *writes* (e.g. the h667 rung
    setenv's GGML_GAUDI_BATCH_WAIT to drive the launcher's wait mode) is still
    a knob the probe TOUCHES -- it is not stale. This narrows the staleness
    rule only; the forward/read rule below stays read-only (a write is not a
    read a run service must forward).
    """
    return set(WRITE_CALL_RE.findall(strip_comments_c(read(path))))


def parse_compose(path):
    """Return {service: set(env keys)} for the run services."""
    services, current, in_env = {}, None, False
    for ln in read(path).splitlines():
        s = ln.strip()
        m = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", ln)
        if m:
            current, in_env = m.group(1), False
            services.setdefault(current, set())
            continue
        if re.match(r"^    environment:\s*$", ln):
            in_env = True
            continue
        if in_env:
            m = re.match(r"^      ([A-Z][A-Z0-9_]*):", ln)
            if m:
                services[current].add(m.group(1))
            elif ln and not ln.startswith("      "):
                in_env = False
    missing = [svc for svc in RUN_SERVICES if svc not in services]
    if missing:
        raise CheckError("compose: service(s) not found: %s"
                         % ", ".join(missing))
    return services


def parse_card_only(path):
    """-> ({exact knob: reason}, [(prefix, reason)], {kernel: (bucket, reason)},
    {legacy knob: reason}) from the file's four row forms.

    A name ending in `*` declares a prefix class (`GAUDI_MCARR_*` matches every
    name starting `GAUDI_MCARR_`). Everything else with a `NAME | reason` shape
    is an exact knob row. h1124 adds two annotation tables parsed here so they
    live in one hand-edited file:
        KERNEL <name> | <bucket> | <reason>   a manifest kernel's classification
        LEGACY <name> | <reason>              a device-only knob that is a rung
    """
    exact, classes, kernels, legacies = {}, [], {}, {}
    for ln in read(path).splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        fields = [f.strip() for f in ln.split("|")]
        if fields[0].startswith("KERNEL "):
            name = fields[0][len("KERNEL "):].strip()
            if len(fields) != 3 or not name or not fields[1] or not fields[2]:
                raise CheckError("kernel-row: %r is not 'KERNEL name | bucket | "
                                 "reason'" % ln)
            if name in kernels:
                raise CheckError("kernel-row: %s is annotated twice" % name)
            kernels[name] = (fields[1], fields[2])
            continue
        if fields[0].startswith("LEGACY "):
            name = fields[0][len("LEGACY "):].strip()
            if len(fields) != 2 or not name or not fields[1]:
                raise CheckError("legacy-row: %r is not 'LEGACY name | reason'"
                                 % ln)
            if name in legacies:
                raise CheckError("legacy-row: %s is annotated twice" % name)
            legacies[name] = fields[1]
            continue
        name, sep, reason = ln.partition("|")
        name, reason = name.strip(), reason.strip()
        if not sep or not reason:
            raise CheckError("card-only: row %r is not 'NAME | reason'" % ln)
        if name.endswith("*"):
            prefix = name[:-1]
            if not prefix:
                raise CheckError("card-only: row %r has an empty prefix" % ln)
            classes.append((prefix, reason))
        else:
            exact[name] = reason
    return exact, classes, kernels, legacies


def builder_probe_files(bld):
    """The round's probe drivers plus the band tool when it exists."""
    d = os.path.join(bld, "docker-gaudi")
    files = []
    for pat in BUILDER_PROBE_GLOBS:
        files.extend(glob.glob(os.path.join(d, pat)))
    band = os.path.join(d, BUILDER_BAND_SCRIPT)
    if os.path.isfile(band):
        files.append(band)
    return sorted(set(files))


def shell_knobs(path):
    """Every GAUDI name a shell probe names (comment lines are not reads).

    BAND_* is scanned only in the band instrument itself; in the h4xx probe
    drivers a BAND_-shaped name is a shell local, not an environment knob.
    """
    keep = [ln for ln in read(path).splitlines()
            if not ln.lstrip().startswith("#")]
    text = "\n".join(keep)
    names = set(ROUND_KNOB_RE.findall(text))
    # h795: a TRAILING shell comment can hold a bare prefix (h781_probe.sh:61
    # ends `arm_env() { # ... GAUDI_H781_* triple`). A bare prefix is never a
    # knob; drop any name whose last segment is empty rather than teach the
    # scanner to parse shell quoting.
    names = {n for n in names if not n.endswith("_")}
    if os.path.basename(path) == os.path.basename(BUILDER_BAND_SCRIPT):
        names |= set(BAND_KNOB_RE.findall(text))
    return names


def parse_band_def(path):
    """band_bar.def: one bar row per cell.

    Two accepted forms, both ending in a reason/reference:
      NAME | value | reason
      cell | within_sd_pct | between_delta_pct | min_delta_pct | rev | timestamp
    (the h461 instrument writes the six-field form; `min_delta_pct` is the bar)
    """
    rows = {}
    for ln in read(path).splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        fields = [f.strip() for f in s.split("|")]
        if len(fields) == 3:
            name, value = fields[0], fields[1]
            tail_ok = bool(fields[2])
        elif len(fields) == 6:
            name, value = fields[0], fields[3]
            for extra in (fields[1], fields[2], fields[3]):
                try:
                    float(extra.rstrip("%"))
                except ValueError:
                    raise CheckError("band_bar: row %r has a non-numeric value"
                                     % s)
            tail_ok = bool(fields[4]) and bool(fields[5])
        else:
            raise CheckError("band_bar: row %r is neither 'NAME | value | "
                             "reason' nor the six-field bar form" % s)
        try:
            bar = float(value.rstrip("%"))
        except ValueError:
            raise CheckError("band_bar: row %r has a non-numeric value" % s)
        if not name or not tail_ok:
            raise CheckError("band_bar: row %r has no name or no record" % s)
        if bar <= 0.0:
            raise CheckError("band_bar: row %r has a non-positive bar" % s)
        rows[name] = bar
    if not rows:
        raise CheckError("band_bar: no bar rows in %s" % path)
    return rows


def selftest(dev, bld):
    """Plant a bogus knob in a throwaway copy of the inputs and prove exit 1.

    The baseline copy (unplanted) must exit 0; the planted copy must exit 1 and
    name the plant. Runs the real CLI in a subprocess so the gate exercises the
    same entry point CI does.
    """
    import shutil
    import subprocess
    import tempfile

    files = [
        ("dev", os.path.join("ggml", "src", "ggml-gaudi", "tests", "probe_bodies.def")),
        ("dev", os.path.join("ggml", "src", "ggml-gaudi", "tests", "gaudi-bringup.cpp")),
        ("dev", os.path.join("ggml", "src", "ggml-gaudi", "kernels", "elf_manifest.cmake")),
        ("bld", os.path.join("docker-gaudi", "docker-compose-run.yml")),
        ("bld", os.path.join("docker-gaudi", "tools", "probe_registry_card_only.def")),
    ]
    src = {"dev": dev, "bld": bld}
    script = os.path.abspath(__file__)
    failures = []
    with tempfile.TemporaryDirectory(prefix="probe_registry_selftest_") as tmp:
        tdev, tbld = os.path.join(tmp, "dev"), os.path.join(tmp, "bld")
        try:
            for side, rel in files:
                dst = os.path.join(tdev if side == "dev" else tbld, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(os.path.join(src[side], rel), dst)
            # h701: copy EVERY glob (h4xx and h6xx) so the baseline can resolve
            # the h6xx carrier probes' classifications; plant 3 then overwrites
            # h455_probe.sh and plant 5 adds a skipping carrier probe below.
            for pat in BUILDER_PROBE_GLOBS:
                for p in glob.glob(os.path.join(bld, "docker-gaudi", pat)):
                    dst = os.path.join(tbld, "docker-gaudi", os.path.basename(p))
                    shutil.copyfile(p, dst)
        except OSError as e:
            print("probe_registry_check --selftest: setup: %s" % e)
            return 2

        probe = os.path.join(tdev, "ggml", "src", "ggml-gaudi", "tests",
                             "gaudi-bringup.cpp")
        card = os.path.join(tbld, "docker-gaudi", "tools",
                            "probe_registry_card_only.def")

        def run():
            p = subprocess.run([sys.executable, script, "--dev", tdev,
                                "--builder", tbld],
                               capture_output=True, text=True)
            return p.returncode, p.stdout + p.stderr

        code, out = run()
        if code != 0:
            failures.append("baseline copy exited %d (expected 0)" % code)
        else:
            print("  OK      selftest baseline copy exits 0")

        # plant 1: a probe read nothing forwards and nothing classifies
        original = open(probe, encoding="utf-8").read()
        with open(probe, "a", encoding="utf-8") as f:
            f.write('\nstatic const char * _selftest_knob = '
                    'getenv("GAUDI_SELFTEST_BOGUS");\n')
        code, out = run()
        if code != 1 or "GAUDI_SELFTEST_BOGUS" not in out:
            failures.append("planted bogus probe read: exit %d (expected 1 "
                            "naming GAUDI_SELFTEST_BOGUS)" % code)
        else:
            print("  OK      planted bogus probe read exits 1")
        with open(probe, "w", encoding="utf-8") as f:
            f.write(original)

        # plant 2: a card-only row nothing reads (the stale-entry direction)
        original = open(card, encoding="utf-8").read()
        with open(card, "a", encoding="utf-8") as f:
            f.write("\nGAUDI_SELFTEST_STALE | planted stale card-only row\n")
        code, out = run()
        if code != 1 or "GAUDI_SELFTEST_STALE" not in out:
            failures.append("planted stale card-only row: exit %d (expected 1 "
                            "naming GAUDI_SELFTEST_STALE)" % code)
        else:
            print("  OK      planted stale card-only row exits 1")
        with open(card, "w", encoding="utf-8") as f:
            f.write(original)

        # plant 3: a round probe driver names a knob nothing forwards
        round_probe = os.path.join(tbld, "docker-gaudi", "h455_probe.sh")
        with open(round_probe, "w", encoding="utf-8") as f:
            f.write('#!/bin/bash\n: "${GGML_GAUDI_SELFTEST_ROUND_BOGUS:-}"\n')
        code, out = run()
        if code != 1 or "GAUDI_SELFTEST_ROUND_BOGUS" not in out:
            failures.append("planted round-driver knob read: exit %d (expected "
                            "1 naming GAUDI_SELFTEST_ROUND_BOGUS)" % code)
        else:
            print("  OK      planted round-driver knob read exits 1")
        os.remove(round_probe)

        # plant 4: the band script without its bar file
        band = os.path.join(tbld, "docker-gaudi", "tools", "band.sh")
        with open(band, "w", encoding="utf-8") as f:
            f.write("#!/bin/bash\n")
        code, out = run()
        if code != 1 or "band_bar.def" not in out:
            failures.append("band script without band_bar.def: exit %d "
                            "(expected 1 naming band_bar.def)" % code)
        else:
            print("  OK      band script without its bar file exits 1")
        os.remove(band)

        # plant 5 (h701): a probe that runs the carrier and prints a verdict
        # without carrier_assert -- the by-construction dimension fact E pins.
        # A passing plant means the guard pins nothing.
        carrier_plant = os.path.join(tbld, "docker-gaudi",
                                     "h699_probe.sh")
        with open(carrier_plant, "w", encoding="utf-8") as f:
            f.write('#!/bin/bash\n./gaudi-bringup mme_scal_carrier\n'
                    'echo "carrier verdict"\n')
        code, out = run()
        if code != 1 or "h699_probe.sh" not in out \
                or "carrier_assert" not in out:
            failures.append("carrier probe without carrier_assert: exit %d "
                            "(expected 1 naming h699_probe.sh)" % code)
        else:
            print("  OK      carrier probe without carrier_assert exits 1")
        os.remove(carrier_plant)

        # plant 6 (h1124): an un-annotated, unprobed manifest kernel -- the
        # shipped-kernel-with-no-bite hole the registry used to pass silently.
        man_copy = os.path.join(tdev, "ggml", "src", "ggml-gaudi", "kernels",
                                "elf_manifest.cmake")
        original_man = open(man_copy, encoding="utf-8").read()
        planted_man, n_sub = re.subn(
            r"(set\(\s*ELF_MANIFEST_ROWS\b.*?)(\n\))",
            r'\1\n"selftest_shipped_kernel|1|0|-||-1||||0"\2',
            original_man, count=1, flags=re.S)
        if n_sub != 1:
            failures.append("plant 6 setup: ELF_MANIFEST_ROWS block not found")
        else:
            with open(man_copy, "w", encoding="utf-8") as f:
                f.write(planted_man)
            code, out = run()
            if code != 1 or "selftest_shipped_kernel" not in out:
                failures.append("planted un-annotated unprobed kernel: exit %d "
                                "(expected 1 naming selftest_shipped_kernel)"
                                % code)
            else:
                print("  OK      planted un-annotated unprobed kernel exits 1")
            with open(man_copy, "w", encoding="utf-8") as f:
                f.write(original_man)

        # plant 7 (h1124): a knob forwarded only by gaudi-device, un-annotated --
        # the "one service forwards it" hole, now a FAIL instead of a WARN.
        compose_copy = os.path.join(tbld, "docker-gaudi",
                                    "docker-compose-run.yml")
        original_compose = open(compose_copy, encoding="utf-8").read()
        original_probe = open(probe, encoding="utf-8").read()
        try:
            i = original_compose.index("  gaudi-device:")
            j = original_compose.index("    environment:\n", i) \
                + len("    environment:\n")
            planted_compose = (original_compose[:j]
                               + "      GAUDI_SELFTEST_DEVONLY: "
                               "${GAUDI_SELFTEST_DEVONLY:-}\n"
                               + original_compose[j:])
            setup_ok = "GAUDI_SELFTEST_DEVONLY" in planted_compose
        except ValueError:
            setup_ok = False
        if not setup_ok:
            failures.append("plant 7 setup: gaudi-device environment not found")
        else:
            with open(compose_copy, "w", encoding="utf-8") as f:
                f.write(planted_compose)
            with open(probe, "a", encoding="utf-8") as f:
                f.write('\nstatic const char * _selftest_devonly = '
                        'getenv("GAUDI_SELFTEST_DEVONLY");\n')
            code, out = run()
            if code != 1 or "GAUDI_SELFTEST_DEVONLY" not in out:
                failures.append("un-annotated device-only knob: exit %d "
                                "(expected 1 naming GAUDI_SELFTEST_DEVONLY)"
                                % code)
            else:
                print("  OK      un-annotated device-only knob exits 1")
            with open(compose_copy, "w", encoding="utf-8") as f:
                f.write(original_compose)
            with open(probe, "w", encoding="utf-8") as f:
                f.write(original_probe)

        # plant 8 (h1124): a LEGACY row for a knob that is not device-only -- a
        # stale annotation must not stand in for a real forwarding fix.
        original_card = open(card, encoding="utf-8").read()
        with open(card, "a", encoding="utf-8") as f:
            f.write("\nLEGACY GAUDI_SELFTEST_LEGACY_STALE | planted stale "
                    "legacy row\n")
        code, out = run()
        if code != 1 or "GAUDI_SELFTEST_LEGACY_STALE" not in out:
            failures.append("planted stale LEGACY row: exit %d (expected 1 "
                            "naming GAUDI_SELFTEST_LEGACY_STALE)" % code)
        else:
            print("  OK      planted stale LEGACY row exits 1")
        with open(card, "w", encoding="utf-8") as f:
            f.write(original_card)

        code, out = run()
        if code != 0:
            failures.append("restored copy exited %d (expected 0)" % code)
        else:
            print("  OK      restored copy exits 0")

    if failures:
        for f in failures:
            print("  FAIL    %s" % f)
        print("\nSELFTEST FAIL: the registry check no longer catches planted drift")
        return 1
    print("\nSELFTEST OK: planted drift is caught in every direction")
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    builder = os.path.abspath(os.path.join(here, "..", ".."))
    dev_default = os.environ.get(
        "LLAMA_CPP_REPO", os.path.join(os.path.dirname(builder), "llama.cpp"))
    ap.add_argument("--dev", default=dev_default)
    ap.add_argument("--builder", default=builder)
    ap.add_argument("--selftest", action="store_true",
                    help="plant a bogus knob in a copy and require exit 1")
    a = ap.parse_args(argv)

    dev = os.path.abspath(a.dev)
    bld = os.path.abspath(a.builder)
    if a.selftest:
        return selftest(dev, bld)
    reg_path = os.path.join(dev, "ggml", "src", "ggml-gaudi", "tests",
                            "probe_bodies.def")
    probe_path = os.path.join(dev, "ggml", "src", "ggml-gaudi", "tests",
                              "gaudi-bringup.cpp")
    manifest_path = os.path.join(dev, "ggml", "src", "ggml-gaudi", "kernels",
                                 "elf_manifest.cmake")
    compose_path = os.path.join(bld, "docker-gaudi", "docker-compose-run.yml")
    card_path = os.path.join(bld, "docker-gaudi", "tools",
                             "probe_registry_card_only.def")

    errors, warns, infos = [], [], []
    try:
        bodies, knobs = parse_registry(reg_path)
        manifest_rows = parse_manifest(manifest_path)
        manifest = set(manifest_rows)
        reads = probe_reads(probe_path)
        written = probe_writes(probe_path)
        services = parse_compose(compose_path)
        card_only, card_classes, kernel_annot, legacy_annot = \
            parse_card_only(card_path)
        round_files = builder_probe_files(bld)
        round_reads = set()
        for p in round_files:
            round_reads |= shell_knobs(p)
    except CheckError as e:
        print("probe_registry_check: %s" % e)
        return 2
    except OSError as e:
        print("probe_registry_check: %s" % e)
        return 2

    # D. the band instrument: both halves or neither, and a parseable bar file
    band_dir = os.path.join(bld, "docker-gaudi")
    band_script = os.path.join(band_dir, BUILDER_BAND_SCRIPT)
    band_def = os.path.join(band_dir, BUILDER_BAND_DEF)
    has_script = os.path.isfile(band_script)
    has_def = os.path.isfile(band_def)
    band_cells = {}
    if has_script != has_def:
        errors.append("band: %s exists without %s (the instrument cannot "
                      "calibrate from a bar file it does not have)"
                      % ("tools/band.sh" if has_script else "tools/band_bar.def",
                         "tools/band_bar.def" if has_script else "tools/band.sh"))
    elif has_def:
        try:
            band_cells = parse_band_def(band_def)
        except CheckError as e:
            errors.append(str(e))

    all_reads = reads | round_reads

    def class_of(n):
        for prefix, _reason in card_classes:
            if n.startswith(prefix):
                return prefix
        return None

    def classified(n):
        return n in card_only or class_of(n) is not None

    # registry self-checks
    for b in bodies:
        if b["fixture"] not in PF_VALUES:
            errors.append("registry: %s/%s has unknown fixture %s"
                          % (b["fixture"], b["alias"], b["fixture"]))
        if b["ref"] not in PR_VALUES:
            errors.append("registry: %s/%s has unknown ref %s"
                          % (b["fixture"], b["alias"], b["ref"]))
        for f in b["flags"]:
            if f not in PB_VALUES:
                errors.append("registry: %s/%s has unknown flag %s"
                              % (b["fixture"], b["alias"], f))
    for k in knobs:
        for f in k["flags"]:
            if f not in PB_VALUES:
                errors.append("registry: knob %s has unknown flag %s"
                              % (k["name"], f))

    # A. every row's kernel exists in the manifest
    used = set()
    for b in bodies:
        base = norm_kernel(b["kernel"])
        used.add(base)
        if base not in manifest:
            errors.append("table row '%s' -> kernel '%s' (ELF base '%s') has "
                          "no elf_manifest.cmake row"
                          % (b["alias"], b["kernel"], base))
    # C. manifest kernels with no probe row must each be CLASSIFIED (h1124).
    # The probe table is a curated fixture set, so most remaining ELFs are A/B
    # ablations (optin), test bodies, dead registrations, or shipped defaults
    # bitten elsewhere. Each carries a KERNEL row with a reason; an un-annotated
    # one is a silent hole and FAILS. A `shipped` row must name its bite (a
    # manifest SIM_TEST, or the op-level test-backend-ops) so the annotation is
    # not a hiding place.
    unrowed = sorted(manifest - used)
    KBUCKETS = ("shipped", "optin", "test", "dead")
    for n in unrowed:
        if n not in kernel_annot:
            errors.append("manifest kernel %s has no PROBE_BODY row and no KERNEL "
                          "annotation (probe_registry_card_only.def); an "
                          "un-annotated, unprobed kernel is the silent hole "
                          "h1124 closes" % n)
    for n in sorted(kernel_annot):
        bucket, reason = kernel_annot[n]
        if n not in manifest:
            errors.append("KERNEL annotation %s is not an elf_manifest.cmake row "
                          "(stale)" % n)
            continue
        if n in used:
            errors.append("KERNEL annotation %s is already a PROBE_BODY row "
                          "(stale)" % n)
        if bucket not in KBUCKETS:
            errors.append("KERNEL annotation %s has unknown bucket '%s' (want %s)"
                          % (n, bucket, " | ".join(KBUCKETS)))
            continue
        if bucket == "shipped" and not manifest_rows.get(n) \
                and "test-backend-ops" not in reason:
            errors.append("KERNEL annotation %s is bucket `shipped` but names no "
                          "bite (no manifest SIM_TEST and no test-backend-ops in "
                          "the reason) -- a shipped kernel must name its bite"
                          % n)
    if unrowed:
        from collections import Counter
        cnt = Counter(b for b, _r in kernel_annot.values())
        infos.append("%d manifest kernel(s) with no probe row are classified "
                     "(%d shipped / %d opt-in / %d test / %d dead)"
                     % (len(unrowed), cnt["shipped"], cnt["optin"],
                        cnt["test"], cnt["dead"]))

    # B. every probe read is forwarded by a run service or classified card-only.
    # The card path is gaudi-device. A knob in gaudi-run but NOT gaudi-device
    # is the dangerous direction (--env silently drops it on the card), so it
    # fails. The device-only knobs are legacy diagnostic-rung reads: each must be
    # annotated LEGACY (h1124); an un-annotated one fails.
    fwd_any = services["gaudi-run"] | services["gaudi-device"]
    both = services["gaudi-run"] & services["gaudi-device"]
    for n in sorted((services["gaudi-run"] - services["gaudi-device"]) & all_reads):
        errors.append("probe knob %s is forwarded by gaudi-run but not by "
                      "gaudi-device (the card --env drops it)" % n)
    dev_only = sorted((services["gaudi-device"] - services["gaudi-run"]) & all_reads)
    for n in dev_only:
        if n not in legacy_annot:
            errors.append("probe knob %s is forwarded only by gaudi-device and is "
                          "not annotated LEGACY (probe_registry_card_only.def); "
                          "forward it from both services or name the legacy rung"
                          % n)
    for n in sorted(legacy_annot):
        if n not in dev_only:
            errors.append("LEGACY annotation %s is not a device-only forwarded "
                          "probe knob (stale)" % n)
    if dev_only:
        infos.append("%d probe knob(s) forwarded only by gaudi-device are "
                     "annotated legacy rungs (gaudi-bringup-only readers)" %
                     len(dev_only))
    for n in sorted(all_reads):
        if n in fwd_any:
            if classified(n):
                via = ("listed card-only" if n in card_only
                       else "matched by the card-only class %s*" % class_of(n))
                errors.append("%s is forwarded by a run service but also %s "
                              "(stale classification)" % (n, via))
            continue
        if classified(n):
            continue
        # A shell token that names a knob only inside a diagnostic note, and is
        # not a real dev read, is legacy noise from the wider h6xx glob: WARN.
        if n in LEGACY_ROUND_READS and n not in reads:
            warns.append("legacy round-probe token %s is not an env read (%s)"
                         % (n, LEGACY_ROUND_READS[n]))
            continue
        errors.append("probe-read knob %s is neither forwarded by a run "
                      "service nor listed in probe_registry_card_only.def" % n)
    # A card-only row must be a knob the probe READS or SETS, or a round driver
    # names -- else it classifies nothing that exists (stale). h702 widened this
    # from read-only to read-or-set: the h667 rung setenv's GGML_GAUDI_BATCH_WAIT
    # and _TRACE to drive the launcher, so the probe touches them (they are not
    # read, so a write is invisible to `all_reads`).
    touched = all_reads | written
    for n in sorted(set(card_only) - touched):
        errors.append("card-only entry %s is never read or set by the probe "
                      "(stale)" % n)
    # A class that matches no read names a reader that does not exist: stale.
    for prefix, _reason in card_classes:
        if not any(n.startswith(prefix) for n in all_reads):
            errors.append("card-only class %s* matches no knob the probe reads "
                          "(stale class)" % prefix)

    # E. A probe that runs the carrier must assert its recorded env by
    # construction. Strip comment lines (a probe may DESCRIBE the rung without
    # running it) and require carrier_assert in the code before any verdict.
    # The named legacy drivers are WARNs; a new skipping probe is a hard FAIL.
    for p in round_files:
        base = os.path.basename(p)
        code = "\n".join(ln for ln in read(p).splitlines()
                         if not ln.lstrip().startswith("#"))
        if CARRIER_RUNG not in code or CARRIER_ASSERT in code:
            continue
        if base in LEGACY_CARRIER_PROBES:
            warns.append("legacy carrier probe %s runs %s without %s (%s)"
                         % (base, CARRIER_RUNG, CARRIER_ASSERT,
                            LEGACY_CARRIER_PROBES[base]))
        else:
            errors.append("carrier probe %s runs %s but never calls %s (the "
                          "recorded env is unproven; source tools/carrier_env.sh)"
                          % (base, CARRIER_RUNG, CARRIER_ASSERT))

    # D. the split-1 attribute is actually declared on the q8 probe knob
    if not any(k["name"] == "GAUDI_SPMU_Q8_KERNEL" and "PB_SPLIT1" in k["flags"]
               for k in knobs):
        errors.append("registry: GAUDI_SPMU_Q8_KERNEL must carry PB_SPLIT1")
    for b in bodies:
        if "PB_BLK128" in b["flags"] and b["fixture"] != "PF_Q4X_VARIANT":
            errors.append("registry: PB_BLK128 row %s must be PF_Q4X_VARIANT"
                          % b["alias"])
        if "PB_ACC16" in b["flags"] and b["fixture"] != "PF_Q4X_VARIANT":
            errors.append("registry: PB_ACC16 row %s must be PF_Q4X_VARIANT"
                          % b["alias"])

    print("== probe registry check ==")
    print("registry   %s -- %d body rows, %d knob rows"
          % (reg_path, len(bodies), len(knobs)))
    print("manifest   %s -- %d rows" % (manifest_path, len(manifest)))
    print("probe      %s -- %d env reads" % (probe_path, len(reads)))
    print("compose    %s -- gaudi-run %d keys / gaudi-device %d keys"
          % (compose_path, len(services["gaudi-run"]),
             len(services["gaudi-device"])))
    print("builder    %s -- %d round probe script(s), %d env knob(s)"
          % (os.path.join(bld, "docker-gaudi"), len(round_files),
             len(round_reads)))
    if band_cells:
        print("band       %s -- %d cell bar(s) parsed"
              % (band_def, len(band_cells)))
    print("  OK      table rows resolve to manifest ELFs       %d rows"
          % len(bodies))
    print("  OK      probe reads forwarded by a run service    %d forwarded "
          "(%d in both)" % (len(all_reads & fwd_any), len(all_reads & both)))
    print("  OK      probe reads classified card-only          %d classified "
          "(%d exact, %d by %d class prefix(es))"
          % (len([n for n in all_reads if classified(n)]), len(all_reads & set(card_only)),
             len([n for n in all_reads if n not in card_only and class_of(n)]),
             len(card_classes)))
    for w in warns:
        print("  WARN    %s" % w)
    for i in infos:
        print("  NOTE    %s" % i)
    if errors:
        for e in errors:
            print("  FAIL    %s" % e)
        print("\nFAIL: %d disagreement(s)" % len(errors))
        return 1
    print("\nOK: the registry, the manifest and both forwarding services agree")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
