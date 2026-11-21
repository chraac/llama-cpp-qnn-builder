#!/usr/bin/env python3
"""knob_inventory.py -- h489: the one classified inventory of backend knobs.

The backend has accumulated env knobs faster than the compose forwarding
surface has tracked them. This tool reads FOUR sources and joins them:

  A. the backend's read sites -- every env READ helper call with a GAUDI
     literal, in `ggml/src/ggml-gaudi` (`.cpp/.h/.hpp/.cc`), EXCLUDING the
     vendored `vendor/` MME tree (its reads are the vendor's, not our
     forwarding surface -- h702). It distinguishes
     the shipped runtime (non-test sources) from the probe/test-only surface
     (`tests/`, `test_stubs/`). It ALSO records the writers (`setenv` /
     `unsetenv` / the test `env` RAII-guard) and the broad `GGML_GAUDI_*`
     identifier set (comment-stripped, so a brace-splat comment is not a knob).
  B. the builder drivers/tools (`docker-gaudi/*.sh|*.py`,
     `docker-gaudi/tools/*.sh|*.py`, `h4*_probe.sh`) -- a knob named by a
     driver is a reader even if the backend never reads it.
  C. `docker-compose-run.yml`, per service (`gaudi-run`, `gaudi-device`).
  D. the two classification allowlists: `probe_registry_card_only.def`
     (probe knobs) and `ENV_UNFORWARDED_OK` in `kernels/elf_manifest.cmake`
     (compile-time / deliberately-unforwarded knobs).

Every knob name gets exactly one class:

  shipped    read by the runtime, forwarded by BOTH services, default ON
  opt-in     read by the runtime, forwarded by BOTH services, default OFF
  probe-only read only by the test/probe surface or a builder driver, or
             classified card-only; may be forwarded by one service only
  dead       forwarded by compose, read by nothing anywhere
  missing    read by the runtime, forwarded by neither service, not card-only

`--check` enforces the three directions that matter (exit 0 clean, 1 drift):
  (a) MISSING  a runtime read with no compose row and no card-only reason
  (b) DEAD     a GAUDI compose row with no reader anywhere
  (c) ONESVC   a runtime read forwarded by only ONE of the two services
               (the dangerous direction: `--env` silently drops it on the
               other service)
`--selftest` plants one defect of each kind into a throwaway tree and proves
each produces exit 1 -- a checker that cannot fail is worse than none.

`--places` audits the two ELF-registration places the manifest checker does
NOT cover (`tests/probe_bodies.def` and `gaudi-launch-mock.cpp`) against
`elf_manifest.cmake`; elf_manifest_check.py covers the other nine (P1-P11).

Usage:
  python3 -I docker-gaudi/tools/knob_inventory.py [--dev ../llama.cpp]
      [--builder .] [--csv] [--check] [--selftest] [--places]
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile

# --- read / write helpers -------------------------------------------------
# The backend does not use bare getenv for everything: env_on/env_off carry
# the compose empty-string convention, and env_u32/env_flag/timeout_from_env
# etc. are the typed wrappers. A getenv-only scan undercounts the read surface
# (the h489 finding): ~400 literal reads go through these helpers.
READ_HELPERS = {
    "getenv", "env_on", "env_off", "env_u32", "env_u64", "env_flag",
    "env_flag_default_on", "gemv_env_u32", "s11_kernel_path",
    "counters_env_u64", "timeout_from_env", "probe_knob_has_flag",
}
WRITE_HELPERS = {"setenv", "unsetenv", "putenv", "env"}
# Default-ON helpers: env_off() detects the explicit off arm (read as
# `!env_off(...)`); env_flag_default_on() is named for its default.
DEFAULT_ON_HELPERS = {"env_off", "env_flag_default_on"}

CALL_RE = re.compile(
    r'\b([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*"([A-Z0-9_]*GAUDI[A-Z0-9_]*)"'
    r'\s*(?:,\s*([^)]*))?\)')
KNOB_ID_RE = re.compile(r"\bGGML_GAUDI_[A-Z0-9_]+\b")
KNOB_TOKEN_RE = re.compile(r"\b((?:GGML_)?GAUDI_[A-Z0-9_]+)\b")
COMPOSE_SVC_RE = re.compile(r"^  ([a-z0-9-]+):\s*$")
COMPOSE_ROW_RE = re.compile(r"^\s+([A-Z][A-Z0-9_]+):\s*\$\{")
MANIFEST_ROW_RE = re.compile(r'^\s*"([^"|]+)\|', re.M)
BODY_RE = re.compile(r'PROBE_BODY\(\s*[A-Za-z0-9_]+\s*,\s*"([^"]+)"')
MOCK_NAME_RE = re.compile(r'strcmp\s*\(\s*d\.kernel_name\s*,\s*"([^"]+)"\s*\)')

RUN_SERVICES = ("gaudi-run", "gaudi-device")
SRC_EXT = (".cpp", ".h", ".hpp", ".cc")

# Names that are compose/service controls, not backend knobs. Scoped out of
# the knob universe so a control var is never reported dead.
NON_KNOB = {"TPC_RUNNER"}


class CheckError(Exception):
    pass


def read(path):
    return open(path, encoding="utf-8", errors="replace").read()


def strip_comments_c(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def is_knob(name):
    if name in NON_KNOB:
        return False
    if name.endswith("_"):        # a string-concatenation fragment
        return False
    return name.startswith("GGML_GAUDI_") or name.startswith("GAUDI_")


def norm_kernel(name):
    if name.startswith("ggml_"):
        name = name[5:]
    if name.endswith("_gaudi2"):
        name = name[:-len("_gaudi2")]
    return name


def git_rev(path):
    try:
        return subprocess.check_output(
            ["git", "-C", path, "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "?"


# --------------------------------------------------------------------------
# source readers
# --------------------------------------------------------------------------
def scan_backend(dev):
    """Return (runtime, test, ident, writer) maps.

    runtime/test: {name: [ {file, helper, default} ]}
    ident:   set of broad GGML identifiers (comment-stripped)
    writer:  {name: [file]}
    """
    root = os.path.join(dev, "ggml", "src", "ggml-gaudi")
    runtime, test, writer = {}, {}, {}
    ident = set()
    for dirpath, dirs, files in os.walk(root):
        # `vendor/` is the vendored MME (Intel Synapse) tree. Its only env
        # read is the vendor's GAUDI_DEBUG_SKIP_LINEAR_RANGES
        # (mme/mme/src/gaudi/mme_agu_stat.cpp); the manifest records it as NOT
        # a seam (h629). It is the vendor's knob, not ours: excluded so it is
        # never reported MISSING and is never forwarded (h702).
        dirs[:] = [d for d in dirs if d not in (".git", "build", "vendor")]
        for fn in files:
            if not fn.endswith(SRC_EXT):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            clean = strip_comments_c(read(path))
            ident |= set(KNOB_ID_RE.findall(clean))
            is_test = rel.startswith("tests/") or rel.startswith("test_stubs/")
            for helper, name, dflt in CALL_RE.findall(clean):
                if helper in READ_HELPERS:
                    site = {"file": rel, "helper": helper,
                            "default": (dflt or "").strip()}
                    (test if is_test else runtime).setdefault(name, []).append(site)
                elif helper in WRITE_HELPERS:
                    writer.setdefault(name, []).append(rel)
    return runtime, test, ident, writer


def scan_builder(builder, dev):
    """Return the set of knob names a builder driver/tool names."""
    pats = ["docker-gaudi/*.sh", "docker-gaudi/*.py",
            "docker-gaudi/tools/*.sh", "docker-gaudi/tools/*.py",
            "h4*_probe.sh"]
    self_path = os.path.abspath(__file__)
    names = set()
    for p in pats:
        for path in glob.glob(os.path.join(builder, p)):
            if os.path.abspath(path) == self_path:
                continue
            try:
                names |= set(KNOB_TOKEN_RE.findall(read(path)))
            except OSError:
                pass
    return names


def scan_compose(builder):
    """Return {service: set(names)} for both forwarding services."""
    path = os.path.join(builder, "docker-gaudi", "docker-compose-run.yml")
    svc = None
    out = {}
    for ln in read(path).splitlines():
        m = COMPOSE_SVC_RE.match(ln)
        if m:
            svc = m.group(1)
            continue
        m = COMPOSE_ROW_RE.match(ln)
        if m and svc:
            out.setdefault(svc, set()).add(m.group(1))
    return out


def scan_card_only(builder):
    path = os.path.join(builder, "docker-gaudi", "tools",
                        "probe_registry_card_only.def")
    out = set()
    if not os.path.isfile(path):
        return out
    for ln in read(path).splitlines():
        ln = ln.split("#", 1)[0]
        m = re.match(r"\s*([A-Z0-9_]+)\s*\|", ln)
        if m:
            out.add(m.group(1))
    return out


def scan_unforwarded_ok(dev):
    path = os.path.join(dev, "ggml", "src", "ggml-gaudi", "kernels",
                        "elf_manifest.cmake")
    text = read(path)
    m = re.search(r"set\(\s*ENV_UNFORWARDED_OK\b(.*?)\n\)", text, re.S)
    if not m:
        return set()
    return {raw.split("|")[0].strip()
            for raw in re.findall(r'"([^"]*)"', m.group(1))}


# --------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------
class Model:
    def __init__(self, dev, builder):
        self.dev = dev
        self.builder = builder
        self.runtime, self.test, self.ident, self.writer = scan_backend(dev)
        self.builder_refs = scan_builder(builder, dev)
        self.compose = scan_compose(builder)
        self.card_only = scan_card_only(builder)
        self.ufo = scan_unforwarded_ok(dev)
        self.run = self.compose.get("gaudi-run", set())
        self.device = self.compose.get("gaudi-device", set())
        self.forwarded = self.run | self.device
        self.readers_any = (set(self.runtime) | set(self.test)
                            | self.ident | self.builder_refs)

    # -- classification helpers --
    def default_of(self, name):
        sites = self.runtime.get(name) or self.test.get(name) or []
        for s in sites:
            h, d = s["helper"], s["default"]
            if h in DEFAULT_ON_HELPERS:
                return "ON"
            if h in ("env_on", "env_flag", "getenv", "probe_knob_has_flag"):
                return "OFF(presence)"
            if h in ("env_u32", "env_u64", "gemv_env_u32",
                     "counters_env_u64", "timeout_from_env"):
                return d if d else "0"
            if h in ("s11_kernel_path",):
                return d if d else "OFF"
        return "?"

    def is_shipped(self, name):
        return self.default_of(name) in ("ON", "ON(explicit)")

    def services_of(self, name):
        a, b = name in self.run, name in self.device
        if a and b:
            return "both"
        if a:
            return "gaudi-run"
        if b:
            return "gaudi-device"
        return "-"

    def classify(self, name):
        fwd = name in self.forwarded
        rt = name in self.runtime
        if fwd:
            if name not in self.readers_any:
                return "dead"
            if rt:
                return "shipped" if self.is_shipped(name) else "opt-in"
            return "probe-only"
        # not forwarded
        if name in self.card_only or name in self.ufo:
            return "probe-only"
        if rt:
            return "missing"
        return "probe-only"

    def universe(self):
        names = set(self.runtime) | set(self.test) | set(self.ident)
        names |= self.builder_refs | self.forwarded
        return {n for n in names if is_knob(n)}

    # -- the checked rules --
    def check(self):
        errors = []
        # (a) a runtime read with no compose row and no card-only reason
        for n in sorted(set(self.runtime) - self.forwarded
                        - self.card_only - self.ufo):
            if is_knob(n):
                errors.append(("MISSING", n,
                               "runtime read not forwarded and not card-only"))
        # (b) a compose row with no reader anywhere
        for n in sorted(self.forwarded - self.readers_any):
            if is_knob(n):
                errors.append(("DEAD", n,
                               "forwarded by compose but no reader anywhere"))
        # (c) a runtime read forwarded by only one service
        for n in sorted((set(self.runtime) & self.forwarded)
                        - (self.run & self.device)):
            if is_knob(n):
                errors.append(("ONESVC", n,
                               "runtime read forwarded by only %s"
                               % self.services_of(n)))
        return errors

    def census(self):
        rt = {n for n in self.runtime if is_knob(n)}
        return {
            "read_runtime": len(rt),
            "read_test": len({n for n in self.test if is_knob(n)}),
            "read_all": len(rt | {n for n in self.test if is_knob(n)}
                           | {n for n in self.ident if is_knob(n)}),
            "compose_rows": len([n for n in self.forwarded if is_knob(n)]),
            "compose_run": len([n for n in self.run if is_knob(n)]),
            "compose_device": len([n for n in self.device if is_knob(n)]),
            "both": len({n for n in (self.run & self.device) if is_knob(n)}),
            "read_not_forwarded": len(rt - self.forwarded),
            "forwarded_not_runtime": len(
                {n for n in self.forwarded - rt if is_knob(n)}),
        }

    def rows(self):
        out = []
        for n in sorted(self.universe()):
            sites = self.runtime.get(n) or self.test.get(n) or []
            readers = sorted({s["file"] for s in sites})
            if n in self.builder_refs and not readers:
                readers = ["(builder driver/tool)"]
            if n in self.ident and not readers:
                readers = ["(compile-time identifier)"]
            writers = sorted(set(self.writer.get(n, [])))
            out.append({
                "name": n,
                "readers": ",".join(readers[:4]) or "-",
                "writers": ",".join(writers[:4]) or "-",
                "default": self.default_of(n),
                "class": self.classify(n),
                "services": self.services_of(n),
            })
        return out


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------
def print_census(m, dev, builder):
    c = m.census()
    print("== knob census (dev %s / builder %s) ==" %
          (git_rev(dev), git_rev(builder)))
    print("  runtime reads......... %d" % c["read_runtime"])
    print("  test-only reads....... %d" % c["read_test"])
    print("  read (union, broad id) %d" % c["read_all"])
    print("  compose rows.......... %d  (gaudi-run %d, gaudi-device %d, "
          "both %d)" % (c["compose_rows"], c["compose_run"],
                        c["compose_device"], c["both"]))
    print("  read not forwarded.... %d" % c["read_not_forwarded"])
    print("  forwarded not runtime. %d" % c["forwarded_not_runtime"])
    rows = m.rows()
    counts = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    print("  classes............... " +
          ", ".join("%s=%d" % (k, counts[k]) for k in sorted(counts)))
    return rows, counts


def emit_csv(rows):
    print("name|reader(s)|writer(s)|default|class|services|rev")
    for r in rows:
        print("|".join([r["name"], r["readers"], r["writers"],
                        r["default"], r["class"], r["services"], "h489"]))


# --------------------------------------------------------------------------
# --places: the two manifest places elf_manifest_check does not reach
# --------------------------------------------------------------------------
def check_places(m):
    kroot = os.path.join(m.dev, "ggml", "src", "ggml-gaudi")
    places = [
        ("P1  kernels/CMakeLists.txt list A",
         os.path.join(kroot, "kernels", "CMakeLists.txt")),
        ("P2  kernels/CMakeLists.txt list B",
         os.path.join(kroot, "kernels", "CMakeLists.txt")),
        ("P3  glue entry_points.hpp",
         os.path.join(kroot, "kernels", "glue", "entry_points.hpp")),
        ("P4-6 glue entry_points.cpp",
         os.path.join(kroot, "kernels", "glue", "entry_points.cpp")),
        ("P7  glue kernel_blobs.h",
         os.path.join(kroot, "kernels", "glue", "kernel_blobs.h")),
        ("P11 spill_budgets.cmake",
         os.path.join(kroot, "kernels", "spill_budgets.cmake")),
        ("P8  build_in_container.sh",
         os.path.join(m.builder, "docker-gaudi", "build_in_container.sh")),
        ("--  tests/probe_bodies.def",
         os.path.join(kroot, "tests", "probe_bodies.def")),
        ("--  gaudi-launch-mock.cpp",
         os.path.join(kroot, "gaudi-launch-mock.cpp")),
        ("--  kernels/elf_manifest.cmake",
         os.path.join(kroot, "kernels", "elf_manifest.cmake")),
    ]
    bad = 0
    for label, path in places:
        if not os.path.isfile(path):
            print("  FAIL  %-38s missing" % label)
            bad += 1
        else:
            print("  OK    %-38s present" % label)
    # the two places elf_manifest_check.py does NOT parse: assert their names
    # resolve to manifest rows.
    manifest = {r for r in MANIFEST_ROW_RE.findall(
        read(os.path.join(kroot, "kernels", "elf_manifest.cmake")))}
    mock = {norm_kernel(n) for n in MOCK_NAME_RE.findall(
        read(os.path.join(kroot, "gaudi-launch-mock.cpp")))}
    unres = sorted(mock - manifest)
    if unres:
        print("  FAIL  launcher mock names not in manifest: %s" % unres)
        bad += 1
    else:
        print("  OK    launcher-mock dispatch names resolve (%d)" % len(mock))
    bodies = {norm_kernel(n) for n in BODY_RE.findall(
        read(os.path.join(kroot, "tests", "probe_bodies.def")))}
    unres = sorted(bodies - manifest)
    if unres:
        print("  FAIL  probe_bodies.def kernels not in manifest: %s" % unres)
        bad += 1
    else:
        print("  OK    probe_bodies.def kernels resolve (%d)" % len(bodies))
    return 0 if bad == 0 else 1


# --------------------------------------------------------------------------
# --selftest: plant one defect of each kind, prove each exits 1
# --------------------------------------------------------------------------
def _write_tree(root, compose_extra=(), rt_extra="", probe_extra=""):
    g = os.path.join(root, "dev", "ggml", "src", "ggml-gaudi")
    os.makedirs(os.path.join(g, "tests"), exist_ok=True)
    os.makedirs(os.path.join(g, "kernels"), exist_ok=True)
    os.makedirs(os.path.join(root, "builder", "docker-gaudi", "tools"),
                exist_ok=True)
    open(os.path.join(g, "rt.cpp"), "w").write(
        'void f(){ (void)getenv("GGML_GAUDI_BASE");\n' + rt_extra + "}\n")
    open(os.path.join(g, "tests", "probe.cpp"), "w").write(
        'void p(){ (void)env_flag("GAUDI_PROBE_BASE");\n' + probe_extra + "}\n")
    open(os.path.join(g, "kernels", "elf_manifest.cmake"), "w").write(
        "set(ENV_UNFORWARDED_OK\n)\n")
    rows_run = ["      GGML_GAUDI_BASE: ${GGML_GAUDI_BASE:-}"]
    rows_dev = ["      GGML_GAUDI_BASE: ${GGML_GAUDI_BASE:-}"]
    for svc, row in compose_extra:
        (rows_run if svc == "gaudi-run" else rows_dev).append("      " + row)
    open(os.path.join(root, "builder", "docker-gaudi",
                      "docker-compose-run.yml"), "w").write(
        "services:\n  gaudi-run:\n    environment:\n" + "\n".join(rows_run) +
        "\n  gaudi-device:\n    environment:\n" + "\n".join(rows_dev) + "\n")
    open(os.path.join(root, "builder", "docker-gaudi", "tools",
                      "probe_registry_card_only.def"), "w").write(
        "GAUDI_PROBE_BASE | selftest: a probe-only card knob\n")


def selftest():
    cases = [
        ("clean", {}),
        ("(a) planted MISSING runtime read",
         {"rt_extra": '(void)getenv("GGML_GAUDI_PLANTED_LIVE");\n'}),
        ("(b) planted DEAD compose row",
         {"compose_extra": [("gaudi-run", "GGML_GAUDI_PLANTED_DEAD: "
                             "${GGML_GAUDI_PLANTED_DEAD:-}"),
                            ("gaudi-device", "GGML_GAUDI_PLANTED_DEAD: "
                             "${GGML_GAUDI_PLANTED_DEAD:-}")]}),
        ("(c) planted ONE-SERVICE runtime read",
         {"rt_extra": '(void)getenv("GGML_GAUDI_PLANTED_ONE");\n',
          "compose_extra": [("gaudi-device", "GGML_GAUDI_PLANTED_ONE: "
                             "${GGML_GAUDI_PLANTED_ONE:-}")]}),
    ]
    print("== knob_inventory --selftest (planted defects) ==")
    all_ok = True
    for label, kw in cases:
        tmp = tempfile.mkdtemp(prefix="h489_selftest_")
        try:
            _write_tree(tmp, **kw)
            m = Model(os.path.join(tmp, "dev"), os.path.join(tmp, "builder"))
            code = 0 if not m.check() else 1
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        want = 0 if label == "clean" else 1
        ok = code == want
        all_ok = all_ok and ok
        print("  %-40s exit %d  %s" %
              (label, code, "OK" if ok else "VACUOUS"))
    return 0 if all_ok else 1


# --------------------------------------------------------------------------
def main(argv):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", default=os.path.join("..", "llama.cpp"))
    ap.add_argument("--builder", default=".")
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--places", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    try:
        m = Model(args.dev, args.builder)
    except OSError as e:
        print("knob_inventory: cannot read a source: %s" % e)
        return 2

    if args.places:
        return check_places(m)

    rows, counts = print_census(m, args.dev, args.builder)

    if args.csv:
        emit_csv(rows)

    if args.check:
        errors = m.check()
        by_kind = {}
        for kind, name, why in errors:
            by_kind.setdefault(kind, []).append(name)
        for kind in ("MISSING", "DEAD", "ONESVC"):
            names = by_kind.get(kind, [])
            if names:
                print("%s %d:" % (kind, len(names)))
                for n in names:
                    print("  %s" % n)
        if errors:
            print("FAIL: %d drift(s)" % len(errors))
            return 1
        print("OK: every runtime read is forwarded by both services or "
              "card-only; no dead row")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
