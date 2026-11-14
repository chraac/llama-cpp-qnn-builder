#!/usr/bin/env python3
"""cp_fault.py -- extract Gaudi2 QMAN CP faults from a kernel-log block.

Reads one captured `journalctl -k` (or dmesg) block and prints one row per
faulted command processor:

    timestamp, dcore, tpc, qid, err cause, instruction, count

The err cause and the CP instruction live on consecutive lines:

    DCORE0_TPC0_QM: LowerQM. err cause: CP error due to undefined OPCODE, qid = 20
    LowerQM. CQ: {ptr ...}, CP: {instruction 0xe0000000007c0003}

A `CP: {instruction ...}` line is attributed to the immediately preceding QM
error line; a CP line with no such predecessor is counted as unattributed and
never becomes a row (the driver can emit the CQ line for several engines after
it has stopped logging the matching err cause).  The CQ pointer is deliberately
not parsed or printed (it is the device alias the session rules forbid reading).

Rows with an identical (timestamp, dcore, tpc, qid, cause, instruction) tuple
are merged and their `count` incremented.

No device access; run with `python -I`.  Exit 0 on success, 2 on usage error,
3 when a --expect-* check fails.

Usage:
    python -I cp_fault.py [--expect-cps N] [--expect-instruction HEX]
                          [--expect-cause TEXT] LOG
"""

import re
import sys

# Nov 14 18:27:51.070150 <host> kernel: habanalabs ...: <message>
LINE_RE = re.compile(
    r"^(?P<ts>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)"
    r"\s+\S+\s+kernel:\s*(?P<msg>.*)$"
)
# DCORE0_TPC2_QM: ... err cause: <text>[, qid = N]
ERR_RE = re.compile(
    r"(?P<dcore>DCORE\d+)_(?P<tpc>TPC\d+)_QM:.*?"
    r"err cause:\s*(?P<cause>.+?)"
    r"(?:,\s*qid\s*=\s*(?P<qid>\d+))?\s*$"
)
CP_RE = re.compile(r"CP:\s*\{instruction\s+(?P<inst>0x[0-9A-Fa-f]+)\}")
# any error-cause line, for the "other errors" summary
ANY_ERR_RE = re.compile(r"err cause:\s*(?P<cause>.+?)(?:,\s*qid\s*=\s*(?P<qid>\d+))?\s*$")


class Row:
    __slots__ = ("ts", "dcore", "tpc", "qid", "cause", "inst", "count")

    def __init__(self, ts, dcore, tpc, qid, cause):
        self.ts = ts
        self.dcore = dcore
        self.tpc = tpc
        self.qid = qid
        self.cause = cause
        self.inst = ""
        self.count = 1

    def key(self):
        return (self.ts, self.dcore, self.tpc, self.qid, self.cause, self.inst)


def parse(text):
    rows = []
    by_key = {}
    orphan_cp = 0
    other_errors = []
    pending = None

    for raw in text.splitlines():
        m = LINE_RE.match(raw)
        if not m:
            continue
        ts, msg = m.group("ts"), m.group("msg")

        em = ERR_RE.search(msg)
        if em:
            pending = Row(ts, em.group("dcore"), em.group("tpc"),
                          em.group("qid") or "?", em.group("cause").strip())
            continue

        cm = CP_RE.search(msg)
        if cm:
            if pending is not None and pending.inst == "":
                pending.inst = cm.group("inst")
                k = pending.key()
                if k in by_key:
                    by_key[k].count += 1
                else:
                    by_key[k] = pending
                    rows.append(pending)
                pending = None
            else:
                orphan_cp += 1
            continue

        # a different err-cause line ends the attribution window
        am = ANY_ERR_RE.search(msg)
        if am:
            other_errors.append(am.group("cause").strip())
            pending = None

    return rows, orphan_cp, other_errors


def fmt_rows(rows):
    hdr = ("timestamp", "dcore", "tpc", "qid", "err cause", "instruction", "count")
    body = [(r.ts, r.dcore, r.tpc, r.qid, r.cause, r.inst, str(r.count)) for r in rows]
    widths = [max(len(hdr[i]), *(len(b[i]) for b in body)) if body else len(hdr[i])
              for i in range(len(hdr))]
    def line(cells):
        return "  ".join(c.ljust(widths[i]) for i, c in enumerate(cells)).rstrip()
    out = [line(hdr), line("-" * w for w in widths)]
    out += [line(b) for b in body]
    return "\n".join(out)


def main(argv):
    expect_cps = None
    expect_inst = None
    expect_cause = None
    logs = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--expect-cps", "--expect-instruction", "--expect-cause"):
            if i + 1 >= len(argv):
                print("cp_fault: %s needs a value" % a, file=sys.stderr)
                return 2
            v = argv[i + 1]
            if a == "--expect-cps":
                try:
                    expect_cps = int(v, 0)
                except ValueError:
                    print("cp_fault: bad --expect-cps %r" % v, file=sys.stderr)
                    return 2
            elif a == "--expect-instruction":
                try:
                    expect_inst = int(v, 0)
                except ValueError:
                    print("cp_fault: bad --expect-instruction %r" % v, file=sys.stderr)
                    return 2
            else:
                expect_cause = v
            i += 2
            continue
        if a in ("-h", "--help"):
            print(__doc__.strip())
            return 0
        if a.startswith("-"):
            print("cp_fault: unknown option %r" % a, file=sys.stderr)
            return 2
        logs.append(a)
        i += 1

    if len(logs) != 1:
        print("cp_fault: exactly one LOG is required", file=sys.stderr)
        return 2

    try:
        with open(logs[0], "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError as e:
        print("cp_fault: %s" % e, file=sys.stderr)
        return 2

    rows, orphan_cp, other_errors = parse(text)

    print("log: %s" % logs[0])
    print(fmt_rows(rows))

    total = sum(r.count for r in rows)
    causes = {}
    insts = {}
    for r in rows:
        causes[r.cause] = causes.get(r.cause, 0) + r.count
        insts[r.inst] = insts.get(r.inst, 0) + r.count
    cause_txt = ", ".join("%s: %d" % (k, v) for k, v in sorted(causes.items())) or "-"
    inst_txt = ", ".join("%s: %d" % (k, v) for k, v in sorted(insts.items())) or "-"
    print("summary: %d CP fault(s), %d distinct row(s); causes {%s}; instructions {%s}; "
          "unattributed CP lines %d; other err-cause lines %d"
          % (total, len(rows), cause_txt, inst_txt, orphan_cp, len(other_errors)))

    ok = True
    checks = []
    if expect_cps is not None:
        good = (total == expect_cps)
        ok &= good
        checks.append("cps=%d (expect %d) %s" % (total, expect_cps, "PASS" if good else "FAIL"))
    if expect_inst is not None:
        vals = set()
        for r in rows:
            try:
                vals.add(int(r.inst, 0))
            except ValueError:
                pass
        good = (vals == {expect_inst})
        ok &= good
        checks.append("instructions={%s} (expect 0x%x) %s"
                      % (",".join("0x%x" % v for v in sorted(vals)) or "-",
                         expect_inst, "PASS" if good else "FAIL"))
    if expect_cause is not None:
        good = all(r.cause == expect_cause for r in rows) and bool(rows)
        ok &= good
        checks.append("cause=%r (expect %r) %s"
                      % (sorted(set(r.cause for r in rows)), expect_cause,
                         "PASS" if good else "FAIL"))
    if checks:
        for c in checks:
            print("check: " + c)
        print("VALIDATION=%s" % ("PASS" if ok else "FAIL"))
        return 0 if ok else 3
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
