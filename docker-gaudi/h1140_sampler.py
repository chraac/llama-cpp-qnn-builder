#!/usr/bin/env python3
# h1140 external per-thread sampler.
#
# Runs alongside ONE llama-bench process (the fill). Every ~10 ms it reads
# /proc/<pid>/task/*/stat and integrates the DELTA of (utime+stime) over every
# thread, so the accumulated CPU over the process life should match the
# backend's getrusage-based fill_cpu (a cross-check on this sampler). It also
# records the process leader's (tid==pid) scheduler state each tick, so the
# fraction of wall the MAIN thread spends RUNNING (R, computing the CPU island)
# vs BLOCKED on the device (D/S, hlthunk_wait_for_cs) can be attributed to the
# fill. Fill boundaries come from llama-bench --progress markers ("warmup
# prompt run", "prompt run 1/1") which print immediately before each fill.
#
# Arguments: <pid> <csv_out> <llama_log> [tag]
import os
import sys
import time
import re


def read_stat(path):
    with open(path) as f:
        s = f.read()
    r = s.rsplit(")", 1)          # comm may contain spaces/parens; split on the last ')'
    if len(r) != 2:
        return None
    fl = r[1].split()             # fl[0]=state(field3) fl[11]=utime(f14) fl[12]=stime(f15)
    return fl[0], int(fl[11]), int(fl[12])


def main():
    pid = int(sys.argv[1])
    csv_path = sys.argv[2]
    log_path = sys.argv[3]
    tag = sys.argv[4] if len(sys.argv) > 4 else "arm"
    try:
        clk = os.sysconf("SC_CLK_TCK")
    except Exception:
        clk = 100
    tick_us = 1e6 / clk

    prev = {}
    prev_t = None
    total_cpu = 0.0
    t0 = None
    max_busy = 0
    markers = {}
    last_size = -1
    nrows = 0

    csvf = open(csv_path, "w", buffering=1)   # line-buffered: readable live
    csvf.write("t_us,leader_state,busy,dt_us,cpu_tick_us,cpu_total_us\n")
    try:
        while True:
            try:
                tids = os.listdir(f"/proc/{pid}/task")
            except (FileNotFoundError, ProcessLookupError):
                break
            now = time.monotonic()
            if t0 is None:
                t0 = now
            cur = {}
            lstate = None
            for tid in tids:
                try:
                    st = read_stat(f"/proc/{pid}/task/{tid}/stat")
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if st is None:
                    continue
                state, ut, stm = st
                cur[tid] = ut + stm
                if int(tid) == pid:      # os.listdir yields str; leader tid == tgid
                    lstate = state
            dticks = 0
            busy = 0
            for tid, c in cur.items():
                p = prev.get(tid)
                if p is not None and c > p:
                    dticks += c - p
                    busy += 1
            cpu_tick = dticks * tick_us
            total_cpu += cpu_tick
            if busy > max_busy:
                max_busy = busy
            if prev_t is not None and lstate is not None:
                dt = (now - prev_t) * 1e6
                csvf.write("%d,%s,%d,%.0f,%.0f,%.0f\n" %
                           (now - t0, lstate, busy, dt, cpu_tick, total_cpu))
                nrows += 1
            # scan the llama-bench log (small without LAUNCH_TIMING) on growth
            try:
                sz = os.path.getsize(log_path)
                if sz != last_size:
                    last_size = sz
                    with open(log_path, "r", errors="replace") as lf:
                        txt = lf.read()
                    for line in txt.splitlines():
                        if "warmup prompt run" in line:
                            markers.setdefault("warm", now - t0)
                        if "prompt run" in line and "warmup" not in line:
                            markers.setdefault("rep", now - t0)
                        if line.startswith("| model"):
                            markers.setdefault("result", now - t0)
                        if "benchmark 1/1: starting" in line:
                            markers.setdefault("start", now - t0)
            except FileNotFoundError:
                pass
            prev = cur
            prev_t = now
            el = time.monotonic() - now
            if el < 0.010:
                time.sleep(0.010 - el)
    finally:
        csvf.close()

    wall_us = (time.monotonic() - t0) * 1e6 if t0 else 0.0

    # ---- parse the backend timer line from the log (fill_cpu ground truth) ----
    fill_cpu = island_cpu = None
    ctick = None
    try:
        with open(log_path, "r", errors="replace") as lf:
            txt = lf.read()
        m = re.search(r"fill_cpu_us=(\d+)", txt)
        if m:
            fill_cpu = float(m.group(1))
        m = re.search(r"island_cpu_us=(\d+)", txt)
        if m:
            island_cpu = float(m.group(1))
        m = re.search(r"cpu_ticks_per_sec=(\d+)", txt)
        if m:
            ctick = int(m.group(1))
    except FileNotFoundError:
        pass

    # ---- reload the csv for phase analysis ----
    rows = []
    try:
        with open(csv_path) as f:
            next(f, None)
            for line in f:
                p = line.strip().split(",")
                if len(p) != 6:
                    continue
                rows.append((float(p[0]), p[1], int(p[2]), float(p[3]), float(p[4])))
    except FileNotFoundError:
        pass

    def win(lo_us, hi_us):
        w = 0.0
        cpu = 0.0
        st = {}
        mb = 0
        for t, s, b, dt, c in rows:
            if lo_us <= t < hi_us:
                w += dt
                cpu += c
                st[s] = st.get(s, 0.0) + dt
                if b > mb:
                    mb = b
        return w, cpu, st, mb

    def fmt(name, lo, hi):
        w, cpu, st, mb = win(lo, hi)
        if w <= 0:
            return "PHASE %-10s (empty)" % name
        parts = " ".join("%s=%.1f%%" % (k, 100.0 * v / w) for k, v in sorted(st.items()))
        return ("PHASE %-10s wall=%.1fs R=%.1f%% %s cpu=%.1fs thr=%.2f maxbusy=%d" %
                (name, w / 1e6, 100.0 * st.get("R", 0.0) / w, parts, cpu / 1e6, cpu / w, mb))

    warm = markers.get("warm")
    rep = markers.get("rep")
    result = markers.get("result")
    fill0 = (warm if warm is not None else (rep if rep is not None else 0.0))

    # cross-check window: fill0 -> exit (matches the timer's first-graph->exit window)
    cw_wall, cw_cpu, cw_st, _ = win(fill0 * 1e6, wall_us + 1.0)

    print("=== h1140 sampler summary (tag=%s) ===" % tag)
    print("samples=%d wall=%.1fs hz=%s" % (nrows, wall_us / 1e6, clk))
    mk = " ".join("%s=%.2fs" % (k, v) for k, v in sorted(markers.items(), key=lambda x: x[1]))
    print("markers: " + (mk if mk else "(none)"))
    print("cpu_integral_total=%.1fs thread_equiv_total=%.2f" %
          (total_cpu / 1e6, (total_cpu / wall_us) if wall_us else 0.0))
    print("cpu_integral_fill0_to_exit=%.1fs wall=%.1fs thread_equiv=%.2f" %
          (cw_cpu / 1e6, cw_wall / 1e6, (cw_cpu / cw_wall) if cw_wall else 0.0))
    if fill_cpu is not None:
        agree = 100.0 * (cw_cpu - fill_cpu) / fill_cpu if fill_cpu else 0.0
        print("timer fill_cpu=%.1fs  sampler=%.1fs  agree=%+.2f%%" % (fill_cpu / 1e6, cw_cpu / 1e6, agree))
    else:
        print("timer fill_cpu: NOT FOUND in log")
    if island_cpu is not None:
        print("timer island_cpu=%.1fs" % (island_cpu / 1e6))
    print("max_busy_threads(overall)=%d" % max_busy)

    # phases
    print(fmt("pre", 0.0, fill0 * 1e6))
    if warm is not None and rep is not None:
        print(fmt("warm_fill", warm * 1e6, rep * 1e6))
        print(fmt("main_fill", rep * 1e6, (result if result is not None else wall_us / 1e6) * 1e6))
    elif warm is not None:
        print(fmt("main_fill", warm * 1e6, (result if result is not None else wall_us / 1e6) * 1e6))
    elif rep is not None:
        print(fmt("main_fill", rep * 1e6, (result if result is not None else wall_us / 1e6) * 1e6))
    if result is not None:
        print(fmt("tail", result * 1e6, wall_us + 1.0))
    # all fills combined (fill0 -> result_or_exit)
    hi = (result if result is not None else wall_us / 1e6) * 1e6
    print(fmt("all_fills", fill0 * 1e6, hi))


if __name__ == "__main__":
    main()
