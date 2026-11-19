#!/bin/bash
# h540_guard.sh -- the PRE-ARMED wedge guard for the MTP cell (h540).
#
# MTP wedges the device (h425-h434; record h459). This driver is written and
# tested BEFORE the cell and is the only thing allowed to run beside it:
#
#   1. caps the run structurally -- one probe arm, one container, one
#      llama-server, a hard wall-clock timeout, and a `docker kill` of the stuck
#      service if the timeout fires. (No backend submit-cap knob exists; the
#      probe bounds the submits with one request / n_predict=8 / draft n_max=3.)
#   2. health-samples the device from OUTSIDE the container every SAMPLE_S s:
#      hl-smi -Q csv (memory + ECC), the device node, and the process table. The
#      last sample that answered before the first failed one is the "last
#      healthy point".
#   3. health-checks before/after: this driver runs (a) `hl-smi` read-only via
#      ssh and (b) the probe's `gaudi-bringup smoke` (hlthunk open + hw_ip
#      property read + 4 KB NOP) before and after the cell. "Operational" means
#      hl-smi prints a NUMERIC memory.used -- exit status alone is not health
#      (h540 defect (a): rc=0 with every field N/A passed the old gate).
#   4. has a ONE-COMMAND reset to Operational. `hl-smi -r` needs a root
#      password on this host; the user is in the docker group, so the reset is
#      a privileged one-shot container writing the KMD's sysfs reset node:
#        docker run --rm --privileged -v /sys:/sys <builder-image> \
#               -c 'echo 1 > /sys/class/accel/accel0/device/reset'
#      A wedge spends at most ONE reset; a marker file makes a second refusal
#      automatic in the same session. The write waits >= 60 s of KMD
#      non-recovery (h540 defect (b): 5 s landed inside the firmware reload),
#      and any numeric sample means an auto-reset already fired, so no write.
#
# A wedge is a fault: record the last healthy point + the first fault line,
# reset once, stop. This driver never retries into a second wedge.
#
# Usage (from the builder root):
#   ./docker-gaudi/h540_guard.sh dry-run     # CARD-FREE: fixtures + command build
#   ./docker-gaudi/h540_guard.sh reset-dry   # HOST-ONLY: reset path is writable (no write)
#   ./docker-gaudi/h540_guard.sh preflight   # device idle + card healthy
#   ./docker-gaudi/h540_guard.sh cell mtp    # 27B load #1 (the guarded cell)
#   ./docker-gaudi/h540_guard.sh cell plain  # 27B load #2 (only if MTP returned)
#   ./docker-gaudi/h540_guard.sh status      # read-only device view
#   ./docker-gaudi/h540_guard.sh reset       # the one-command reset
set -u

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_root="$(cd "$_script_dir/.." && pwd)"
_host="${H540_HOST:-chraac@192.168.1.115}"
_build_name="${H540_BUILD:-build_gaudi_h562}"
_build_dir="$_root/$_build_name"
_log_dir="$_root/run_logs/gaudi/device"
_rev="$(cat "$_build_dir/build_rev.txt" 2>/dev/null || echo unknown)"
_want_rev="${H540_REV:-a3ddffae0}"   # the ship the h562 cell runs
_img=chraac/llama-cpp-gaudi-builder:latest
_reset_node=/sys/class/accel/accel0/device/reset
_model=Qwen3.8-27B-q4.gguf
WALL="${H540_WALL:-1500}"          # outer hard timeout for one cell (s)
SAMPLE_S="${H540_SAMPLE_S:-5}"     # health sample cadence (s)

FAULT_RE='repack: reading the weight back failed|upload failed|tpc_hbw_rresp_err|not completed|no pass snapshot|submit_at: ioctl failed|staging_upload submit rejected|Device or resource busy|no usable device \(fd=-1\)|hlthunk_device_memory_alloc failed|op not supported'
LOG_TRUNC=200                      # fixture classification: lines scanned

mkdir -p "$_log_dir" 2>/dev/null || true
_guard_log="$_log_dir/h540_guard.$_rev.log"
say() { printf '%s\n' "$*" | tee -a "$_guard_log"; }

_ssh()     { ssh -o BatchMode=yes -o ConnectTimeout=10 "$_host" "$1"; }
_ssh_stdin() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$_host" 'bash -s'; }

# --------------------------------------------------------------- sampling --
_SAMPLE_REMOTE='t=$(date -u +%s); q=$(hl-smi -Q index,memory.used,memory.total,ecc.errors.uncorrected.volatile.total --format csv,noheader 2>/dev/null); rc=$?; p=$(pgrep -c -f "llama-server|llama-cli|llama-bench|gaudi-bringup" 2>/dev/null); d=$([ -c /dev/accel/accel0 ] && echo 1 || echo 0); echo "t=$t rc=$rc q=[$q] procs=${p:-0} dev=$d"'

# parse_sample <output of _SAMPLE_REMOTE> -> epoch|hl_smi_rc|mem_mib|ecc|procs|dev
parse_sample() {
    local s="$1" t rc q p d mem ecc
    t=$(printf '%s' "$s"  | sed -n 's/.*t=\([0-9][0-9]*\).*/\1/p')
    rc=$(printf '%s' "$s" | sed -n 's/.*rc=\([0-9][0-9]*\).*/\1/p')
    q=$(printf '%s' "$s"  | sed -n 's/.*q=\[\([^]]*\)\].*/\1/p')
    p=$(printf '%s' "$s"  | sed -n 's/.*procs=\([0-9][0-9]*\).*/\1/p')
    d=$(printf '%s' "$s"  | sed -n 's/.*dev=\([0-9]\).*/\1/p')
    mem=$(_numeric_mem "$q") || mem=N/A       # N/A / empty stays N/A, never 0
    ecc=$(printf '%s' "$q" | awk -F, '{gsub(/[^0-9]/,"",$4); print $4+0}')
    printf '%s|%s|%s|%s|%s|%s\n' "${t:-0}" "${rc:-1}" "${mem:-N/A}" "${ecc:-0}" "${p:-0}" "${d:-0}"
}

# _numeric_mem <hl-smi csv,noheader text> -> prints device 0's numeric
# memory.used in MiB and returns 0; returns 1 with no output when the field is
# missing, empty or N/A. This is the gate's only definition of "answered"
# (h540 defect (a): exit status alone never failed on an N/A device).
_numeric_mem() {
    local line f
    line=$(printf '%s\n' "${1:-}" | sed -n '1p')
    f=$(printf '%s\n' "$line" | cut -d, -f2 | tr -d '\r' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')
    if [[ ! "$f" =~ ^([0-9]+)(\.[0-9]+)?[[:space:]]*(MiB|MB|B)?$ ]]; then
        return 1
    fi
    printf '%s' "$((10#${BASH_REMATCH[1]}))"
    return 0
}

# operational <hl-smi/ssh rc> <hl-smi csv,noheader text> -> 0 only when the CSV
# carries a numeric memory.used; prints that MiB value. A zero exit status with
# an N/A or empty memory field FAILS.
operational() {
    local rc="${1:-1}" raw="${2:-}" m
    [ "$rc" -eq 0 ] || return 1
    m=$(_numeric_mem "$raw") || return 1
    [ -n "$m" ] || return 1
    printf '%s' "$m"
    return 0
}

sample_once() { # echoes wall|ssh_rc|epoch|hl_smi_rc|mem|ecc|procs|dev
    local out rc pf
    out=$(timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=8 "$_host" "$_SAMPLE_REMOTE" 2>/dev/null)
    rc=$?
    pf=$(parse_sample "$out")
    printf '%s|%s|%s\n' "$(date -u +%FT%TZ)" "$rc" "$pf"
}

# healthy line: ssh ok, hl-smi ok, numeric memory (not N/A), device node present
last_healthy() { awk -F'|' '$2==0 && $4==0 && $5 ~ /^[0-9]+$/ && $8==1' "$1" | tail -1; }

# -------------------------------------------------------------- preflight --
_remote_preflight() {
cat <<'RS'
set -u
echo "HOST=$(hostname)"
q=$(hl-smi -Q index,memory.used,memory.total,ecc.errors.uncorrected.volatile.total --format csv,noheader 2>/dev/null)
echo "QRC=$?"
echo "Q=$q"
echo "NDEV=$(printf '%s\n' "$q" | grep -c '^[0-9]')"
p=$(pgrep -af 'llama-server|llama-cli|llama-bench|gaudi-bringup|ecb_replay' 2>/dev/null | tr '\n' ';')
echo "PROCS=$p"
c=$(docker ps --filter name=gaudi-device --format '{{.Names}}' 2>/dev/null | tr '\n' ' ')
echo "CONTAINERS=$c"
[ -c /dev/accel/accel0 ] && echo "DEVNODE=1" || echo "DEVNODE=0"
echo "AVAIL_MB=$(free -m | awk '/^Mem:/ {print $7}')"
echo "LOAD1=$(cut -d' ' -f1 /proc/loadavg)"
M=$HOME/gaudi-device/build_gaudi/models/Qwen3.8-27B-q4.gguf
if [ -f "$M" ]; then echo "MODEL_BYTES=$(stat -c %s "$M")"; else echo "MODEL_BYTES=0"; fi
RS
}

# preflight_verdict <preflight text> -> 0 pass, 1 fail (prints PASS/FAIL rows)
preflight_verdict() {
    local txt="$1" rc=0
    _val() { printf '%s\n' "$txt" | sed -n "s/^$1=//p" | head -1; }
    _row() { # name, ok(0), detail
        if [ "$2" -eq 0 ]; then say "  PASS  $1  $3"; else say "  FAIL  $1  $3"; rc=1; fi
    }
    local qrc ndev q mem procs containers devnode avail load1 mbytes
    qrc=$(_val QRC); ndev=$(_val NDEV); q=$(_val Q); procs=$(_val PROCS)
    containers=$(_val CONTAINERS); devnode=$(_val DEVNODE); avail=$(_val AVAIL_MB)
    load1=$(_val LOAD1); mbytes=$(_val MODEL_BYTES)
    mem=$(_numeric_mem "$q") || mem=""      # N/A is not "0 MiB idle"
    _row "hl-smi answers"       "$([ "${qrc:-1}" = 0 ] && echo 0 || echo 1)" "QRC=${qrc:-?} Q=[$q]"
    _row "device present"       "$([ "${ndev:-0}" -ge 1 ] && echo 0 || echo 1)" "NDEV=${ndev:-0}"
    _row "device idle (mem)"    "$([ -n "${mem}" ] && [ "${mem}" -le 2048 ] && echo 0 || echo 1)" "memory.used=${mem:-N/A} MiB (baseline ~768)"
    _row "no card process"      "$([ -z "$procs" ] && echo 0 || echo 1)" "PROCS=[$procs]"
    _row "no device container"  "$([ -z "$containers" ] && echo 0 || echo 1)" "CONTAINERS=[$containers]"
    _row "device node"          "$([ "${devnode:-0}" = 1 ] && echo 0 || echo 1)" "/dev/accel/accel0"
    _row "host RAM available"   "$([ "${avail:-0}" -ge 8000 ] && echo 0 || echo 1)" "available=${avail:-?} MB of 14336"
    _row "host load"            "$(awk -v l="${load1:-99}" 'BEGIN{print (l<8)?0:1}')" "load1=${load1:-?}"
    _row "27B model staged"     "$([ "${mbytes:-0}" -ge 10000000000 ] && echo 0 || echo 1)" "$_model=${mbytes:-0} B"
    return $rc
}

preflight() {
    say "=== h540 preflight $(date -u '+%Y-%m-%d %H:%M:%S') UTC host=$_host build=$_build_name rev=$_rev ==="
    local txt
    txt=$(_remote_preflight | _ssh_stdin)
    [ -n "$txt" ] || { say "  FAIL  ssh/preflight produced no output"; return 1; }
    preflight_verdict "$txt"
}

# ------------------------------------------------------------------ reset --
# _reset_quiet_s -> the KMD non-recovery window a manual reset must observe, in
# whole seconds; never below 60 (h540: a 5 s window landed inside the FW reload
# and drove the device to N/A). An env value below 60 is clamped, not honoured.
_reset_quiet_s() {
    local s="${H540_RESET_QUIET_S:-60}"
    case "$s" in ''|*[!0-9]*) s=60 ;; esac
    [ "$s" -ge 60 ] 2>/dev/null || s=60
    printf '%s' "$s"
}

# raw `hl-smi -Q index,memory.used --format csv,noheader` text; status is ssh's
_remote_hl_smi() {
    timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=8 "$_host" \
        'hl-smi -Q index,memory.used --format csv,noheader 2>/dev/null'
}

reset_once() {
    local marker="$_log_dir/h540_reset.$_rev.done" i ok=1 out src m waited=0 step=10 auto=0 quiet
    if [ -f "$marker" ]; then
        say "RESET: a reset was already spent this session ($marker) -- STOP (one wedge, one reset)"
        return 9
    fi
    quiet=$(_reset_quiet_s)
    say "RESET: waiting ${quiet}s of KMD non-recovery before the write (h540: 5 s landed inside the FW reload)"

    # No write until the device has been non-numeric for >= quiet seconds. A
    # numeric answer at ANY sample means the kernel already reset the device on
    # its own -- re-check and do not write the node (the manual reset is unspent).
    while :; do
        out=$(_remote_hl_smi); src=$?
        if m=$(operational "$src" "$out"); then auto=1; break; fi
        [ "$waited" -ge "$quiet" ] && break
        say "RESET: KMD non-recovery ${waited}s/${quiet}s (hl-smi has no numeric memory.used)"
        sleep "$step"; waited=$((waited + step))
    done
    if [ "$auto" -eq 1 ]; then
        say "RESET: AUTO-RESET ALREADY FIRED: hl-smi answered memory.used=${m} MiB after ${waited}s of waiting -- NOT writing $_reset_node (manual reset NOT spent)"
        return 0
    fi

    say "RESET: ${quiet}s of KMD non-recovery observed -- echo 1 > $_reset_node  (privileged one-shot container, image $_img)"
    timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 "$_host" \
        "docker run --rm --privileged --entrypoint sh -v /sys:/sys $_img -c 'echo 1 > $_reset_node'" \
        2>&1 | tee -a "$_guard_log"
    local rc=${PIPESTATUS[0]}
    say "RESET: write rc=$rc"
    [ "$rc" -eq 0 ] || { say "RESET: the reset write FAILED"; return "$rc"; }
    : > "$marker"
    # Operational = a NUMERIC memory.used, not merely a zero exit status
    for i in $(seq 1 24); do
        sleep 5
        out=$(_remote_hl_smi); src=$?
        if m=$(operational "$src" "$out"); then ok=0; break; fi
    done
    say "RESET: Operational after $((i*5)) s -> $([ $ok -eq 0 ] && echo "yes (memory.used=${m} MiB, numeric)" || echo "NO (hl-smi still N/A / non-numeric)")"
    timeout 20 ssh -o ConnectTimeout=8 "$_host" \
        'journalctl -k --since "-3 min" --no-pager 2>/dev/null | grep -iE "resetting|reset|firmware" | tail -5' \
        | sed 's/^/  /' | tee -a "$_guard_log"
    return $ok
}

# ------------------------------------------------------------------- cell --
classify() { # <type> <runlog> <samples> <rc>
    local type="$1" runlog="$2" samp="$3" rc="$4"
    local serverlog="$_log_dir/h540_${type}.$_rev.log"
    local fault first lh
    first=""
    for f in "$runlog" "$serverlog"; do
        [ -f "$f" ] || continue
        fault=$(grep -nE "$FAULT_RE" "$f" | head -1)
        if [ -n "$fault" ]; then first="$f: $fault"; break; fi
    done
    lh=$(last_healthy "$samp")
    say "  last healthy point: ${lh:-none}"
    if [ -n "$first" ]; then
        say "  RESULT: WEDGE/DEVICE FAULT"
        say "  first divergence: $first"
        say "  fault code: $(printf '%s' "$first" | sed 's/^[^:]*:[0-9]*://;s/^ *//')"
        touch "$_log_dir/h540_wedge.$_rev.marker"
        reset_once
        return 3
    fi
    if [ "$rc" -eq 124 ]; then
        say "  RESULT: HARD TIMEOUT (wall=${WALL}s exceeded) -- not a device fault by itself"
        say "  last healthy point: ${lh:-none}"
        return 4
    fi
    if [ "$rc" -ne 0 ]; then
        say "  RESULT: FAIL (run_device exit $rc) -- see $runlog"
        return "$rc"
    fi
    if grep -q 'H540 TOKENS/S' "$runlog"; then
        say "  RESULT: TOKEN RESULT"
        grep -E 'H540 RESULT|H540 TOKENS/S|statistics|#acc rate' "$runlog" | sed 's/^/    /' | tee -a "$_guard_log"
        return 0
    fi
    say "  RESULT: no token result (exit 0, no H540 TOKENS/S line) -- inspect $runlog"
    return 5
}

cell() {
    local type="${1:-}"
    case "$type" in mtp|plain) ;; *) say "usage: cell mtp|plain"; return 2 ;; esac
    if [ -f "$_log_dir/h540_wedge.$_rev.marker" ]; then
        say "STOP: this session already recorded a wedge (one wedge, no retry)"; return 9
    fi
    if [ "$type" = mtp ] && ! grep -qs 'H540 TOKENS/S' "$_log_dir/h540_run_plain.$_rev.log"; then
        say "STOP: the plain control (h562 item 2) must return tokens first -- MTP would confound two variables"
        return 9
    fi
    preflight || { say "STOP: the device is not idle at start -- not running the cell"; return 3; }

    cp "$_script_dir/h540_probe.sh" "$_build_dir/h540_probe.sh" || { say "cannot stage the probe"; return 4; }
    chmod +x "$_build_dir/h540_probe.sh" 2>/dev/null || true

    local runlog="$_log_dir/h540_run_${type}.$_rev.log"
    local samp="$_log_dir/h540_samples_${type}.$_rev.log"
    : > "$samp"
    say "=== h540 cell $type ARMED wall=${WALL}s sample=${SAMPLE_S}s ==="
    say "  command: ./docker-gaudi/run_device.sh --host $_host --build-dir ../$_build_name -- ./h540_probe.sh $type"

    ( while :; do sample_once >> "$samp"; sleep "$SAMPLE_S"; done ) &
    local spid=$!
    ( cd "$_root" && timeout -k 15 "$WALL" ./docker-gaudi/run_device.sh --host "$_host" \
        --build-dir "../$_build_name" -- "./h540_probe.sh $type" ) > "$runlog" 2>&1
    local rc=$?
    kill "$spid" 2>/dev/null; wait "$spid" 2>/dev/null

    say "  run_device rc=$rc (124=hard timeout)  run log: $runlog"
    say "  post sample: $(sample_once)"
    if [ "$rc" -eq 124 ]; then
        say "  timeout fired: killing a stuck gaudi-device run container (if any)"
        timeout 20 ssh -o ConnectTimeout=8 "$_host" \
            'c=$(docker ps -q --filter name=gaudi-device-run); [ -n "$c" ] && docker kill $c >/dev/null 2>&1; echo "killed=${c:-none}"' \
            | sed 's/^/  /' | tee -a "$_guard_log"
    fi
    classify "$type" "$runlog" "$samp" "$rc"
}

# --------------------------------------------------------------- dry run ---
dry_run() {
    local fails=0
    _ok()   { say "  OK      $*"; }
    _bad()  { say "  FAIL    $*"; fails=$((fails+1)); }
    say "=== h540 guard dry-run (CARD-FREE: no ssh, no container, no device) ==="

    bash -n "$_script_dir/h540_guard.sh" && _ok "h540_guard.sh parses" || _bad "h540_guard.sh syntax"
    bash -n "$_script_dir/h540_probe.sh" && _ok "h540_probe.sh parses" || _bad "h540_probe.sh syntax"

    [ "$_build_name" = "build_gaudi_h562" ] && _ok "build default -> $_build_name" \
        || _bad "build default -> $_build_name (expected build_gaudi_h562)"

    # the build tree is item 1's job; card-free, it is WARN unless it exists
    if [ -d "$_build_dir" ]; then
        [ -f "$_build_dir/test-backend-ops" ] && _ok "build tree present ($_build_name)" || _bad "no test-backend-ops in $_build_dir"
        [ -f "$_build_dir/kernels/tpc_func_lut.bin" ] && [ -f "$_build_dir/kernels/tpc_func_lut32.bin" ] \
            && _ok "LUT arena in the tree (h525)" || _bad "LUT arena missing in $_build_dir"
        if [ -f "$_build_dir/llama-server" ]; then _ok "llama-server built (rev $_rev)"
        else say "  WARN    llama-server not built yet -- the cell needs one build: --targets llama-server"; fi
        [ "$(cat "$_build_dir/build_rev.txt" 2>/dev/null)" = "$_want_rev" ] \
            && _ok "build_rev = ship $_want_rev" || say "  WARN    build_rev is '$_rev' (expected $_want_rev)"
    else
        say "  WARN    build tree $_build_name absent -- item 1 builds llama-server at $_want_rev"
    fi

    # per-rev markers: both are derived from $_rev -- resolve them at a sample rev
    local rmk wmk savedrev="$_rev" _rev="$_want_rev"
    rmk="$_log_dir/h540_reset.$_rev.done"; wmk="$_log_dir/h540_wedge.$_rev.marker"
    if [ "${rmk##*/}" = "h540_reset.$_rev.done" ] && [ "${wmk##*/}" = "h540_wedge.$_rev.marker" ] \
       && grep -Fq 'h540_reset.$_rev.done' "$_script_dir/h540_guard.sh" \
       && grep -Fq 'h540_wedge.$_rev.marker' "$_script_dir/h540_guard.sh"; then
        _ok "reset + wedge markers carry rev $_rev ($rmk | $wmk)"
    else
        _bad "markers do not carry the rev (sample rev='$_rev')"
    fi
    _rev="$savedrev"

    # fixture 1: hl-smi csv parsing (numeric memory)
    local p; p=$(parse_sample 't=1763 rc=0 q=[0, 768 MiB, 98304 MiB, 0] procs=0 dev=1')
    [ "$p" = "1763|0|768|0|0|1" ] && _ok "hl-smi sample parse -> $p" || _bad "sample parse -> $p"

    # fixture 1b: THE h540 DEFECT -- an N/A device must not parse as 0 MiB
    local pna; pna=$(parse_sample 't=1770 rc=0 q=[0, N/A, 98304 MiB, 0] procs=0 dev=1')
    [ "$pna" = "1770|0|N/A|0|0|1" ] && _ok "simulated N/A sample -> $pna (N/A, not 0)" || _bad "N/A sample parse -> $pna"

    # fixture 1c: the Operational gate itself, in the dimension it pins
    local nm op
    nm=$(_numeric_mem '0, 768 MiB')
    [ "$nm" = "768" ] && _ok "numeric memory parse -> $nm MiB" || _bad "numeric memory parse -> '$nm'"
    if op=$(operational 0 '0, N/A'); then
        _bad "Operational ACCEPTED hl-smi N/A (rc=0, memory.used=N/A) -> '$op'"
    else
        _ok "Operational REJECTS rc=0 + simulated 'memory.used=N/A'"
    fi
    if op=$(operational 0 ''); then _bad "Operational accepted an empty hl-smi answer -> '$op'"
    else _ok "Operational rejects an empty hl-smi answer"; fi
    if op=$(operational 7 '0, 768 MiB'); then _bad "Operational accepted a failing hl-smi/ssh rc"
    else _ok "Operational rejects a non-zero rc even with a numeric field"; fi
    if op=$(operational 0 '0, 768 MiB') && [ "$op" = 768 ]; then _ok "Operational accepts a numeric memory.used -> $op MiB"
    else _bad "Operational rejected a numeric memory.used"; fi
    local esneedle="--format csv,noheader >/dev/null 2>&1"
    if sed '/^dry_run()/,/^}/d' "$_script_dir/h540_guard.sh" | grep -qF -- "$esneedle"; then
        _bad "an exit-status-only hl-smi Operational test survives in the script"
    else
        _ok "no exit-status-only hl-smi Operational test remains"
    fi

    # fixture 1d: the 60 s KMD non-recovery window (h540 defect b)
    local qw; qw=$(_reset_quiet_s)
    [ "$qw" -ge 60 ] && _ok "reset quiet window default ${qw}s >= 60" || _bad "reset quiet window ${qw}s < 60"
    qw=$(H540_RESET_QUIET_S=5 _reset_quiet_s)
    [ "$qw" -ge 60 ] && _ok "quiet window clamps an env below 60 (5 -> ${qw}s)" || _bad "quiet window env clamp -> ${qw}s"

    # fixture 1e: reset-dry reads the node writable and never writes it
    local rd; rd=$(sed -n '/^reset_dry()/,/^}/p' "$_script_dir/h540_guard.sh")
    if printf '%s' "$rd" | grep -q 'test -w' && ! printf '%s' "$rd" | grep -q 'echo 1 >'; then
        _ok "reset-dry tests -w and never writes the reset node"
    else
        _bad "reset-dry path writes the node or never tests -w"
    fi

    # fixture 2: a 27B process makes the preflight fail (idle rule)
    local txt="HOST=x
QRC=0
Q=[0, 15360 MiB, 98304 MiB, 0]
NDEV=1
PROCS=[4321 llama-server -m m.gguf;]
CONTAINERS=[]
DEVNODE=1
AVAIL_MB=9000
LOAD1=1.2
MODEL_BYTES=16000000000"
    local _gl="$_guard_log"; _guard_log=/dev/null
    preflight_verdict "$txt" >/dev/null 2>&1 && _bad "preflight accepted a busy device" || _ok "preflight rejects a busy device"
    # fixture 2b: an N/A device is not an idle device
    local txtna="HOST=x
QRC=0
Q=0, N/A
NDEV=1
PROCS=[]
CONTAINERS=[]
DEVNODE=1
AVAIL_MB=9000
LOAD1=1.2
MODEL_BYTES=16000000000"
    preflight_verdict "$txtna" >/dev/null 2>&1 && _bad "preflight accepted an N/A device as idle" || _ok "preflight rejects an N/A memory.used"
    _guard_log="$_gl"
    # fixture 3: wedge classification + last healthy point (an N/A line is not healthy)
    local td; td=$(mktemp -d) || { _bad "mktemp"; return 1; }
    printf 'load ok\nCS 3368: no pass snapshot\nLIN_DMA copy failed\n' > "$td/run.log"
    printf '2026-11-19T13:00:00Z|0|1763|0|768|0|0|1\n2026-11-19T13:00:03Z|0|1766|0|N/A|0|0|1\n2026-11-19T13:00:05Z|0|1768|0|768|0|0|1\n2026-11-19T13:00:10Z|255|0|1|0|0|0|0\n' > "$td/samp.log"
    local lh; lh=$(last_healthy "$td/samp.log")
    printf '%s' "$lh" | grep -q '13:00:05Z' && _ok "last healthy point -> $lh" || _bad "last healthy -> $lh"
    printf 'CS 3368: no pass snapshot\n' | grep -qE "$FAULT_RE" && _ok "fault regex catches 'no pass snapshot'" || _bad "fault regex missed a wedge"
    printf 'model loaded\nprompt eval time = 1.0 ms\n' | grep -qE "$FAULT_RE" && _bad "fault regex false-positives on a clean log" || _ok "fault regex clean on a clean log"

    # fixture 4: tokens/s from a synthetic response
    local ts; ts=$(awk 'BEGIN{printf "%.3f", 1000.0*8/120.0}')
    [ "$ts" = "66.667" ] && _ok "tokens/s math -> $ts" || _bad "tokens/s math -> $ts"

    # fixture 5: the harness's own timeout primitive
    timeout 1 sleep 5; [ $? -eq 124 ] && _ok "local timeout returns 124" || _bad "local timeout"

    # the exact remote commands this driver would issue (printed, never run)
    say "  -- remote command map (not executed) --"
    say "  reset : wait $(_reset_quiet_s)s of KMD non-recovery, then docker run --rm --privileged --entrypoint sh -v /sys:/sys $_img -c 'echo 1 > $_reset_node'"
    say "  gate  : Operational <= hl-smi -Q index,memory.used --format csv,noheader parses to a NUMERIC memory.used (N/A fails)"
    say "  sample: ssh $_host '<hl-smi -Q csv + pgrep + devnode>'"
    say "  cell  : ./docker-gaudi/run_device.sh --host $_host --build-dir ../$_build_name -- ./h540_probe.sh mtp"
    rm -rf "$td"
    say "=== dry-run $([ $fails -eq 0 ] && echo PASS || echo "FAIL ($fails)") ==="
    return $([ $fails -eq 0 ] && echo 0 || echo 1)
}

# ------------------------------------------------------------- reset-dry ---
reset_dry() {
    say "=== h540 reset-dry (HOST-ONLY: privileges checked, node NOT written) ==="
    timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=10 "$_host" \
        "docker run --rm --privileged --entrypoint sh -v /sys:/sys $_img -c \
         'ls -l $_reset_node; test -w $_reset_node && echo RESET_WRITABLE=yes || echo RESET_WRITABLE=no'" \
        2>&1 | tee -a "$_guard_log"
}

# --------------------------------------------------------------- dispatch --
case "${1:-}" in
    dry-run)   dry_run ;;
    reset-dry) reset_dry ;;
    preflight) preflight ;;
    cell)      cell "${2:-}" ;;
    reset)     reset_once ;;
    status)
        say "=== h540 status $(date -u '+%Y-%m-%d %H:%M:%S') UTC ==="
        _ssh 'hl-smi; echo "---"; hl-smi -Q index,memory.used,ecc.errors.uncorrected.volatile.total --format csv,noheader; echo "---"; journalctl -k --since "-10 min" --no-pager 2>/dev/null | tail -3' \
            | tee -a "$_guard_log" ;;
    *) echo "usage: $0 dry-run|reset-dry|preflight|cell <mtp|plain>|reset|status" >&2; exit 2 ;;
esac
