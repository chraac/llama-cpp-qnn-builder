#!/bin/bash
# h31 probe — item 0, the `-nkvo 1` device-allocation trap.
#
# One arm per invocation (the plan's rule: a wedged CS costs one container, so
# never let one arm's hang poison the next). Usage, from the card container:
#   ./h31_probe.sh <arm>
#
#   ctl     shipped tree, 1B Q8_0 tg16 -nkvo 1            (control, must be green)
#   slot    GGML_GAUDI_D6_SLOT=1  (h30's own-allocation form)   -> reproduce
#   slot0   GGML_GAUDI_D6_SLOT=1 -nkvo 0                    (the arm h30 calls fine)
#   slotnx  GGML_GAUDI_D6_SLOT=1 GGML_GAUDI_CROSS_GRAPH=0   (was the alloc in flight?)
#   ac      GGML_GAUDI_ALLOC_PROBE=construct                (before any graph)
#   af      GGML_GAUDI_ALLOC_PROBE=first                    (first op, mid-graph)
#   am      GGML_GAUDI_ALLOC_PROBE=matmul                   (from a GEMV)
#   an      GGML_GAUDI_ALLOC_PROBE=norm                     (from RMS_NORM)
#   amd     GGML_GAUDI_ALLOC_PROBE=matmul_drain             (drain, then alloc)
#   all     run every arm above in sequence (wedges poison the tail)
#
# Every arm is 1B Q8_0 `-p 1 -n 16 -nkvo 1 -r 1` unless the arm name says -nkvo
# 0. GGML_GAUDI_LAUNCH_TIMING gives the chunk/quantize census; the probe's own
# line is `[gaudi-probe] extra 1 MiB alloc at ...`.
cd /mnt/build_gaudi || exit 1
export LD_LIBRARY_PATH=/mnt/build_gaudi:$LD_LIBRARY_PATH
export GGML_GAUDI_LAUNCH=hlthunk
export GGML_GAUDI_KERNEL_PATH=/mnt/build_gaudi/kernels
export GGML_GAUDI_REQUIRE_DEVICE=1
export GGML_GAUDI_LAUNCH_TIMING=1

M1=models/meta-llama_Meta-Llama-3.2-1B-Instruct-bf16-Q8_0.gguf
MQ4K=models/meta-llama_Meta-Llama-3.2-1B-Instruct-Q4_K_M.gguf
M27=models/Qwen3.8-27B-q4.gguf
LM="-lm dio"

mem() { free -m | awk -v t="$1" '/^Mem:/ {printf "--- mem %s: used %d MB, avail %d MB ---\n", t, $3, $7}'; }

arm_run() { # tag kvoff env...
    local tag="$1" kv="$2"; shift 2
    mem "before $tag"
    echo "=== arm $tag (-nkvo $kv) $* ==="
    local log="/tmp/h31_$tag.log"
    local t0=$(date +%s)
    env "$@" ./llama-bench -m $M1 -p 1 -n 16 -ngl 99 -nkvo "$kv" -r 1 $LM >"$log" 2>&1
    local rc=$? dt=$(( $(date +%s) - t0 ))
    if [ $rc -ne 0 ]; then
        echo "  !! $tag FAILED rc=$rc after ${dt}s"
        grep -E '\[gaudi-probe\]|timeout|timed out|EBUSY|failed' "$log" | tail -8 | sed 's/^/  ! /'
    else
        grep -E '\| +(pp1|tg16) +\|' "$log" | sed 's/^/  /'
        grep -E '\[gaudi-timing\] --- (quantize|chunks|host maps)' "$log" | sed 's/^/  /'
    fi
    grep -E '\[gaudi-device\] hlthunk launcher' "$log" | head -1 | sed 's/^/  /'
    grep -E '\[gaudi-probe\]' "$log" | head -2 | sed 's/^/  /'
    mem "after $tag"
    echo "  ($tag took ${dt}s, rc=$rc)"
}

stage="${1:-ctl}"
echo "### h31 probe stage: $stage ($(date -u +%Y-%m-%dT%H:%M:%SZ))  rev $(cat build_rev.txt)"

# Every arm carries its own control: the same container first measures the
# shipped form, so an arm's delta is not confounded by run order or device
# warm-up. `ctl` alone is the control.
case "$stage" in
ctl)    arm_run ctl    1 ;;
*)      arm_run pre_ctl 1 ;;
esac
case "$stage" in
ctl)    arm_run ctl    1 ;;
nod6)   arm_run nod6   1 GGML_GAUDI_D6=0 ;;
slot)   arm_run slot   1 GGML_GAUDI_D6_SLOT=1 ;;
slot2)  arm_run slot2  1 GGML_GAUDI_D6_SLOT=2 ;;
slot0)  arm_run slot0  0 GGML_GAUDI_D6_SLOT=1 ;;
slotnx) arm_run slotnx 1 GGML_GAUDI_D6_SLOT=1 GGML_GAUDI_CROSS_GRAPH=0 ;;
ac)     arm_run ac     1 GGML_GAUDI_ALLOC_PROBE=construct ;;
ac0)    arm_run ac0    0 GGML_GAUDI_ALLOC_PROBE=construct ;;
addr)   # where do the planes land? first vAs of w_q/w_d/x_q per arm
        arm_run addr_ctl 1 GGML_GAUDI_Q8_TRACE=1
        arm_run addr_ac  1 GGML_GAUDI_ALLOC_PROBE=construct GGML_GAUDI_Q8_TRACE=1
        ;;
af)     arm_run af     1 GGML_GAUDI_ALLOC_PROBE=first ;;
am)     arm_run am     1 GGML_GAUDI_ALLOC_PROBE=matmul ;;
an)     arm_run an     1 GGML_GAUDI_ALLOC_PROBE=norm ;;
amd)    arm_run amd    1 GGML_GAUDI_ALLOC_PROBE=matmul_drain ;;
ab)     # is the shipped-vs-slot gap run-order or real? two rounds, interleaved
        arm_run ab_ctl1  1
        arm_run ab_slot1 1 GGML_GAUDI_D6_SLOT=1
        arm_run ab_ctl2  1
        arm_run ab_slot2 1 GGML_GAUDI_D6_SLOT=1
        ;;
text)
    # -nkvo 1 numerics were never text-checked at h30 (its `text` gate runs the
    # default -nkvo 0). Compare device shipped / device slot / stub reference.
    STUB="GGML_GAUDI_FAKE=/mnt/build_gaudi/libggml-gaudi-stub.so GGML_GAUDI_STUB_COMPUTE=1 GGML_GAUDI_LAUNCH=auto"
    gen() { # outfile env-prefix...
        local out="$1" log="$1.log"; shift
        env "$@" timeout 300 ./llama-cli -m $M1 -ngl 99 -nkvo -p France -n 16 \
            --temp 0 -st </dev/null >"$log" 2>&1
        sed -n '/^> France$/,/^Exiting/p' "$log" \
            | grep -v -E '^\[gaudi-|t/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' > "$out"
        echo "  $(basename "$out"): $(wc -l < "$out") lines"
        [ -s "$out" ] || tail -6 "$log" | sed 's/^/    ! /'
    }
    gen /tmp/h31_t_shipped
    gen /tmp/h31_t_slot   GGML_GAUDI_D6_SLOT=1
    gen /tmp/h31_t_stub   $STUB
    for a in slot stub; do
        if diff -q /tmp/h31_t_shipped /tmp/h31_t_$a >/dev/null 2>&1; then
            echo "  shipped vs $a: MATCH (byte-identical)"
        else
            echo "  shipped vs $a: DIFF"; diff /tmp/h31_t_shipped /tmp/h31_t_$a | head -8 | sed 's/^/    /'
        fi
    done
    ;;
va)     # the first GEMV's weight/plane VAs, ctl vs extra-alloc vs env-noise
        # (OP_TRACE survives llama-bench's log level: it uses fprintf)
        for tag in va_ctl va_ac va_noise; do
            extra=""
            [ "$tag" = va_ac ] && extra="GGML_GAUDI_ALLOC_PROBE=construct"
            [ "$tag" = va_noise ] && extra="GGML_GAUDI_H31_NOISE=1"
            echo "=== $tag ==="
            env GGML_GAUDI_OP_TRACE=1 $extra ./llama-bench -m $M1 -p 1 -n 1 -ngl 99 \
                -nkvo 1 -r 1 $LM >"/tmp/h31_$tag.log" 2>&1
            grep -E "\[gaudi-op\] MUL_MAT|\[gaudi-d6\]|\[gaudi-probe\]" "/tmp/h31_$tag.log" \
                | head -4 | sed 's/^/  /'
            grep -E "\[gaudi-devalloc\]|\[gaudi-hostalloc\]|\[gaudi-hostmap\]" "/tmp/h31_$tag.log" \
                | head -10 | sed 's/^/  /'
            grep -E '\| +tg1 +\|' "/tmp/h31_$tag.log" | sed 's/^/  /'
        done
        ;;
b27slot) # item 0 falsifier, second half: the slot form on the 27B (Q4_0)
        mem "before 27B slot"
        echo "=== arm b27_slot (-nkvo 1) GGML_GAUDI_D6_SLOT=1 ==="
        env GGML_GAUDI_D6_SLOT=1 ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 1 $LM             >/tmp/h31_b27slot.log 2>&1
        if [ $? -ne 0 ]; then
            echo "  !! failed"; tail -8 /tmp/h31_b27slot.log | sed 's/^/  ! /'
        else
            grep -E '\| +(pp32|tg16) +\|' /tmp/h31_b27slot.log | sed 's/^/  /'
            grep -E '\[gaudi-device\] hlthunk launcher' /tmp/h31_b27slot.log | head -1 | sed 's/^/  /'
        fi
        mem "after 27B slot"
        ;;
slotnow) # the slot form on the current tree (D4 shipped on), 1B Q8_0 -nkvo 1
        arm_run slotnow 1 GGML_GAUDI_D6_SLOT=1
        ;;
envnames3) # the boundary: adding "A=" (+3 B) vs "A=x" (+4 B) to the block
        arm_run e3_a0  1 A=
        arm_run e3_ax  1 A=x
        arm_run e3_ab  1 AB=
        arm_run e3_abc 1 ABC=
        arm_run e3_none 1
        ;;
envnames2) # name or value? A=1 vs A=x, D6=x vs D6=1
        arm_run e2_a1   1 A=1
        arm_run e2_ax   1 A=x
        arm_run e2_d6x  1 GGML_GAUDI_D6=x
        arm_run e2_d6z  1 GGML_GAUDI_D6=0
        arm_run e2_none 1
        ;;
envnames) # is the flip the extra ENTRY or the specific knob? h30's
        # GGML_GAUDI_D6=1 arm measured fast; h31's A=x measured slow.
        arm_run en_none  1
        arm_run en_a     1 A=x
        arm_run en_d6on  1 GGML_GAUDI_D6=1
        arm_run en_d6off 1 GGML_GAUDI_D6=0
        arm_run en_noise 1 GGML_GAUDI_H31_NOISE=1
        arm_run en_both  1 GGML_GAUDI_D6=1 A=x
        ;;
align)  # the -nkvo 1 regime is a function of the ENV BLOCK LENGTH: a 16-byte
        # assignment (GGML_GAUDI_D6=1) stays in the fast class, 19..27-byte
        # seams land in the slow one. Sweep the assignment length 12..22.
        for L in 1 2 3 4 5 6 7 8 9 10 11 12; do
            val=$(printf '%*s' "$L" '' | tr ' ' x)
            arm_run "al_$L" 1 "A=$val"
        done
        ;;
b27ctl) # 27B: -nkvo 1 is the only arm available (device KV aborts on SCALE),
        # so a layout-dependent number here would poison every 27B gate.
        mem "before 27B ctl"
        echo "=== arm b27_ctl (-nkvo 1) ==="
        ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 1 $LM >/tmp/h31_b27ctl.log 2>&1
        grep -E '\| +(pp32|tg16) +\|' /tmp/h31_b27ctl.log | sed 's/^/  /'
        grep -E '\[gaudi-timing\] --- (quantize|chunks|host maps)' /tmp/h31_b27ctl.log | sed 's/^/  /'
        mem "after 27B ctl"
        ;;
b27noise)
        mem "before 27B noise"
        echo "=== arm b27_noise (-nkvo 1) GGML_GAUDI_H31_NOISE=1 ==="
        env GGML_GAUDI_H31_NOISE=1 ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 1 $LM \
            >/tmp/h31_b27noise.log 2>&1
        grep -E '\| +(pp32|tg16) +\|' /tmp/h31_b27noise.log | sed 's/^/  /'
        grep -E '\[gaudi-timing\] --- (quantize|chunks|host maps)' /tmp/h31_b27noise.log | sed 's/^/  /'
        mem "after 27B noise"
        ;;
d4)     # item 1 falsifier: 1B Q8_0 -nkvo 0 (the layout lottery does not
        # reach this arm), pp32 + tg16, D4 off vs on, interleaved.
        for t in off on off2 on2; do
            v=0
            case "$t" in on|on2) v=1 ;; esac
            echo "=== arm d4_$t (GGML_GAUDI_D4=$v) ==="
            env GGML_GAUDI_D4=$v ./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM                 >/tmp/h31_d4_$t.log 2>&1
            if [ $? -ne 0 ]; then
                echo "  !! failed"; tail -8 /tmp/h31_d4_$t.log | sed 's/^/  ! /'
            else
                grep -E '\| +(pp32|tg16) +\|' /tmp/h31_d4_$t.log | sed 's/^/  /'
                grep -E '\[gaudi-timing\] --- (quantize|chunks)' /tmp/h31_d4_$t.log | tail -4 | sed 's/^/  /'
            fi
        done
        ;;
gates1) # 1B gate table with the shipped default (D4 on)
        echo "=== 1B Q8_0 (shipped default) ==="
        ./llama-bench -m $M1 -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM >/tmp/h31_g1b.log 2>&1
        grep -E '\| +(pp32|tg16) +\|' /tmp/h31_g1b.log | sed 's/^/  /'
        echo "=== 1B Q4_K_M (shipped default) ==="
        ./llama-bench -m $MQ4K -p 32 -n 16 -ngl 99 -nkvo 0 -r 3 $LM >/tmp/h31_g1bk.log 2>&1
        grep -E '\| +(pp32|tg16) +\|' /tmp/h31_g1bk.log | sed 's/^/  /'
        echo "=== card MUL_MAT op gate ==="
        ./test-backend-ops -b GAUDI0 -o MUL_MAT 2>&1 | grep -E "tests passed|backends passed" | head -3
        echo "=== determinism (default) ==="
        env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64             ./p1_race.sh | grep -E "^run |determinism:"
        ;;
gates27)
        mem "before 27B gate"
        echo "=== 27B Q4_0 (shipped default) ==="
        ./llama-bench -m $M27 -p 32 -n 16 -ngl 99 -nkvo 1 -r 2 $LM >/tmp/h31_g27.log 2>&1
        grep -E '\| +(pp32|tg16) +\|' /tmp/h31_g27.log | sed 's/^/  /'
        grep -E '\[gaudi-device\] hlthunk launcher' /tmp/h31_g27.log | head -1 | sed 's/^/  /'
        mem "after 27B gate"
        ;;
d4trace) # is the fused launch actually taken? one token, OP_TRACE, count it
        for v in 0 1; do
            echo "=== d4trace D4=$v ==="
            env GGML_GAUDI_D4=$v GGML_GAUDI_OP_TRACE=1 ./llama-bench -m $M1 -p 1 -n 1                 -ngl 99 -nkvo 0 -r 1 $LM >/tmp/h31_d4trace_$v.log 2>&1
            echo "  fused launches: $(grep -c '\[gaudi-d4\] fused' /tmp/h31_d4trace_$v.log)"
            grep -E '\[gaudi-d4\] cand' /tmp/h31_d4trace_$v.log | head -6 | sed 's/^/  /'
            grep -E '\[gaudi-op\] MUL_MAT' /tmp/h31_d4trace_$v.log | head -6 | sed 's/^/  /'
            grep -E '\| +tg1 +\|' /tmp/h31_d4trace_$v.log | sed 's/^/  /'
        done
        ;;
d4gate) # card MUL_MAT op gate with the fused path on
        echo "=== MUL_MAT gate, GGML_GAUDI_D4=1 ==="
        env GGML_GAUDI_D4=1 ./test-backend-ops -b GAUDI0 -o MUL_MAT 2>&1             | grep -E "tests passed|backends passed|FAIL|Error" | head -6
        ;;
d4text) # device D4=1 text vs the stub reference (the stub has no fused body)
    STUB="GGML_GAUDI_FAKE=/mnt/build_gaudi/libggml-gaudi-stub.so GGML_GAUDI_STUB_COMPUTE=1 GGML_GAUDI_LAUNCH=auto"
    gen() { local out="$1" log="$1.log"; shift
        env "$@" timeout 300 ./llama-cli -m $M1 -ngl 99 -p France -n 16 --temp 0 -st             </dev/null >"$log" 2>&1
        sed -n '/^> France$/,/^Exiting/p' "$log"             | grep -v -E '^\[gaudi-|t/s|llama_perf|^[[:space:]]*$|^Exiting|^> France' > "$out"
        echo "  $(basename "$out"): $(wc -l < "$out") lines"
        [ -s "$out" ] || tail -6 "$log" | sed 's/^/    ! /'
    }
    gen /tmp/h31_d4t_dev  GGML_GAUDI_D4=1
    gen /tmp/h31_d4t_stub GGML_GAUDI_D4=0 $STUB
    if diff -q /tmp/h31_d4t_dev /tmp/h31_d4t_stub >/dev/null 2>&1; then
        echo "  D4=1 device vs stub: MATCH (byte-identical)"
    else
        echo "  D4=1 device vs stub: DIFF"; diff /tmp/h31_d4t_dev /tmp/h31_d4t_stub | head -8 | sed 's/^/    /'
    fi
    ;;
d4det)  # determinism, D4 off vs on. LAUNCH_TIMING must be OFF: p1_race
        # hashes the captured text, and the teardown census lands inside it.
        for v in 0 1; do
            echo "=== det D4=$v ==="
            env -u GGML_GAUDI_LAUNCH_TIMING P1_MODEL=$M1 P1_RUNS=8 P1_TOK=64                 GGML_GAUDI_D4=$v ./p1_race.sh | grep -E "^run |determinism:"
        done
        ;;
hp)     # is the 77<->55 regime flip the host KV cache's page size? Both arms
        # carry the same variable (differing only in value) so the env layout
        # is identical -- the confound this whole stage is about.
        arm_run hp_off  1 GGML_GAUDI_HOST_HUGEPAGE=0
        arm_run hp_on   1 GGML_GAUDI_HOST_HUGEPAGE=1
        arm_run hp_off2 1 GGML_GAUDI_HOST_HUGEPAGE=0
        arm_run hp_on2  1 GGML_GAUDI_HOST_HUGEPAGE=1
        ;;
envtest) # does the *environment size* alone flip 77 <-> 55? (no code path reads it)
        arm_run et_none1  1
        arm_run et_dummy1 1 GGML_GAUDI_H31_NOISE=1
        arm_run et_none2  1
        arm_run et_dummy2 1 GGML_GAUDI_H31_NOISE=1
        arm_run et_none3  1
        ;;
sweep)  # placement lottery: N extra 768 MiB pages at construction, N = 0..3
        arm_run sw0 1 GGML_GAUDI_ALLOC_PROBE=off
        arm_run sw1 1 GGML_GAUDI_ALLOC_PROBE=construct1
        arm_run sw2 1 GGML_GAUDI_ALLOC_PROBE=construct2
        arm_run sw3 1 GGML_GAUDI_ALLOC_PROBE=construct3
        ;;
all)
    for a in ctl ac af am an amd slot slotnx slot0; do "$0" "$a"; done
    ;;
*) echo "unknown arm '$stage' (ctl|slot|slot0|slotnx|ac|af|am|an|amd|all)"; exit 1 ;;
esac

echo "### h31 probe stage '$stage' done"
