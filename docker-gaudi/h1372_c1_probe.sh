#!/bin/bash
# h1372 candidate C1 -- the pre-registered model-free falsifier ladder for the
# fused pass closer (GGML_GAUDI_BATCH_CLOSER_FUSED, default OFF).
#
# Same-binary, one process per arm (the backend's knobs are process-lifetime
# constructor reads). All inherited GGML_GAUDI_* / GAUDI_SUBMIT are removed per
# arm; only the arm's own knobs are set. Model-free: `gaudi-pass21-probe` on
# the profiling tree, cache ON (L10 hits > 0 required) with host-page mailbox.
#
#   ./h1372_c1_probe.sh [arm ...]      (default: all C1 arms)
#
# Arms: 30-steady-sample timing arms (n01 / n08 / p8 / p16, OFF vs ON), short
# traced census arms (SCAL_PASS_TRACE + BATCH_TRACE), and the two closer
# diagnostics combined with the fused knob (CLOSER_NOP, ORDER_NOSPIN) proving
# the fused mode is ignored by name and the diagnostic arm is unchanged.
# Outputs under $H_OUT (default /mnt/run_logs/gaudi/phase4n_c1):
#   h1372c1_<arm>.<rev>.log / .csv
#   h1372c1_summary.<rev>.log
set -u

PFX=h1372c1
TREE="${H_TREE:-/mnt/build_gaudi}"
OUT="${H_OUT:-/mnt/run_logs/gaudi/phase4n_c1}"
ITERS="${H_ITERS:-30}"
WARMUP="${H_WARMUP:-5}"
TMO="${H_TIMEOUT:-90}"
BIN=./gaudi-pass21-probe

# Fields: ops|k|rows|cache|ppg|iters|warmup|flags|envs|bwant|mustgrep
arm_spec() {
    case "$1" in
        n01_off)  echo "1|5120|1|1|1||| | |4| " ;;
        n01_on)   echo "1|5120|1|1|1||||GGML_GAUDI_BATCH_CLOSER_FUSED=1|3|closer uses the fused wait+publish kernel" ;;
        n08_off)  echo "8|5120|1|1|1|||| |11| " ;;
        n08_on)   echo "8|5120|1|1|1||||GGML_GAUDI_BATCH_CLOSER_FUSED=1|10|closer uses the fused wait+publish kernel" ;;
        p8_off)   echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=8 GGML_GAUDI_MIN_ITEMS_PER_PART=0|18| " ;;
        p8_on)    echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=8 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_BATCH_CLOSER_FUSED=1|17|closer uses the fused wait+publish kernel" ;;
        p16_off)  echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0|34| " ;;
        p16_on)   echo "1|128|48|1|1||||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_BATCH_CLOSER_FUSED=1|33|closer uses the fused wait+publish kernel" ;;
        c_n01_off) echo "1|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1|4| " ;;
        c_n01_on)  echo "1|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_BATCH_CLOSER_FUSED=1|3|closer_fused chunk" ;;
        c_n08_off) echo "8|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1|11| " ;;
        c_n08_on)  echo "8|5120|1|1|1|5|2||GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_BATCH_CLOSER_FUSED=1|10|closer_fused chunk" ;;
        c_p8_off)  echo "1|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=8 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1|18| " ;;
        c_p8_on)   echo "1|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=8 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_BATCH_CLOSER_FUSED=1|17|closer_fused chunk" ;;
        c_p16_off) echo "1|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1|34| " ;;
        c_p16_on)  echo "1|128|48|1|1|5|2||GGML_GAUDI_TPC_PARTS=16 GGML_GAUDI_MIN_ITEMS_PER_PART=0 GGML_GAUDI_SCAL_PASS_TRACE=1 GGML_GAUDI_BATCH_TRACE=1 GGML_GAUDI_BATCH_CLOSER_FUSED=1|33|closer_fused chunk" ;;
        clnop_on)  echo "1|5120|1|1|1|5|2||GGML_GAUDI_BATCH_CLOSER_NOP=1 GGML_GAUDI_BATCH_CLOSER_FUSED=1|4|GGML_GAUDI_BATCH_CLOSER_FUSED ignored" ;;
        nospin_on) echo "1|5120|1|1|1|5|2||GGML_GAUDI_ORDER_NOSPIN=1 GGML_GAUDI_BATCH_CLOSER_FUSED=1|2|GGML_GAUDI_BATCH_CLOSER_FUSED ignored" ;;
        *) return 1 ;;
    esac
}

ALL_ARMS='n01_off n01_on n08_off n08_on p8_off p8_on p16_off p16_on
    c_n01_off c_n01_on c_n08_off c_n08_on c_p8_off c_p8_on c_p16_off c_p16_on
    clnop_on nospin_on'

die() { echo "$PFX: $*" >&2; exit 1; }

ARMS="$*"
[ -n "$ARMS" ] || ARMS="$ALL_ARMS"

[ -d "$TREE" ] || die "no such tree: $TREE"
TREE_ABS="$(cd "$TREE" && pwd -P)" || die "cannot enter $TREE"
cd "$TREE_ABS" || exit 1
[ -x "$BIN" ] || die "$TREE_ABS/$BIN missing or not executable (build gaudi-pass21-probe, profiling tree)"
[ -f build_rev.txt ] || die "$TREE_ABS has no build_rev.txt"
REV="$(head -n 1 build_rev.txt 2>/dev/null | tr -d '\r\n' | sed 's/[^A-Za-z0-9._-]/_/g')"
[ -n "$REV" ] || REV=unknown
for _f in tpc_func_lut.bin tpc_func_lut32.bin; do
    [ -s "$TREE_ABS/kernels/$_f" ] || die "LUT missing: kernels/$_f"
done
[ -s "$TREE_ABS/kernels/closer_fused_gaudi2.o" ] || die "closer_fused ELF missing: kernels/closer_fused_gaudi2.o"
mkdir -p "$OUT" || die "cannot create $OUT"

# never inherit a knob: every GGML_GAUDI_* and GAUDI_SUBMIT is removed per arm
UNSET_ARGS=()
for _k in $(env | sed -n 's/^\(GGML_GAUDI_[A-Za-z0-9_]*\)=.*/\1/p' | sort -u); do
    UNSET_ARGS+=(-u "$_k")
done
UNSET_ARGS+=(-u GAUDI_SUBMIT)
export LD_LIBRARY_PATH="$TREE_ABS:/usr/local/lib"

say() { echo "$@" | tee -a "$SUMLOG"; }

SUMLOG="$OUT/${PFX}_summary.$REV.log"
say "== $PFX $(date -u +%Y-%m-%dT%H:%M:%SZ) tree=$TREE_ABS rev=$REV container=$(hostname) arms=$ARMS =="
say "  binaries: gaudi-pass21-probe=$(md5sum "$BIN" 2>/dev/null | awk '{print $1}') libggml-gaudi.so=$(md5sum libggml-gaudi.so 2>/dev/null | awk '{print $1}') closer_fused_gaudi2.o=$(md5sum kernels/closer_fused_gaudi2.o 2>/dev/null | awk '{print $1}')"
say "  iters=$ITERS warmup=$WARMUP timeout=${TMO}s env-clean: all inherited GGML_GAUDI_*/GAUDI_SUBMIT unset per arm"

FAULTS=0
for a in $ARMS; do
    spec="$(arm_spec "$a")" || die "unknown arm '$a'"
    IFS='|' read -r ops k rows cache ppg s_iters s_warm pflags envs bwant mustgrep <<< "$spec"
    pflags="$(printf '%s' "$pflags" | sed 's/^ *//;s/ *$//')"
    envs="$(printf '%s' "$envs" | sed 's/^ *//;s/ *$//')"
    bwant="$(printf '%s' "$bwant" | sed 's/^ *//;s/ *$//')"
    mustgrep="$(printf '%s' "$mustgrep" | sed 's/^ *//;s/ *$//')"
    [ -n "$ops" ] || ops=1
    [ -n "$k" ] || k=5120
    [ -n "$rows" ] || rows=1
    [ -n "$cache" ] || cache=1
    [ -n "$ppg" ] || ppg=1
    [ -n "$s_iters" ] || s_iters="$ITERS"
    [ -n "$s_warm" ] || s_warm="$WARMUP"
    log="$OUT/${PFX}_${a}.$REV.log"
    csv="$OUT/${PFX}_${a}.$REV.csv"
    rm -f "$log" "$csv"
    run_env=("GGML_GAUDI_KERNEL_PATH=$TREE_ABS/kernels" "GGML_GAUDI_REQUIRE_LUTS=1"
             "GGML_GAUDI_LAUNCH=hlthunk" "GGML_GAUDI_PASS_CACHE=$cache"
             "GGML_GAUDI_PROFILE=$csv" "GGML_GAUDI_LAUNCH_TIMING=1"
             "GGML_GAUDI_SCAL_PASS_TIMING=1")
    for _e in $envs; do run_env+=("$_e"); done
    binargs=(--ops "$ops" --k "$k" --rows "$rows" --iters "$s_iters" --warmup "$s_warm")
    for _f in $pflags; do binargs+=("$_f"); done
    timeout "$TMO" env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} ${run_env[@]+"${run_env[@]}"} \
        "$BIN" "${binargs[@]}" > "$log" 2>&1
    rc=$?

    cfgline="$(grep -a '^\[H1370 CFG\]' "$log" | tail -1)"
    chkline="$(grep -a '^\[H1370 CHECK\]' "$log" | tail -1)"
    passline="$(grep -a '^\[H1370 PASS21\]' "$log" | tail -1)"
    l10="$(grep -a 'L10 pass cache FINAL:' "$log" | tail -1 | sed 's/^\[gaudi-timing\] --- //')"
    mb="$(grep -a 'mailbox host:' "$log" | tail -1 | sed 's/^\[gaudi-timing\] --- //')"
    spt="$(grep -a '^\[scal-pass-timing\]' "$log" | tail -1)"
    chunkline="$(grep -a -e '--- chunks:' "$log" | tail -1 | sed 's/^\[gaudi-timing\] --- //')"
    knobsline="$(grep -a '^\[gaudi-knobs\]' "$log" | tail -1)"
    knobsset="$(printf '%s' "$knobsline" | grep -oE '(GGML_GAUDI_|GAUDI_)[A-Za-z0-9_]+=[^ ]+' | grep -vE '=\(unset\)|=\(empty\)' | tr '\n' ' ' | sed 's/ $//')"
    trace_n=$(grep -a -c 'gaudi-scal-pass\] pass=' "$log" 2>/dev/null || true)
    trace_n=${trace_n:-0}
    traceline="$(grep -a 'gaudi-scal-pass\] pass=' "$log" | tail -1)"
    fusedchunks=$(grep -a -c 'closer_fused chunk' "$log" 2>/dev/null || true)
    fusedchunks=${fusedchunks:-0}
    ignored_n=$(grep -a -c 'GGML_GAUDI_BATCH_CLOSER_FUSED ignored' "$log" 2>/dev/null || true)
    ignored_n=${ignored_n:-0}
    npass=$(grep -a -c '^pass,' "$csv" 2>/dev/null || true)
    npass=${npass:-0}
    ngraph=$(grep -a -c '^graph,' "$csv" 2>/dev/null || true)
    ngraph=${ngraph:-0}

    exp_rows="$(( (s_iters + s_warm) * ppg ))"
    skip="$(( s_warm * ppg ))"
    take="$(( s_iters * ppg ))"
    rowstat="$(awk -v skip="$skip" -v take="$take" -v ops_want="$ops" -v ppg="$ppg" -v bwant="$bwant" -F, '
         $1=="pass" { tot++; a=$5+0; b=$6+0;
           if (tot > skip && tot <= skip+take) {
             n++; v[n]=$4; s+=$4; if(n==1||$4<mn)mn=$4; if(n==1||$4>mx)mx=$4;
             opsum+=a; bcnt[b]++;
             if(ppg==1 && a!=ops_want) bada++;
             if(bwant!="" && b!=bwant) badb++;
           }
           allops+=a;
         }
         END {
           if(!n){print "n=0"; exit}
           for(i=2;i<=n;i++){key=v[i];j=i-1;while(j>=1&&v[j]>key){v[j+1]=v[j];j--}v[j+1]=key}
           med=(n%2==1)?v[(n+1)/2]:(v[n/2]+v[n/2+1])/2;
           p10=v[int(n*0.10)+1]; p90=v[int(n*0.90)+1];
           printf "n=%d mean=%.2f med=%.2f p10=%.2f p90=%.2f min=%.2f max=%.2f opsum=%d allops=%d bada=%d badb=%d b=", n, s/n, med, p10, p90, mn, mx, opsum, allops, bada+0, badb+0;
           for(k in bcnt) printf "%s:%d ", k, bcnt[k];
           print ""
         }' "$csv" 2>/dev/null | tr -d '\r')"
    [ -n "$rowstat" ] || rowstat="n=0"
    opsum_got=$(printf '%s' "$rowstat" | sed -n 's/.* opsum=\([0-9]*\).*/\1/p')
    allops_got=$(printf '%s' "$rowstat" | sed -n 's/.* allops=\([0-9]*\).*/\1/p')
    badb_got=$(printf '%s' "$rowstat" | sed -n 's/.* badb=\([0-9]*\).*/\1/p')
    bad=0
    [ "$rc" -eq 0 ] || bad=1
    printf '%s\n' "$chkline" | grep -q 'ok=1$' || bad=1
    printf '%s\n' "$passline" | grep -q 'ok=1$' || bad=1
    [ "$npass" -eq "$exp_rows" ] || bad=1
    [ "$ngraph" -eq "$((s_iters + s_warm))" ] || bad=1
    printf '%s\n' "$rowstat" | grep -q ' bada=0 ' || bad=1
    if [ -n "$bwant" ]; then
        [ "${badb_got:-1}" = "0" ] || bad=1
    fi
    [ "$opsum_got" = "$(( s_iters * ops ))" ] || bad=1
    [ "$allops_got" = "$(( (s_iters + s_warm) * ops ))" ] || bad=1
    [ -n "$knobsline" ] || bad=1
    printf '%s\n' "$knobsline" | grep -q "GGML_GAUDI_PASS_CACHE=$cache" || bad=1
    if [ "$cache" = 1 ]; then
        printf '%s\n' "$l10" | grep -Eq 'FINAL: [1-9][0-9]* hits' || bad=1
    fi
    # armed fused knob must be shown resolved; any arm not asking for it must
    # not have it resolved to anything but unset/empty/"0"
    case " $envs " in
        *" GGML_GAUDI_BATCH_CLOSER_FUSED=1 "*)
            printf '%s\n' "$knobsline" | grep -q 'GGML_GAUDI_BATCH_CLOSER_FUSED=1' || bad=1
            ;;
        *)
            printf '%s\n' "$knobsline" | grep -Eq 'GGML_GAUDI_BATCH_CLOSER_FUSED=(1|[^0(][^ ]*)' && bad=1
            ;;
    esac
    if [ -n "$mustgrep" ]; then
        grep -aqF "$mustgrep" "$log" || bad=1
    fi
    # a fused arm that engaged the kernel must not show another closer path's
    # engagement line; the diagnostic arms must show the ignored line exactly once
    case "$a" in
        clnop_on|nospin_on)
            [ "$ignored_n" -eq 1 ] || bad=1
            ;;
        *_on)
            [ "$ignored_n" -eq 0 ] || bad=1
            ;;
    esac

    say "ARM $a rev=$REV rc=$rc cache=$cache ops=$ops k=$k rows=$rows ppg=$ppg iters=$s_iters warmup=$s_warm passrows=$npass graphs=$ngraph result=$([ $bad -eq 0 ] && echo ok || echo fault)"
    say "  CFG   $cfgline"
    say "  CHECK $chkline"
    say "  PASS21 $passline"
    say "  ROWS  pass $rowstat"
    say "  L10   ${l10:-none}"
    say "  MAIL  ${mb:-none}"
    say "  SPT   ${spt:-none}"
    say "  CHUNKS $chunkline"
    say "  KNOBS ${knobsset:-none}"
    if [ "$trace_n" -gt 0 ]; then
        say "  TRACE n=$trace_n fused_chunk_lines=$fusedchunks last=$traceline"
    fi
    if [ "$bad" -ne 0 ]; then
        FAULTS=$((FAULTS + 1))
        say "  !! FAULT detail: $(grep -aE 'FAIL|ERROR|not completed|STALLED|Segmentation|Aborted|refused' "$log" | tail -3 | tr '\n' ' ')"
    fi
done
say "[$PFX DONE] faults=$FAULTS arms=$(echo $ARMS | wc -w)"
[ "$FAULTS" -eq 0 ]
