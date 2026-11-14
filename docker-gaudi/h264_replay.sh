#!/bin/bash
# h264 -- rebuild the production MME capture toolchain and drive capture + replay.
#
# Runs on the CARD HOST (chraac@192.168.1.115) from /tmp/h264probe.  No repo
# build tree, no container: host gcc against /usr/include/habanalabs and
# /usr/lib/habanalabs (Synapse + scal + hl-thunk installed there, same layout
# §11.42/§11.45 used).
#
#   ./h264_replay.sh capture            capture the recipe (one device run)
#   ./h264_replay.sh assemble           build ext_region.bin from the manifest
#   ./h264_replay.sh replay             publish + replay it (Item 2, card grant)
#   ./h264_replay.sh build              compile only (no device access)
#
# The second argument, when given, is the expected md5 of THIS file (the
# caller computes it from the tracked builder copy and byte-compares the host
# copy with cmp before the run; the in-band md5 refuses a stale host copy).
#
# Inputs that must sit beside this script (the caller scp's them; the gate
# below pins their bytes):
#   h264_capture.c                 <builder>/docker-gaudi/h264_capture.c
#   scal.h                         Intel_Gaudi3_Software/scal/include/scal.h
#   gaudi2_arc_sched_packets.h     qman_fw/engines-arc/include/
#   gaudi2_arc_eng_packets.h       qman_fw/engines-arc/include/
#   gaudi2_arc_common_packets.h    qman_fw/engines-arc/include/
#   m6_ecb_replay.c                <builder>/docker-gaudi/m6_ecb_replay.c
#                                  (Item 2 extends it; the replay arm refuses
#                                  a source without the H264_EXT marker)
#
# The workload (the gone wr_run2 replacement) and the image assembler are
# generated here from the heredocs below, so the whole toolchain is two
# tracked files.  The workload is §11.42's proven recipe: a 256x256 f32 gemm
# node, every tensor in a persistent section, GC_KERNEL_PATH set, host
# buffers from synHostMalloc, launch bound by tensor name.
set -u

DIR=${H264_DIR:-/tmp/h264probe}
MODE=${1:-capture}
EXPECT_SELF=${2:-}

# ---- source-identity gate (pinned byte identities) -------------------------
CAP_C_MD5=a9c09ef7b1ef8eebecc6164e9cc790ea
SCAL_H_MD5=2e7394dd6b37e1007b26692adaf3e5cf
SCHED_H_MD5=06d6a4a4658501ead6a6f5211c53565b
ENG_H_MD5=b5a71c04ace04f69c3175b7ce118dfba
COMMON_H_MD5=93291d9d54794e5fea27e56bbfffe829
WORK_C_MD5=dca23992a7458f4e0b7f540312c2ccce
ASM_C_MD5=d50ad7e2b692757808d5d9aeef884bda
PINNED_PROG_MD5=366cbe3527cc9cac4eac36e4133723cf   # first 256 B of tmp_h220/prod_region.bin
CAPDIR=$DIR/cap
BUSDIR=$DIR
BUSID=${H264_BUSID:-0000:01:00.0}

mkdir -p "$DIR" || exit 9
cd "$DIR" || exit 9

fail() { echo "STOP: $*"; echo "RESULT=$1"; exit 2; }

md5of() { md5sum "$1" 2>/dev/null | cut -d' ' -f1; }

# The node is /dev/accel0 on the old uAPI and /dev/accel/accel0 on the
# 1.24.1 driver this host runs; accept either (do not open it here).
accel_node()
{
    local d
    for d in /dev/accel0 /dev/accel/accel0; do
        [ -e "$d" ] && { echo "$d"; return 0; }
    done
    return 1
}

identity_gate()
{
    local bad=0
    echo "--- source-identity gate ---"
    if [ -n "$EXPECT_SELF" ]; then
        local self
        self=$(md5of "$0")
        echo "driver md5=$self expect=$EXPECT_SELF"
        [ "$self" = "$EXPECT_SELF" ] || { echo "driver md5 MISMATCH"; bad=1; }
    else
        echo "driver md5=$(md5of "$0") (no expected value supplied)"
    fi
    local pair
    for pair in "h264_capture.c:$CAP_C_MD5" "scal.h:$SCAL_H_MD5" \
                "gaudi2_arc_sched_packets.h:$SCHED_H_MD5" \
                "gaudi2_arc_eng_packets.h:$ENG_H_MD5" \
                "gaudi2_arc_common_packets.h:$COMMON_H_MD5"; do
        local f=${pair%%:*} want=${pair#*:} got
        if [ ! -f "$f" ]; then echo "MISSING $f"; bad=1; continue; fi
        got=$(md5of "$f")
        echo "$f md5=$got expect=$want"
        [ "$got" = "$want" ] || { echo "$f md5 MISMATCH"; bad=1; }
    done
    [ "$bad" -eq 0 ] || { echo "RESULT=IDENTITY_MISMATCH"; exit 12; }
    echo "identity gate PASS"
}

# ---- the workload (wr_run2 replacement) -----------------------------------
write_workload()
{
    cat > "$DIR/h264_workload.c" <<'WORK'
/* h264 -- minimal production Synapse workload that dispatches an MME job.
 *
 * Rebuilt from mme-code-research §11.42(e): a 256x256 f32 gemm node with
 * transpose_b, every tensor in a persistent section (the checkInputPersistence
 * wall), GC_KERNEL_PATH set by the driver, host buffers from synHostMalloc
 * (a plain malloc buffer makes synMemCopyAsync return synMappingNotFound),
 * launch bound by tensor name.  Expected result: y = 256.0 everywhere.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "synapse_api.h"

#define DIM   256u
#define TENSZ ((uint64_t)DIM * DIM * sizeof(float))

#define CK(x) do { synStatus _s = (x); if (_s != synSuccess) { \
    fprintf(stderr, "[wrk] FAIL %s -> %d\n", #x, (int)_s); exit(2); } } while (0)

static synTensor mk_tensor(synGraphHandle g, const char *name, unsigned d0, unsigned d1)
{
    synTensor t;
    synTensorGeometry geom;
    synSectionHandle sec;
    uint64_t sd = 0;

    memset(&geom, 0, sizeof(geom));
    geom.dims     = 2;
    geom.sizes[0] = d0;
    geom.sizes[1] = d1;

    CK(synTensorHandleCreate(&t, g, DATA_TENSOR, name));
    CK(synTensorSetGeometry(t, &geom, synGeometryMaxSizes));
    CK(synTensorSetDeviceDataType(t, syn_type_float));
    CK(synSectionCreate(&sec, sd, g));
    CK(synSectionSetPersistent(sec, true));
    CK(synTensorAssignToSection(t, sec, 0));
    CK(synSectionDestroy(sec));
    return t;
}

int main(void)
{
    synDeviceId dev = 0;
    synStreamHandle stream = NULL;
    synGraphHandle graph = NULL;
    synRecipeHandle recipe = NULL;
    synTensor x, w, y;
    synTensor ins[2], outs[1];
    unsigned char gemm_params[2] = {0, 1};   /* transpose_a=0, transpose_b=1 */
    uint64_t ws_size = 0, ws = 0, dx = 0, dw = 0, dy = 0;
    void *hx = NULL, *hw = NULL, *hy = NULL;
    synLaunchTensorInfo li[3];
    char name[256];
    float *fx, *fw, *fy;
    uint64_t i, bad = 0;

    CK(synInitialize());
    CK(synDeviceAcquireByDeviceType(&dev, synDeviceGaudi2));
    memset(name, 0, sizeof(name));
    CK(synDeviceGetName(name, sizeof(name), dev));
    printf("[wrk] device=%s id=%u\n", name, dev);

    CK(synStreamCreateGeneric(&stream, dev, 0));
    CK(synGraphCreate(&graph, synDeviceGaudi2));

    /* x = A[K][M], w = B[K][N] (transpose_b=1), y = C[N][M] */
    x = mk_tensor(graph, "x", DIM, DIM);
    w = mk_tensor(graph, "w", DIM, DIM);
    y = mk_tensor(graph, "y", DIM, DIM);
    ins[0] = x; ins[1] = w; outs[0] = y;
    CK(synNodeCreate(graph, ins, outs, 2, 1, gemm_params,
                     sizeof(gemm_params), "gemm", "gemm0", NULL, NULL));

    CK(synGraphCompile(&recipe, graph, "h264gemm", NULL));
    CK(synWorkspaceGetSize(&ws_size, recipe));
    printf("[wrk] workspace %llu bytes\n", (unsigned long long)ws_size);
    if (ws_size) CK(synDeviceMalloc(dev, ws_size, 0, 0, &ws));

    CK(synDeviceMalloc(dev, TENSZ, 0, 0, &dx));
    CK(synDeviceMalloc(dev, TENSZ, 0, 0, &dw));
    CK(synDeviceMalloc(dev, TENSZ, 0, 0, &dy));
    printf("[wrk] malloc x=0x%llx w=0x%llx y=0x%llx ws=0x%llx\n",
           (unsigned long long)dx, (unsigned long long)dw,
           (unsigned long long)dy, (unsigned long long)ws);

    CK(synHostMalloc(dev, TENSZ, 0, &hx));
    CK(synHostMalloc(dev, TENSZ, 0, &hw));
    CK(synHostMalloc(dev, TENSZ, 0, &hy));
    fx = (float *)hx; fw = (float *)hw;
    for (i = 0; i < (uint64_t)DIM * DIM; i++) { fx[i] = 1.0f; fw[i] = 1.0f; }
    memset(hy, 0, TENSZ);

    CK(synMemCopyAsync(stream, (uint64_t)(uintptr_t)hx, TENSZ, dx, HOST_TO_DRAM));
    CK(synMemCopyAsync(stream, (uint64_t)(uintptr_t)hw, TENSZ, dw, HOST_TO_DRAM));
    CK(synStreamSynchronize(stream));

    memset(li, 0, sizeof(li));
    li[0].tensorName = "x"; li[0].pTensorAddress = dx; li[0].tensorType = DATA_TENSOR;
    li[1].tensorName = "w"; li[1].pTensorAddress = dw; li[1].tensorType = DATA_TENSOR;
    li[2].tensorName = "y"; li[2].pTensorAddress = dy; li[2].tensorType = DATA_TENSOR;
    li[0].tensorSize[0] = li[0].tensorSize[1] = DIM;
    li[1].tensorSize[0] = li[1].tensorSize[1] = DIM;
    li[2].tensorSize[0] = li[2].tensorSize[1] = DIM;

    printf("[wrk] launch\n"); fflush(stdout);
    CK(synLaunch(stream, li, 3, ws, recipe, SYN_FLAGS_TENSOR_NAME));
    CK(synStreamSynchronize(stream));
    printf("[wrk] launch completed\n");

    CK(synMemCopyAsync(stream, dy, TENSZ, (uint64_t)(uintptr_t)hy, DRAM_TO_HOST));
    CK(synStreamSynchronize(stream));

    fy = (float *)hy;
    for (i = 0; i < (uint64_t)DIM * DIM; i++) if (fy[i] != (float)DIM) bad++;
    printf("[wrk] y[0]=%f y[last]=%f expect=%f mismatches=%llu of %u\n",
           fy[0], fy[(uint64_t)DIM * DIM - 1], (float)DIM,
           (unsigned long long)bad, DIM * DIM);

    synStreamDestroy(stream);
    synGraphDestroy(graph);
    synRecipeDestroy(recipe);
    synDeviceFree(dev, dx, 0);
    synDeviceFree(dev, dw, 0);
    synDeviceFree(dev, dy, 0);
    if (ws) synDeviceFree(dev, ws, 0);
    synHostFree(dev, hx, 0);
    synHostFree(dev, hw, 0);
    synHostFree(dev, hy, 0);
    synDestroy();
    if (bad) { printf("[wrk] RESULT=WRONG_OUTPUT\n"); return 3; }
    printf("[wrk] RESULT=WORKLOAD_OK\n");
    return 0;
}
WORK
    echo "workload source md5=$(md5of "$DIR/h264_workload.c") expect=$WORK_C_MD5"
}

# ---- the replay-image assembler -------------------------------------------
write_assembler()
{
    cat > "$DIR/h264_assemble.c" <<'ASM'
/* h264 -- assemble the replay image from a capture manifest.
 *
 * Placement (the relocation Item 2's base table uses):
 *   [0x0000, DYNAMIC end)   DYNAMIC section bytes       base index 2
 *   [0x8000, +n)            NOP kernel (program data)   base index 7
 *   [rel, +256)             dynamic/static/engine ECB lists (production rel)
 *   [0x4000 + off)          EXECUTE targets (index 1)   base 1 = img+0x4000
 *   [0x4600 + off)          PATCHING targets (index 0)  base 0 = img+0x4600
 * bases to register: {0: dev+0x4600, 1: dev+0x4000, 2: dev+0x0000, 7: dev+0x8000}
 * indices {0,1,2,7}.  The ECB lists keep production's arc-pool offsets so the
 * dispatch packets (0x8100 / 0x8400) are unchanged.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define IMGSZ (64u * 1024u)
#define EXE_BASE 0x4000u
#define PAT_BASE 0x4600u
#define PRG_BASE 0x8000u

static unsigned char img[IMGSZ];

static void place(const char *file, unsigned off, unsigned size)
{
    if ((uint64_t)off + size > IMGSZ) {
        fprintf(stderr, "[asm] %s at 0x%x size %u out of image\n", file, off, size);
        exit(2);
    }
    FILE *f = fopen(file, "rb");
    if (!f) { perror(file); exit(2); }
    if (fread(img + off, 1, size, f) != size) {
        fprintf(stderr, "[asm] short read %s\n", file);
        exit(2);
    }
    fclose(f);
    printf("[asm] %-40s -> 0x%05x (%u B)\n", file, off, size);
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s manifest out.bin\n", argv[0]); return 2; }
    FILE *m = fopen(argv[1], "r");
    if (!m) { perror(argv[1]); return 2; }
    char line[1024];
    unsigned n = 0;
    while (fgets(line, sizeof(line), m)) {
        char kind[64], file[512];
        unsigned long long dev;
        unsigned size;
        int idx, grp;
        unsigned off;
        if (line[0] == '#') continue;
        if (sscanf(line, "REGION\t%63s\t%511s\t%llx\t%u\t%d\t%x\t%d",
                   kind, file, &dev, &size, &idx, &off, &grp) != 7) continue;
        if (!strcmp(kind, "dynamic-section"))         place(file, 0x0000, size);
        else if (!strcmp(kind, "program-data"))       place(file, PRG_BASE, size);
        else if (!strncmp(kind, "list-", 5))          place(file, off, size);
        else if (!strcmp(kind, "static-desc") || !strcmp(kind, "sched-dma")) {
            unsigned base = (idx == 0) ? PAT_BASE :
                            (idx == 1) ? EXE_BASE :
                            (idx == 2) ? 0x0000u :
                            (idx == 7) ? PRG_BASE : IMGSZ;
            place(file, base + off, size);
        }
        n++;
    }
    fclose(m);
    FILE *o = fopen(argv[2], "wb");
    if (!o) { perror(argv[2]); return 2; }
    if (fwrite(img, 1, IMGSZ, o) != IMGSZ) { perror("write"); return 2; }
    fclose(o);
    printf("[asm] %u regions -> %s (%u B)\n", n, argv[2], IMGSZ);
    printf("[asm] bases: 0=dev+0x%x 1=dev+0x%x 2=dev+0x0 7=dev+0x%x\n",
           PAT_BASE, EXE_BASE, PRG_BASE);
    return 0;
}
ASM
    echo "assembler source md5=$(md5of "$DIR/h264_assemble.c") expect=$ASM_C_MD5"
}

# ---- build ----------------------------------------------------------------
build_all()
{
    local rc
    echo "--- build shim ---"
    gcc -shared -fPIC -O2 -Wall -Wextra -o "$DIR/h264_capture.so" "$DIR/h264_capture.c" \
        -I"$DIR" -I/usr/include -I/usr/include/drm \
        -L/usr/lib/habanalabs -lscal -lhl-thunk -ldl \
        -Wl,-rpath,/usr/lib/habanalabs
    rc=$?; echo "shim_compile_exit=$rc"; [ "$rc" -eq 0 ] || { echo "RESULT=SHIM_COMPILE_FAIL"; exit 13; }

    echo "--- build workload ---"
    gcc -O2 -Wall -Wextra -o "$DIR/h264_workload" "$DIR/h264_workload.c" \
        -I/usr/include/habanalabs -I/usr/include/drm \
        -L/usr/lib/habanalabs -lSynapse -lhl-thunk -lhl_logger -lm \
        -Wl,-rpath,/usr/lib/habanalabs
    rc=$?; echo "workload_compile_exit=$rc"; [ "$rc" -eq 0 ] || { echo "RESULT=WORKLOAD_COMPILE_FAIL"; exit 14; }

    echo "--- build assembler ---"
    gcc -O2 -Wall -Wextra -o "$DIR/h264_assemble" "$DIR/h264_assemble.c"
    rc=$?; echo "assembler_compile_exit=$rc"; [ "$rc" -eq 0 ] || { echo "RESULT=ASSEMBLE_COMPILE_FAIL"; exit 15; }
    echo "RESULT=BUILD_OK"
}

# ---- capture (one device run) --------------------------------------------
do_capture()
{
    local log=$DIR/h264_capture.log
    rm -rf "$CAPDIR"
    mkdir -p "$CAPDIR" "$DIR/logs"
    {
        echo "=== H264 CAPTURE @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
        echo "host=$(hostname) driver=$(cat /sys/module/habanalabs/version 2>/dev/null || echo unknown)"
        local adev
        adev=$(accel_node) || { echo "RESULT=NO_DEVICE"; exit 20; }
        echo "device=$adev"
        echo "--- run workload under the shim (one invocation) ---"
        GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so \
        HABANA_LOGS="$DIR/logs" LOG_LEVEL_ALL=1 \
        H264_CAPDIR="$CAPDIR" \
        LD_PRELOAD="$DIR/h264_capture.so" \
        timeout 180 "$DIR/h264_workload"
        echo "workload_exit=$?"
        echo "--- manifest ---"
        if [ -f "$CAPDIR/manifest.txt" ]; then
            cat "$CAPDIR/manifest.txt"
        else
            echo "NO MANIFEST"
        fi
        echo "--- captured files ---"
        ( cd "$CAPDIR" && md5sum * 2>/dev/null )
        if [ -f "$CAPDIR/program_data.bin" ]; then
            local pg
            pg=$(md5of "$CAPDIR/program_data.bin")
            echo "program_data md5=$pg pinned=$PINNED_PROG_MD5"
        fi
        echo "RESULT=CAPTURE_DONE"
    } > "$log" 2>&1
    cat "$log"
}

# ---- assemble -------------------------------------------------------------
do_assemble()
{
    [ -f "$CAPDIR/manifest.txt" ] || { echo "STOP: no manifest (run capture first)"; echo "RESULT=NO_MANIFEST"; exit 21; }
    [ -x "$DIR/h264_assemble" ] || { echo "STOP: assembler not built"; echo "RESULT=NO_ASSEMBLER"; exit 22; }
    local rc sz
    ( cd "$CAPDIR" && "$DIR/h264_assemble" manifest.txt "$DIR/ext_region.bin" )
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "assembler_exit=$rc"
        echo "RESULT=ASSEMBLE_FAIL"
        exit 23
    fi
    sz=$(stat -c%s "$DIR/ext_region.bin" 2>/dev/null || echo 0)
    if [ "$sz" -ne 65536 ]; then
        echo "image_size=$sz (expected 65536)"
        echo "RESULT=ASSEMBLE_BAD_SIZE"
        exit 23
    fi
    if cmp -s "$DIR/ext_region.bin" <(head -c 65536 /dev/zero); then
        echo "image is all zero"
        echo "RESULT=ASSEMBLE_ALL_ZERO"
        exit 23
    fi
    md5sum "$DIR/ext_region.bin"
    echo "RESULT=ASSEMBLE_OK"
}

# ---- replay (Item 2; refuses a replay source without the extension) ------
do_replay()
{
    local src=$DIR/m6_ecb_replay.c
    [ -f "$src" ] || { echo "STOP: missing $src"; echo "RESULT=NO_REPLAY_SOURCE"; exit 30; }
    grep -q "H264_EXT" "$src" || {
        echo "STOP: m6_ecb_replay.c has no H264_EXT marker -- Item 2 has not extended it yet"
        echo "RESULT=REPLAY_NOT_EXTENDED"; exit 31; }
    [ -f "$DIR/ext_region.bin" ] || { echo "STOP: run assemble first"; echo "RESULT=NO_EXT_IMAGE"; exit 32; }
    gcc -O2 -Wall -Wextra -o "$DIR/m6_ecb_replay" "$src" \
        -I"$DIR" -I/usr/include -I/usr/include/drm \
        -L/usr/lib/habanalabs -lscal -lhl-thunk -Wl,-rpath,/usr/lib/habanalabs || {
        echo "RESULT=REPLAY_COMPILE_FAIL"; exit 33; }
    {
        echo "=== H264 REPLAY @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
        echo "one reset is the budget; one invocation only"
        local adev
        adev=$(accel_node) || { echo "RESULT=NO_DEVICE"; exit 34; }
        echo "device=$adev"
        timeout 90 "$DIR/m6_ecb_replay" "$BUSID" "$DIR/ext_region.bin"
        echo "replay_exit=$?"
        echo "RESULT=REPLAY_RAN"
    } > "$DIR/h264_replay.log" 2>&1
    cat "$DIR/h264_replay.log"
}

# ---- main -----------------------------------------------------------------
{
    echo "=== H264 mode=$MODE dir=$DIR @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    echo "host=$(hostname) kernel=$(uname -r)"
}
identity_gate
case "$MODE" in
    build)
        write_workload; write_assembler; build_all ;;
    capture)
        write_workload; write_assembler; build_all; do_capture ;;
    assemble)
        write_assembler; do_assemble ;;
    replay)
        do_replay ;;
    *)
        echo "usage: $0 build|capture|assemble|replay [expected-self-md5]"
        echo "RESULT=BAD_MODE"; exit 2 ;;
esac
