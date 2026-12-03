# docker-gaudi — Intel Gaudi build & test environment

Docker compose environment for the **ggml-gaudi** backend effort (HLTHUNK route).
Implements the container strategy of the design notes (§9): *the container is the
canonical build environment* — the dev host is Windows; Synapse/TPC tooling is
Linux-only. Backend development happens in the separate llama.cpp checkout
(`h:/code/cpp/ml/llama.cpp`), which gets mounted into the containers; this wrapper
repo holds only the builder.

**No Gaudi hardware needed** for everything below: builds, TPC-kernel
cross-compilation, and (once kernels exist) the cycle-accurate TPC simulator all
run hardware-free in Docker Desktop / WSL2.

Design docs: `h:/code/cpp/ml/agent-plans/llama.cpp/gaudi/` —
[ggml-gaudi-design-notes.md](../../agent-plans) ·
[ggml-gaudi-plan-hlthunk.md](../../agent-plans) ·
[intel-gaudi-exploration.md](../../agent-plans)

## Layout

| File | Purpose |
|---|---|
| `Dockerfile.build` | base image (both routes): ubuntu 24.04 + build toolchain + Intel TPC tools .deb (tpc-clang, tpc-llvm-objdump, libtpcsim, test core, glue headers) |
| `Dockerfile.hlthunk` | route variant: + pinned [hl-thunk-open](https://github.com/HabanaAI/hl-thunk-open) build → `/usr/local/lib/libhlthunk.so` (`$HLTHUNK_ROOT=/opt/hl-thunk`) |
| `docker-compose-compile.yml` | `gaudi-build` service: cmake/ninja build of the mounted llama.cpp repo → `../build_gaudi` (ccache volume) |
| `docker-compose-run.yml` | `gaudi-run` service (test-backend-ops from `../build_gaudi`, logs → `../run_logs`) + `gaudi-device` stub behind the `device` profile |
| `docker_compose_compile.sh` | host wrapper — entry point for builds |
| `docker_compose_run_test.sh` | host wrapper — entry point for tests |
| `build_image.sh` | builds (and optionally `--push`es) the versioned builder images `chraac/llama-cpp-gaudi-builder:{base-<ver>, <ver>}` plus rolling `:base`/`:latest` aliases, without running the compile service |
| `build_in_container.sh` / `run_in_container.sh` | in-container drivers (mounted in) |

## Usage

```bash
# (re)build just the builder images — MANUAL step, run after editing the
# Dockerfiles or bumping the suite version; --push publishes all tags
bash docker-gaudi/build_image.sh
bash docker-gaudi/build_image.sh --no-cache --pull --push

# build (defaults: Release, GGML_GAUDI=on, GAUDI_KERNELS=on, ../../llama.cpp)
# — consumes the prebuilt image, never rebuilds it. With GAUDI_KERNELS=on the
# build also compiles the TPC kernels (tpc-clang), the sim-harness glue .so and
# every gaudi gtest, then RUNS the gtests in-container (test-gaudi-cb,
# test-tpc-elf-extract, sim-add_f32, sim-gemv_f32, sim-gemv_bf16); a failing
# gtest fails the build. Logs + kernel artifacts land in ../build_gaudi/logs
# and ../build_gaudi/kernels.
bash docker-gaudi/docker_compose_compile.sh

# clean rebuild, Debug
bash docker-gaudi/docker_compose_compile.sh --rebuild --debug

# gaudi off entirely (gating proof / CPU-only smoke)
bash docker-gaudi/docker_compose_compile.sh --no-gaudi

# kernels off (backend + stub only, no tpc-clang targets)
bash docker-gaudi/docker_compose_compile.sh --no-kernels

# regenerate the gaudi-cb golden vectors after an intentional emitter change:
# vectors land in build_gaudi/logs/cb_golden_regen/ — copy them over the dev
# repo's ggml/src/ggml-gaudi/tests/cb_golden/ and commit, naming the cause
GAUDI_CB_GOLDEN_REGEN=1 bash docker-gaudi/docker_compose_compile.sh

# run test-backend-ops (CPU, or -b GAUDI0 against the stub)
bash docker-gaudi/docker_compose_run_test.sh -b CPU
bash docker-gaudi/docker_compose_run_test.sh -b GAUDI0 -o ADD
# logs: run_logs/gaudi/test-backend-ops-gaudi-<BACKEND>.<commit>.log
# (commit = build_rev.txt written at build time; same convention as the
# Hexagon/Vulkan run_logs trees)
```

## Env knobs

| Knob | Default | Meaning |
|---|---|---|
| `GGML_GAUDI` | `1` | `1` → `-DGGML_GAUDI=on` (builds backend + stub) |
| `GAUDI_KERNELS` | `1` | `0` → skip the TPC kernels/sim/CB-gtest targets (backend + stub only); requires habanatools in the image |
| `GAUDI_CB_GOLDEN_REGEN` | `0` | `1` → `test-gaudi-cb` writes golden vectors to `build_gaudi/logs/cb_golden_regen/` instead of comparing |
| `BUILD_TYPE` | `Release` | cmake build type |
| `BUILD_TARGETS` | `test-backend-ops llama-cli` (+ `ggml-gaudi-stub` when gaudi on; + the 5 kernels/gtest targets when kernels on) | cmake --build targets |
| `CMAKE_EXTRA_BUILD_OPTIONS` | `-DLLAMA_CURL=off -DLLAMA_BUILD_WEBUI=off` | extra cmake defines |
| `SHOULD_REBUILD` | `0` | `1` → wipe build dir first |
| `TEST_BACKEND` / `TEST_OPS` | `CPU` / all | run-service filters; `GAUDI0` runs against the stub (env below set automatically) |
| `GGML_GAUDI_FAKE` | *(unset)* | path to a hlthunk-shaped `.so` — normally the CI stub `libggml-gaudi-stub.so`; the shim prefers it over the real `libhlthunk.so` |
| `GGML_GAUDI_STUB_COMPUTE` | *(unset)* | `1` → mock launcher CPU-computes claimed ops (ADD) over the stub pool |
| `GGML_GAUDI_LIBRARY` | *(unset)* | override path/name for the real hlthunk library |
| `GGML_GAUDI_LAUNCH` | *(unset)* | launcher selection (H1: `mock` only) |

### Runtime knob inventory (h702)

The table above is the **build/compile** surface. The **runtime** env knobs the
backend reads are classified mechanically by
`tools/knob_inventory.py`, which joins four sources: the dev `getenv`/`env_*`
read sites (excluding the vendored MME `vendor/` tree, whose knobs are not
ours), the builder drivers/tools, `docker-compose-run.yml` (both run services),
and the two allowlists (`tools/probe_registry_card_only.def` and the dev
`kernels/elf_manifest.cmake` `ENV_UNFORWARDED_OK`). Regenerate the summary with:

```bash
python -I docker-gaudi/tools/knob_inventory.py --dev ../llama.cpp --check
python -I docker-gaudi/tools/knob_inventory.py --dev ../llama.cpp --csv   # full table
```

Inventory at h723 (dev `920bb5c65`, builder `9f158b39`): **576 knobs**.

| Class | Count | Meaning |
|---|---|---|
| shipped | 4 | read by the runtime, forwarded by BOTH services, default ON |
| opt-in | 149 | read by the runtime, forwarded by BOTH services, default OFF (empty = source default) |
| probe-only | 423 | read only by the tests/probe or a builder driver, or set in-container (card-only); 20 are forwarded by both, 137 device-only legacy, 266 not forwarded |
| dead | 0 | forwarded by compose, read by nothing |
| missing | 0 | runtime read, forwarded by neither service, not card-only |

The four **shipped** knobs are `GGML_GAUDI_Q4_K`, `GGML_GAUDI_Q5_K`,
`GGML_GAUDI_Q6_K`, `GGML_GAUDI_IQ4_XS` (all default ON, A/B'd by the literal
`0`). `--check` enforces three drift directions and exits 1 on any: a runtime
read forwarded by neither service (MISSING), a compose row with no reader
(DEAD), and a runtime read forwarded by only one of the two services (ONESVC —
`--env` silently drops it on the other). `--selftest` plants one defect of each
kind and proves each exits 1.

Recently resolved: `GGML_GAUDI_SCAL_OPERANDS` (h700's operand shim) is now
forwarded by both services as opt-in; `GGML_GAUDI_BATCH_WAIT` /
`GGML_GAUDI_BATCH_WAIT_TRACE` are card-only (the launcher reads them, the
bringup test `setenv`s them for the h667 arms); `GAUDI_DEBUG_SKIP_LINEAR_RANGES`
is a vendored-MME knob and is out of scope (not forwarded).

## Version pins

| Component | Pin | Notes |
|---|---|---|
| Ubuntu | 24.04 (noble) | base image |
| habanalabs-tools | `1.24.2-481` | [vault .deb](https://vault.habana.ai/artifactory/debian/noble/pool/main/h/habanalabs-tools/habanalabs-tools_1.24.2-481_amd64.deb) — Intel Gaudi Software Suite train 1.24.2 (2026-10-08); ships `tpc-clang`, `tpc-llvm-objdump`, `/usr/lib/habanatools/{libtpcsim_shared.so, libtpc_tests_core_ext.so, include/}` |
| habanalabs-dkms | `1.24.2-481` (noble, `_all.deb`) | source of the **vendor KMD UAPI** (`habanalabs_accel.h`) that hl-thunk compiles against — NOT in mainline kernels (NIC UAPI is out-of-tree), not in the lagging public KMD mirror (1.19-era), not in ubuntu 24.04's linux-libc-dev; installed to `/usr/local/include/{drm,linux}/` to shadow the stale system copy |
| hl-thunk-open | `2a06732` (master @ 2026-10-19) | MIT; builds hardware-free; product is `libhl-thunk.so` (dash!), installed to `/usr/local/lib/` with a `libhlthunk.so` alias; needs `-Wno-error` (gcc-13 hits `-Werror=return-type` in `libhlthunk_nic.c` — workaround baked into the Dockerfile) |
| llama.cpp dev repo | whatever `../../llama.cpp` HEAD is | mounted read-only |

Version rule for any future suite components (device stage): **driver ≥ image ≥ tools**,
SPI FW window 1.20.1–1.24.0; G2 kernel driver is mainline since 6.0, G3 is DKMS-only.

**Versioning:** `GAUDI_SUITE_VERSION` (default `1.24.2-481`) is the single knob for the
whole stack — it drives both deb URLs, the versioned image tags
(`base-1.24.2-481`, `1.24.2-481`), and the `FROM` in `Dockerfile.hlthunk`. It lives in
`build_image.sh` (`_suite_version`, overridable via `--version`); the ARG defaults in
the Dockerfiles are fallbacks for building outside the script. Bump the script var (and
the two ARG defaults + compose `args:` defaults for consistency) when moving to a new
suite train.

## Device stage (future — no card yet)

The `gaudi-device` service in `docker-compose-run.yml` is a ready-made stub behind
the `device` profile: vault suite image, `habana` runtime, `/dev/accel/accel0` +
`/dev/accel/accelControlDcp0`, `sys_nice`, host net/ipc. To activate on a real Linux
Gaudi host:

1. Install the driver (`habanalabs-installer.sh install --type base`; kernel ≥ 6.8
   needs `iommu=pt intel_iommu=on` on the kernel cmdline — 1.24.x host-resident PMMU
   page tables kernel-panic without it).
2. Register `habana-container-runtime` in `/etc/docker/daemon.json` (snippet in the
   compose file).
3. `docker compose -f docker-compose-run.yml --profile device run gaudi-device`

Until then the profile is inert. The device host needs no repo/toolchain — only the
built `.so` set + binaries from `../build_gaudi` (design-notes §9.3).

### Running against the card host

`run_device.sh` syncs `../build_gaudi` + the compose/script files, runs the
device service, and fetches commit-attributed logs. SSH keys are the default;
for password hosts two forms exist:

```bash
# typed once per invocation
./run_device.sh --host user@card --pass '<password>' --ops MUL_MAT

# or exported once per shell (keeps it out of argv/shell history)
export GAUDI_DEVICE_PASS='<password>'
./run_device.sh --host user@card --ops MUL_MAT
```

`--pass` needs `sshpass` and feeds it through `SSHPASS` (`sshpass -e`), so the
secret stays out of the process list; rsync authenticates through the same
wrapper. Perf mode is the `TEST_MODE` knob:

```bash
./run_device.sh --host user@card --ops MUL_MAT --env TEST_MODE=perf
```

## The four pre-build gates

Run **all four** before a card slot. h1019/h1029: a build was blocked because a
round ran three of the four and forwarded a knob that `probe_registry_card_only.def`
lists card-only — that is a *fourth* gate's rule.

| gate | command (from the builder root) | pass text | what it does NOT cover |
|---|---|---|---|
| `knob_inventory.py --check` | `python -I docker-gaudi/tools/knob_inventory.py --dev <llama.cpp> --builder . --check` | `OK: every runtime read is forwarded by both services or card-only; no dead row` | a knob read **only by a test/probe** is classified `probe-only` and may be forwarded by one service; a typo'd `setenv` is not a read |
| `elf_manifest_check.py` | `python -I <llama.cpp>/ggml/src/ggml-gaudi/kernels/elf_manifest_check.py --kernels <llama.cpp>/ggml/src/ggml-gaudi/kernels --backend <llama.cpp>/ggml/src/ggml-gaudi --builder .` | `OK: the manifest and every available place agree` | place 9 rejects a knob both classified and forwarded; it does not compile the body |
| `check_gates.sh` | `bash docker-gaudi/check_gates.sh` | `check_gates: all gate(s) passed` | it is the **composite** gate (probe registry, determinism recipe, regime preflight, known-failures pin, the two anchors); it owns the forwarded-but-card-only rule |
| the spill gate | part of the build (`spill_budgets.cmake` + `check_spill_counts.cmake`), and a named `spill_gate` ctest in the same block (h1243) | the build's `h90: gating ...` step passes; `ctest -R spill_gate` passes | it runs only on a build (the ctest reads whatever reports are staged and cannot tell a fresh report from a stale one); a kernel not in `BUILD_TARGETS` is never checked |

Each gate has a **plant** that proves it can fail: `knob_inventory.py --selftest`
plants one dead row, one missing row and one one-service row;
`probe_registry_check.py --selftest`, `p1_race.sh --selftest` and
`check_recipe.sh --selftest` are run by `check_gates.sh`; the manifest check is
made to fail by dropping a name from a CMake list; the spill gate by raising one
`SPILL_BUDGETS` row by one. A gate you have not made fail in the right dimension
is not verified.

## Troubleshooting

- **vault.habana.ai slow/timeout during image build** — retry; the .deb is ~100 MB.
  The pinned URL is versioned, so a re-pull is deterministic.
- **`tpc-clang` smoke line fails the image build** — TPC-C rejects the trivial kernel;
  check the [TPC-C Language Spec](https://docs.habana.ai/en/latest/TPC/TPC_C_Language_Spec/index.html)
  for syntax drift in the tools release, adjust the assertion in `Dockerfile.build`.
- **Windows path mounts** — run the wrappers from Git Bash; compose handles
  drive-letter paths the same way the existing `docker/` stack does.
- **ccache not effective** — first build populates `docker-gaudi_gaudi-ccache`; the
  second build should drop noticeably.
