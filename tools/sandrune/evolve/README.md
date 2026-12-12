# Sandrune-Evolve: GF(2) Linear Memory Layout & Constrained MAP-Elites Auto-Kernel Engine

**Sandrune-Evolve** (`tools/sandrune/evolve/`) discovers, formally verifies, and benchmarks Vulkan compute shader memory layouts, tile geometries, and subgroup reduction configurations under strict hardware constraints (`0` register spills, `< 150 MiB` RTX 2060 Max-Q VRAM ceiling, zero edits to shared backend files during search, and per-architecture / per-quant isolation on patch export).

---

## Architecture

| Module | Role |
| :--- | :--- |
| [`gf2_layout.py`](gf2_layout.py) | `GF(2)` linear bit-matrix engine: `CuTeSwizzle`, `GeneralShearGF2`, `WarpLanePermGF2`, `TileFragSwizzleGF2`, shared-memory bank-conflict simulator, coalesced `uvec4` analyzer, and Z3 SMT theorem generator |
| [`device_profiles.py`](device_profiles.py) | Hardware constraints & warp/occupancy/cliff models across 7 profiles (`nvidia_turing`, `amd_rdna2`, `amd_rdna3`, `intel_uhd_gen9`, `intel_xe1`, `apple_agx_m1`, `cpu_avx2_neon`) |
| [`kernel_space.py`](kernel_space.py) | Discrete+GF(2) genome representation, `baseline_genome` (`Sandrune v0.6.0`), device-scoped falsification guards (`AGENTS.md` Section 5), and bounds-safe mutation/crossover |
| [`glsl_emitter.py`](glsl_emitter.py) | ASCII-clean GLSL emitter wrapping Sandrune `mul_mm.comp` and `mul_mat_vecq.comp` with `glslc` + `spirv-val` compilation inside temporary directories |
| [`static_prefilter.py`](static_prefilter.py) | 4-stage static prefilter: Stage 1 alignment/frag-contiguity/tile bounds, Stage 2 exact TG-SRAM (`COOPMAT_STAGE_ALIAS_BUF_A`), Stage 3 bank conflicts & `uvec4` coalescing, Stage 4 register/spill & `spirv-val` gate |
| [`vk_runner.cpp`](vk_runner.cpp) | Standalone C++17 Vulkan evaluator supporting single `eval` and paired `abba` modes with `--b-type <f16\|f32\|q8_1_x4>`, quiet-`NaN` (`0x7fc00000`) buffer poisoning, host-bounded reference parity, `VK_KHR_pipeline_executable_properties` (incl. Mesa ANV register, scratch, spill/fill, and SIMD dispatch width telemetry), and strict `< 150 MiB` allocator enforcement |
| [`hardware_eval.py`](hardware_eval.py) | Guarded SSH runner (`SANDRUNE_EVOLVE_HOST`), loader-isolated ICD selection, bootstrap 95% CI ABBA oracle, and remote Z3 4-theorem verifier |
| [`map_elites.py`](map_elites.py) | Constrained 3D MAP-Elites (`(occ_bin, shmem_bin, layout_class)`) with campaign-local archives (zero historical leakage), `sg_slm_ai` scalar seed prioritization, and equal-budget Random Search control |
| [`export_patch.py`](export_patch.py) | Per-device localized C++/GLSL patch exporter for `--device nvidia_turing` and `--device intel_uhd_gen9` (incl. `!device->integer_dot_product` DP4A guard, `ROLL_SCALAR_K` `constant_id=14`, and `BK=64 -> 32` LUT clamp), `exported_production_genome` projection, and `e2e_kill_gate` filtering |
| [`verify_kill_gate.py`](verify_kill_gate.py) | Ephemeral Docker LunarG `shaderc` builder (`_build_provenance_sha256` source+patch stamp in `build_verified.sha256`), 50ms `nvidia-smi` fail-closed peak VRAM / Intel RAM monitor, multi-architecture `test-backend-ops` correctness & ABBA Kill Gate (`nvidia_turing` + `intel_uhd_gen9`), sibling generalization suites, and head-to-head `vk_runner` control revalidation |
| [`cli.py`](cli.py) | CLI entrypoints (`self-test`, `prefilter-sweep`, `verify-z3`, `evolve`, `archive-report`, `export-patch`, `verify-kill-gate`) |
| [`test_evolve.py`](test_evolve.py) | 20 unit & regression tests covering GF(2) bijections, exact shmem, Intel `sg_slm_ai`, spill/crossover guards, fail-closed VRAM & provenance stamps, ANV prof parsing, and multi-arch patch export |

---

## Target Host & GPU Safety Invariants

1. **Isolated worktree scope:** All engine code, unit tests, archives, patches, and verification receipts live under `tools/sandrune/evolve/` (zero modifications to `ggml/`, `src/`, or `tests/`).
2. **Host boundaries:** `assert_safe_target()` blocks disallowed hosts configured via `SANDRUNE_EVOLVE_FORBIDDEN_HOSTS` (`localhost`, `127.0.0.1`, `blocked-host` by default) and restricts SSH dispatch strictly to `SANDRUNE_EVOLVE_HOST`.
3. **RTX 2060 Max-Q `< 150 MiB` VRAM cap (`Vulkan1`):** When sharing a GPU with an active inference server (`5,427 / 6,144 MiB` used, `~312 MiB` free), every `vk_runner` launch checks pre-flight safety (`check_remote_safety`), `_inline_safety_prefix`, and internal allocation bounds (`< 150 MiB`), while `verify_kill_gate.py` polls `nvidia-smi` at `50 ms` (`_suite_vram_ok` requires live `vram_samples > 0` and `0 <= vram_peak_delta_mib < 150`) and yields cleanly if another GPU benchmark is active on `Vulkan1`.
4. **Intel UHD Gen9 (`Vulkan0`) RAM & conflict guard:** Every `intel_uhd_gen9` evaluation checks `free -m >= 2,000 MiB` available system RAM and symmetric active GPU process conflict checks before launching; isolated builds run in `/tmp/sandrune-evolve-verify-intel/` and stamp `build_verified.sha256` with `_build_provenance_sha256` (covering both the patch SHA-256 and `ggml/src/ggml-vulkan/` + `tests/test-backend-ops.cpp`).
5. **System `/usr` invariance:** Builds execute inside an ephemeral `--cpus=4` `ubuntu:24.04` container against LunarG `shaderc` (`2025.2`) in `/tmp/sandrune-evolve-verify/` (Phase 1) or `/tmp/sandrune-evolve-verify-intel/` (Phase 2).

---

## CLI Usage

```bash
# Run unit & property test suite (20 tests)
python3 -m unittest discover -s tools/sandrune/evolve -p "test_*.py" -v

# Run local self-test (GF(2) bank conflicts, AGX guard, fleet/VRAM guard, SPIR-V smoke across 7 profiles)
python3 -m tools.sandrune.evolve self-test

# Populate multi-vendor static archive + run remote Z3 4-theorem GF(2) proofs
python3 -u -m tools.sandrune.evolve prefilter-sweep --fresh --z3-remote

# Regenerate remote Z3 4-theorem proofs across all archive + Random Search control layouts
python3 -u -m tools.sandrune.evolve verify-z3

# Run equal-budget Constrained MAP-Elites vs Random Search campaigns
python3 -u -m tools.sandrune.evolve evolve --device nvidia_turing --op mul_mm_cm1 --quant q4_K --m 4096 --n 32 --k 14336 --budget 16 --gpu-index 1
python3 -u -m tools.sandrune.evolve evolve --device intel_uhd_gen9 --op mul_mm_scalar --quant q4_K --m 4096 --n 64 --k 4096 --budget 16 --gpu-index 0

# Summarize populated archive and ABBA campaigns
python3 -m tools.sandrune.evolve archive-report

# Export per-device localized C++/GLSL patches from Kill-Gate-eligible winners
python3 -m tools.sandrune.evolve export-patch --device nvidia_turing
python3 -m tools.sandrune.evolve export-patch --device intel_uhd_gen9

# Execute full sandboxed Kill Gate verification
python3 -u -m tools.sandrune.evolve verify-kill-gate --device nvidia_turing
python3 -u -m tools.sandrune.evolve verify-kill-gate --device intel_uhd_gen9
```

---

## Observed Hardware, Search, & Formal Verification Receipts

### 1. Promoted Winner & End-to-End Kill Gate (`nvidia_turing`, RTX 2060 Max-Q)

Source: [`receipts/kill_gate_receipt.json`](receipts/kill_gate_receipt.json), patch: [`patches/rtx2060_evolved_winners.patch`](patches/rtx2060_evolved_winners.patch) (SHA256 `60931ac9d85560b7f087192125292fc0fa2407028a03dd672fcf0ca05026dd3e`).

- **Archive winner genome:** `67cc2224d9b56614` (`128x32x64, wm=16, wn=16, bs=512, PAD=8, k_loop_unroll=0`, `61 regs`, `26,624 B` shmem, `stack=0`)
- **Exported production genome:** `876062c2f8f6e689` (`128x32x64, wm=16, wn=16, bs=512, PAD=4, k_loop_unroll=1`, **`59 regs`, `23,552 B` shmem, `stack=0`**; strictly gated to `NVIDIA_TURING`, `GGML_TYPE_Q4_K`, `bn == 32u`)
- **`SANDRUNE_PROF=1` parity with `vk_runner`:** `exported_prof_matches_runner: true` (`matmul_quant_f16_f16acc_aligned_4`, `59 regs`, `23,552 B` shmem, `stack_bytes=0`)

| Comparison (`q4_K 4096x32x14336`) | Baseline / Control | Evolved `876062c2f8f6e689` | Measured Gain / CI95 | Max Diff / Spills |
| :--- | :--- | :--- | :--- | :--- |
| Real `test-backend-ops` E2E (`KHR_coopmat`, `GGML_VK_DISABLE_COOPMAT2=1`) | `1131.51 us` (`3,321.3 GFLOPS`, `43 regs`) | **`775.87 us` (`4,843.8 GFLOPS`, `59 regs`)** | **`+45.84%`** | `0` spills |
| Informational `NV_coopmat2` reference (`matmul_q4_k_f16_f16acc_stream_k_4`) | `911.77 us` (`4,121.8 GFLOPS`, `168 regs`) | `775.87 us` (`4,843.8 GFLOPS`, `59 regs`) | `+17.52%` faster `cm1` vs `cm2` ref | `0` spills |
| `vk_runner` ABBA vs stock `cm1` (`32x32x32`, `50 regs`) | `1138.85 us` (`3,299.90 GFLOPS`) | **`756.94 us` (`4,964.88 GFLOPS`)** | **`+50.46%`** `[44.13%, 61.80%]` | `max_ab_diff=0.0`, `64.38 MiB` |
| `vk_runner` ABBA vs Random Search raw (`9e2a366dfa51fafc`, `67 regs`) | `1013.98 us` (`3,706.27 GFLOPS`) | **`753.86 us` (`4,985.15 GFLOPS`)** | **`+34.51%`** `[33.85%, 34.61%]` | `max_ab_diff=0.0`, `64.38 MiB` |
| `vk_runner` ABBA vs Random Search lowered (`20cbb85f97fc6a05`, `64 regs`) | `794.26 us` (`4,731.57 GFLOPS`) | **`666.06 us` (`5,642.30 GFLOPS`)** | **`+19.25%`** `[4.02%, 19.38%]` | `max_ab_diff=0.0`, `64.38 MiB` |

### 2. Sibling Narrow-N Generalization (`17 <= n <= 32`, `test-backend-ops`, `GGML_VK_DISABLE_COOPMAT2=1`)

All 4 sibling `Q4_K` narrow-N shapes from `tests/test-backend-ops.cpp` pass with `0` spills (`stack_bytes=0`, `59 regs`, `23,552 B` shmem) and `cm1_exercised: true`:

| Shape | Est VRAM | Stock `cm1` (`32x32x32`) | Evolved `cm1` (`128x32x64`) | E2E ABBA Speedup |
| :--- | :--- | :--- | :--- | :--- |
| `q4_K 4096x17x14336` | `70.8 MiB` | `1153.15 us` (`1,731.3 GFLOPS`) | **`795.79 us` (`2,508.8 GFLOPS`)** | **`+44.91%`** |
| `q4_K 4096x24x14336` | `70.9 MiB` | `1091.22 us` (`2,583.0 GFLOPS`) | **`773.61 us` (`3,643.4 GFLOPS`)** | **`+41.06%`** |
| `q4_K 14336x24x4096` | `69.3 MiB` | `1037.80 us` (`2,715.9 GFLOPS`) | **`741.30 us` (`3,802.2 GFLOPS`)** | **`+40.00%`** |
| `q4_K 14336x32x4096` | `69.8 MiB` | `1061.85 us` (`3,539.2 GFLOPS`) | **`764.07 us` (`4,918.5 GFLOPS`)** | **`+38.97%`** |

### 3. Bounded Correctness & Live Peak VRAM Telemetry (`1,281 / 1,281` PASSED)

| Suite | Passed / Failed | VRAM Before / After | Peak VRAM (Peak Delta) |
| :--- | :--- | :--- | :--- |
| `MUL_MAT` quant (`q4_K\|q5_K\|q8_0\|q4_0`, `n <= 599`) | `414 / 0` | `5427 / 5427 MiB` | `5519 MiB` (**`+92 MiB`**) |
| `MUL_MAT` `f16` (`n <= 599`) | `399 / 0` | `5427 / 5427 MiB` | `5464 MiB` (**`+37 MiB`**) |
| `MUL_MAT_ID` (`q4_K\|q5_K\|q8_0\|q4_0\|f16`, `m <= 1999`, `n <= 4999`) | `468 / 0` | `5427 / 5427 MiB` | `5501 MiB` (**`+74 MiB`**) |

### 4. Equal-Budget (`B=16`) Campaigns & Surrogate-vs-E2E Kill-Gate Filter

Every hardware campaign ran in an isolated campaign-local archive (zero prior-eval reuse) against a symmetric equal-budget (`B=16`) Random Search control. Three candidates passed `vk_runner` ABBA + Random Search but failed the real `test-backend-ops` `>= 5.0%` E2E gate and were rejected by `e2e_kill_gate`:

| Regime | Winner Genome | `vk_runner` MAP-Elites ABBA | Random Search ABBA | Real `test-backend-ops` E2E | Kill-Gate Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `mul_mm_cm1 q4_K 4096x32x14336` | `67cc2224d9b56614` -> `876062c2f8f6e689` | `+27.00%` `[26.1%, 27.9%]` | `+15.39%` | **`+45.84%`** | **PROMOTED** |
| `mul_mm_cm1 q4_K 4096x16x14336` | `6661a22d00ea8169` | `+35.68%` `[35.1%, 36.4%]` | `+9.08%` | `+1.67%` (`755.52 -> 743.12 us`) | **REJECTED (`< 5%`)** |
| `mul_mat_vecq q8_0 4096x1x14336` | `6d4cf37678977e58` | `+17.98%` `[17.9%, 18.0%]` | `+10.95%` | `-3.42%` (`250.16 -> 259.02 us`) | **REJECTED (`< 5%`)** |
| `mul_mat_vecq q4_K 4096x4x14336` | `84de1a9ffdd791de` | `+67.14%` `[65.9%, 68.6%]` | `+48.17%` | `-46.35%` (`260.19 -> 484.98 us`) | **REJECTED (`< 5%`)** |
| `mul_mat_vecq q4_K 4096x1x14336` | `9fe92a167415aaff` | `+1.40%` `[1.3%, 1.5%]` | `+5.88%` | not exported | Filtered (`< 5%`) |
| `mul_mm_cm1 q4_K 4096x512x14336` | `d0c8abf66023fa60` | `-30.49%` `[-30.8%, -30.4%]` | `+0.00%` | not exported | Filtered (`< baseline`) |

### 5. Phase 2 Winners & End-to-End Kill Gate (`intel_uhd_gen9`, Intel UHD Graphics CML GT2)

Source: [`receipts/kill_gate_receipt_intel_uhd_gen9.json`](receipts/kill_gate_receipt_intel_uhd_gen9.json), patch: [`patches/intel_uhd_gen9_evolved_winners.patch`](patches/intel_uhd_gen9_evolved_winners.patch) (`patch_sha256`: `19d3e850730b4e6e0950c2ac1b00f1615554ea932cb27fe5b221e21d04e0e500`, `build_provenance_sha256`: `559592ba3659b9dec8f8a918826853897582a091576c03bfcfd2a615bdd0c4a0`).

- **Per-device & DP4A-safe localization:** Evolved Gen9 dispatch and `ROLL_SCALAR_K` (`constant_id = 14`) apply only when `device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !ggml_vk_agx_tuning_disabled()`, leaving Intel Gen12/Xe1+ DP4A devices (`integer_dot_product`) untouched even under `GGML_VK_DISABLE_COOPMAT=1`. LUT quants clamp `BK=64 -> 32` via `ggml_vk_agx_bk64_safe`.
- **Zero lowering drift (`3/3` `winner_g == exported_g`) & `SANDRUNE_PROF=1` parity (`3/3` `exported_prof_matches_runner: true`):**
  - `mm_m_q4k`: `44a95f70a1efff49` (`seeded`, `128x64x64, wm=16, wn=64, bs=256, tm=4, tn=4, k_loop_unroll=0, load_unroll=1, pad=1`, `100` GRFs, `25,344 B` shmem, `0` spills, `SIMD16`)
  - `mm_s_q4k`: `343fb510d78e55a7` (`mutated`, `128x32x32, wm=16, wn=32, bs=128, tm=4, tn=2, k_loop_unroll=0, load_unroll=1, pad=1`, `100` GRFs, `10,880 B` shmem, `0` spills, `SIMD16`)
  - `mm_m_f16`: `262c8a770fdc0f65` (`seeded`, `128x64x32, wm=16, wn=64, bs=256, tm=4, tn=4, k_loop_unroll=0, load_unroll=1, pad=1`, `88` GRFs, `13,056 B` shmem, `0` spills, `SIMD16`)

#### Primary E2E & Equal-Budget (`B=16`) `vk_runner` Revalidation (`3/3 all_gates_passed: true`)

| Slot (Genome) | Registered E2E `test-backend-ops` (`Stock -> Evolved`) | E2E Gain (Spills, SIMD) | `vk_runner` vs Stock (Campaign ME / Rnd) | `vk_runner` vs `rnd_raw` / `rnd_prod` (`max_ab_diff=0.0`) |
| :--- | :--- | :--- | :--- | :--- |
| `mm_m_q4k` (`44a95f70a1efff49`) | `4096x512x14336`: `505,541.38 -> 270,529.88 us` (`118.9 -> 222.3 GFLOPS`) | **`+86.87%`** (`179->100` GRFs, `75->0` spills, `SIMD8->16`) | **`+91.68%`** `[89.06%, 92.26%]` (ME `+92.85%` vs Rnd `+62.04%`) | vs `rnd_raw` (`2441894e871e7204`): **`+19.21%`** `[18.11%, 20.52%]`; vs `rnd_prod` (`44a95f70`): `+0.27%` `[-0.08%, +1.05%]` (identity) |
| `mm_s_q4k` (`343fb510d78e55a7`) | `4096x32x14336`: `41,740.76 -> 20,652.65 us` (`90.0 -> 182.0 GFLOPS`) | **`+102.11%`** (`170->100` GRFs, `76->0` spills, `SIMD8->16`) | **`+132.85%`** `[132.59%, 135.32%]` (ME `+134.08%` vs Rnd `+122.58%`) | vs `rnd_raw` (`26120eaa29e86fc9`): **`+5.45%`** `[4.29%, 7.76%]`; vs `rnd_prod` (`3a92cca81cacaf4f`): `-0.59%` `[-0.99%, +1.57%]` (tie) |
| `mm_m_f16` (`262c8a770fdc0f65`) | `4096x512x14336`: `532,216.75 -> 257,577.62 us` (`113.0 -> 233.4 GFLOPS`) | **`+106.62%`** (`173->88` GRFs, `75->0` spills, `SIMD8->16`) | **`+83.25%`** `[81.37%, 85.48%]` (ME `+83.39%` vs Rnd `+4.73%`) | vs `rnd_raw` (`9ed8a76360e3eb1d`): **`+75.37%`** `[72.46%, 76.02%]`; vs `rnd_prod` (`b362974ad314900c`): **`+26.41%`** `[25.36%, 27.90%]` |

#### Intel Gen9 Sibling Generalization (`7/7 no_regression_ok: true`, `10/10` zero spills / `0 B` scratch, `9/10` `SIMD16`)

Across all 10 verified Gen9 shapes (3 primary + 7 sibling E2E shapes), `10/10` eliminate all register spills (`0` spills / `0 B` scratch) and `9/10` unlock `SIMD16` (`f32 4096x512x14336` uses `SIMD8` while reducing GRFs `170 -> 74` and spills `49 -> 0`). Sibling gates check E2E `test-backend-ops` parity and zero spills (`SANDRUNE_PROF`) without comparing against standalone `vk_runner` profiles:

| Sibling Shape | Stock E2E (`us`, `GFLOPS`, GRFs / Spills / SIMD) | Evolved E2E (`us`, `GFLOPS`, GRFs / Spills / SIMD) | E2E ABBA Speedup |
| :--- | :--- | :--- | :--- |
| `q8_0 4096x512x14336` | `512,750.25 us` (`117.3`, `179r / 75s / S8`) | **`264,117.12 us` (`227.7`, `94r / 0s / S16`)** | **`+94.14%`** |
| `q4_0 4096x512x14336` | `522,548.00 us` (`115.1`, `179r / 75s / S8`) | **`239,314.59 us` (`251.3`, `92r / 0s / S16`)** | **`+118.35%`** |
| `q5_K 4096x512x14336` | `513,665.50 us` (`117.1`, `179r / 75s / S8`) | **`275,268.88 us` (`218.4`, `104r / 0s / S16`)** | **`+86.61%`** |
| `iq4_xs 4096x512x14336` | `512,339.75 us` (`117.4`, `179r / 75s / S8`) | **`276,822.75 us` (`217.2`, `88r / 0s / S16`)** | **`+85.08%`** |
| `f32 4096x512x14336` | `469,017.62 us` (`128.2`, `170r / 49s / S8`) | **`401,170.50 us` (`149.9`, `74r / 0s / S8`)** | **`+16.91%`** |
| `q4_K 14336x32x4096` | `40,982.50 us` (`91.7`, `170r / 76s / S8`) | **`19,713.79 us` (`190.6`, `100r / 0s / S16`)** | **`+107.89%`** |
| `q4_K 4096x33x14336` | `63,872.61 us` (`60.7`, `179r / 75s / S8`) | **`34,580.07 us` (`112.1`, `100r / 0s / S16`)** | **`+84.71%`** |

#### Intel Gen9 Correctness Suite (`1,922 / 1,922` PASSED, `ram_avail >= 7,386 MiB`)

| Suite | Passed / Failed | Available System RAM (Before / After) |
| :--- | :--- | :--- |
| `MUL_MAT` (`q4_K\|q5_K\|q8_0\|q4_0\|q2_K\|q3_K\|q6_K\|iq4_xs\|f16\|f32`, `n <= 69999`) | `1,448 / 0` | `7,753 / 7,454 MiB` |
| `MUL_MAT_ID` (`q4_K\|q8_0\|iq4_xs\|f16\|f32`) | `474 / 0` | `7,386 / 8,065 MiB` |

### 6. Multi-Vendor Archive & Z3 4-Theorem Formal Proofs

- **Archive (`39` regimes, `376` populated cells, `9` ABBA campaigns across `7` profiles):** `nvidia_turing` (`8` regimes / `98` cells, `6` ABBA), `amd_rdna3` (`6` / `67`), `apple_agx_m1` (`6` / `61`), `intel_xe1` (`6` / `59`), `intel_uhd_gen9` (`6` / `58`, `3` ABBA), `amd_rdna2` (`4` / `26`), `cpu_avx2_neon` (`3` / `7`). Source: [`archive/map_elites_archive.json`](archive/map_elites_archive.json).
- **Remote Z3 SMT Proofs (`27 / 27 all_passed=True`, `108 / 108` theorem flags):** All unique `GF(2)` swizzles, shears, and warp lane permutations from both MAP-Elites and Random Search controls (`bijection_unsat`, `inverse_unsat`, `bounds_unsat`, `frag_contiguity_unsat`). Source: [`receipts/z3_gf2_proofs.json`](receipts/z3_gf2_proofs.json).
