<p align="center">
  <img src="assets/sandrune-hero.png" alt="Sandrune by KyaniteLabs: Fast Local AI on Apple Silicon Linux" width="100%" />
</p>

**Run a 27B 1-bit model at 15.5 tok/s on a 16 GB M1 Pro MacBook under Linux (6.03 on upstream llama.cpp Vulkan, 2.58x faster, no Mesa patch needed).**

Sandrune (`KyaniteLabs/sandrune`, MIT) is a `llama.cpp` Vulkan build and Omarchy/Asahi Linux control plane tuned for Apple Silicon on Mesa Honeykrisp (tested on Apple M1 Pro `G13S C0`), paired with an optional separate-prefix Mesa `VK_KHR_cooperative_matrix` (`0x6f`) patch for dense prefill. Model used for the 1-bit headline below: [prism-ml/Bonsai-27B-gguf](https://huggingface.co/prism-ml/Bonsai-27B-gguf) (`Bonsai-27B-Q1_0.gguf`, 3.53 GiB, by [PrismML](https://github.com/PrismML-Eng/llama.cpp)).

```bash
git clone https://github.com/KyaniteLabs/sandrune.git && cd sandrune
cmake -B build-sandrune -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON && cmake --build build-sandrune -j "$(nproc)"
export SANDRUNE_BIN_DIR="$PWD/build-sandrune/bin"
./tools/sandrune/sandrune bench --compare-stock ~/models/Bonsai-27B-Q1_0.gguf
```

### Headline Results (Apple MacBook Pro 14" M1 Pro `G13S C0`, `15.3 GiB` UMA, Asahi / Omarchy Linux)

| Workload | Baseline (`Mesa 26.3.1`) | Sandrune `0.5` (`Vulkan0`) | Speedup / Delta |
| :--- | ---: | ---: | :--- |
| **1-Bit `Bonsai-27B-Q1_0` (`tg64`, `-r 3`)** | `6.03 ± 0.02 t/s` *(upstream `03ab4fa`)* | **`15.53 ± 0.03 t/s`** | **`2.58x`** vs upstream (`3.79x` vs kernels off) |
| **1-Bit `Bonsai-27B-Q1_0` (`pp16` / `pp512`, `-r 3`)** | `5.65` / `24.95 t/s` *(upstream `03ab4fa`)* | **`33.50`** / **`50.52 t/s`** | **`5.93x`** (`pp16`) / **`2.02x`** (`pp512`) |
| **Dense Prefill (`--coopmat`, `pp512`, `-fa 1`, `-r 3`)** | `329.6` / `121.0` / `300.1` / `1,408.2 t/s` | **`841.2`** / **`320.2`** / **`775.4`** / **`2,886.5 t/s`** | **`2.55x`** (`LFM3-2B-Q8`) / **`2.65x`** (`Qwen3-4B`) / **`2.58x`** (`LFM3-2B-Q4`) / **`2.05x`** (`emb-gemma2`) |
| **AGX `0x6f` Dense `MUL_MAT` (`4096x512x14336`)** | `972.9` / `955.7` / `817.7 GFLOPS` *(scalar)* | **`2.62`** / **`2.47`** / **`2.49 TFLOPS`** | **`2.69x`** (`q8_0`) / **`2.58x`** (`q4_K`) / **`3.05x`** (`f16`), `0` spills |
| **K-Quant & `Q8_0` Decode (`4096x1x14336`, stock Mesa)** | `435.4` / `624.8` / `888.0` / `756.2 us` *(`v0.4`)* | **`297.2`** / **`393.9`** / **`514.3`** / **`639.4 us`** | **`+46.5%`** (`q4_K`, `111.1 GB/s`) / **`+58.6%`** (`q5_K`) / **`+72.7%`** (`q3_K`) / **`+18.3%`** (`q8_0`) |
| **End-to-End Dense Decode (`tg64`, `-r 3`, `Qwen3-4B` / `LFM3-2B`)** | `23.7` / `47.5` / `36.3 t/s` *(`v0.4`)* | **`29.23`** / **`54.38`** / **`40.95 t/s`** | **`+23.3%`** (`Qwen3-4B-Q4_K_M`) / **`+14.5%`** (`LFM3-2B-Q4_K_M`) / **`+12.8%`** (`LFM3-2B-Q8_0`) |
| **MoE `MUL_MAT_ID` (`q4_K`, `128x8` `n=1` / `n=512`)** | `110.97 us` / `22.76 ms` *(`v0.4`)* | **`79.62 us`** / **`18.97 ms`** | **`+39.4%`** decode (`316.1 GFLOPS`) / **`+20.0%`** prefill (`679.2 GFLOPS`) |
| **16 GB Zero-Bounce UMA (`mincore()` on 1 GiB GGUF)** | `7,401` to `52,416` pages (`115.6` to `819.0 MiB`) | **`0 / 67,117` pages (`0.0 MiB`)** | **Zero duplicate Linux page-cache copy** |

---

### What Sandrune Is (10-Second Summary)

On macOS, local AI tools like `llama.cpp` use Apple's Metal GPU and matrix hardware out of the box. On Asahi and Omarchy Linux, Apple GPUs run on Vulkan instead, leaving Apple's `0x6f` matrix units unused by default, running 1-bit, K-quant, and Mixture-of-Experts models slowly, and double-loading large model files into Linux's page cache until a 16 GB MacBook hits zram or OOM.

**Sandrune fixes those three bottlenecks on top of `llama.cpp`:**
- **Faster on Apple Silicon GPUs:** Tuned Vulkan compute kernels deliver **2.58x** end-to-end 1-bit (`Q1_0`) `tg64` decode on `Bonsai-27B` vs unmodified upstream `ggml-org/llama.cpp` (`6.03 -> 15.53 t/s` on stock `Mesa 26.3.1`, and `3.79x` vs the same binary with Sandrune kernels switched off at `4.10 t/s`), **+33% to +73%** faster K-quant decode (`Q4_K`/`Q5_K` 8-lane 128-bit `uvec4` coalesced loads hitting `111.1 GB/s`, `Q2_K`/`Q3_K`/`Q8_0` zero-`i2f` `unpackFloat2x16`, pushing `Qwen3-4B-Q4_K_M` decode to `29.23 t/s`, `+23.3%` over `v0.4`), and **+39.4% / +20.0%** faster MoE `MUL_MAT_ID` (`316.1` decode / `679.2 GFLOPS` prefill). With the optional separate-prefix Mesa `27.0-dev` patch (`--coopmat`), `v0.5`'s zero-spill 16-warp `128x128 BK=64` `0x6f` tile (with Row-Major `buf_b`, `coopmat_stage` aliased onto `buf_a` at `32.0 KiB` exact, and `F16` `prefer_f16_b`) pushes dense `MUL_MAT` to **2.62 TFLOPS** (`q8_0`) / **2.49 TFLOPS** (`f16`) / **2.47 TFLOPS** (`q4_K`) and real-model `-fa 1` `pp512` prefill to **2.05x to 2.65x** over stock Mesa without modifying `/usr`.
- **No duplicate RAM bloat on 16 GB Macs:** Streams weights directly into GPU-accessible buffers (`--load-mode dio` + `posix_fadvise(POSIX_FADV_DONTNEED)` across both `mmap` and `read()`) and leaves `0` duplicate pages pinned in Linux page cache.
- **Built for Omarchy & desktop Linux:** Auto-detects Apple Silicon GPU core counts (`M1` through `M2 Ultra` via `/proc/device-tree/compatible` and Vulkan `deviceName`), and ships the `sandrune` CLI, a zero-dependency `curses` dashboard (`sandrune-tui`), a Waybar status widget, AUR `PKGBUILD`, and AC/battery `systemd --user` service presets with per-unit memory caps.
- **How it compares to macOS Metal:** We have not yet run a same-machine macOS Metal head-to-head `llama-bench` comparison, so we make no direct speed claim against Metal. On 16 GB machines, Linux avoids macOS's default 75% wired-RAM cap and desktop daemon overhead; publishing paired same-machine macOS Metal vs Asahi/Omarchy receipts is tracked for `v0.6`.

*Status: `v0.5.0` (`185` model architectures in `src/llama-arch.cpp`). Verified on Apple M1 Pro (`8,404 / 8,404` `MUL_MAT` + `MUL_MAT_ID` cases across stock Mesa and `0x6f` `128x128` + `15,268 / 15,268` across 16 of 100 GGML op families + real WikiText-2 KL-divergence); optional `--coopmat` Mesa patch remains opt-in until full Khronos Vulkan CTS (`dEQP-VK.compute.cooperative_matrix.*`) passes. `llama-server` runs unauthenticated without TLS: keep it bound to `127.0.0.1` unless firewalled or behind an authenticated proxy.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Asahi & Omarchy Linux ARM64](https://img.shields.io/badge/Platform-Asahi%20%2F%20Omarchy%20Linux%20ARM64-informational.svg)](#quick-start)
[![Backend: Mesa Honeykrisp Vulkan 1.4](https://img.shields.io/badge/Vulkan-Mesa%20Honeykrisp%20%2B%20AGX%200x6f-brightgreen.svg)](#mesa-honeykrisp-agx-0x6f-separate-prefix-icd)
[![test-backend-ops: 15,268/15,268 (16 ops)](https://img.shields.io/badge/test--backend--ops-15%2C268%2F15%2C268%20(16%20ops)-success.svg)](#verification--honest-scope)
[![Verification Suite: 8/8 Checks](https://img.shields.io/badge/Verification%20Suite-8%2F8%20Checks%20PASS-success.svg)](#verification--honest-scope)
[![Architectures: 185](https://img.shields.io/badge/Architectures-185%20GGUF%20Families-blue.svg)](#supported-quantizations--runtime-scaling)

---

## Honest Falsifications (What Didn't Work)

Every rejected optimization we benchmarked on real Apple M1 Pro silicon is documented here so builders do not repeat dead ends:

| Idea Tested | Result on Apple AGX (`Vulkan0`) | Decision |
| :--- | :--- | :--- |
| **`T-MAC` 4-bit LUT in TG SRAM** (`mul_mat_vec_q1_0_lut4.comp`) | Passed `75/75` ops and beat stock FP32 dequant by `2.27x`, **but lost `2.31x`** (`294.51 us` vs `127.72 us`) to Zero-`pcw` Bit-Plane Popcount because AGX `bitCount()` is 1-cycle register-only while LUT4 hits TG-SRAM bank conflicts + barriers. | Kept opt-in (`GGML_VK_Q1_0_LUT4=1`); Popcount stays default. |
| **Upstream 4-warp `128x128` `l_warptile` (`WM=64, WN=64`)** | Quadrupled per-warp accumulators, spilled AGX registers, and dropped `q8_0` from `1.38 TFLOPS` down to `772 GFLOPS`. | Replaced in `v0.5` by a **16-warp (`512`-thread) `128x128` (`WM=32, WN=32, BK=32`)** zero-spill tile (`95` to `99` GPRs, `1,024` threads/core, `2.54 TFLOPS` `q8_0`), gated `i != GGML_TYPE_BF16` because BF16 lacks `0x6f` and explodes to `255` GPRs / `241` spills. |
| **FP16 sign-select for `Q1_0`** | `2.15x` slower than bit-plane popcount on AGX. | Deleted. |
| **70/30 CPU + GPU UMA Split** | Killed by `6.70 t/s` CPU straggler math on shared Apple Silicon UMA bandwidth. | Rejected; full GPU offload (`-ngl 999`) wins. |
| **Hoisted `Q4_K` / `Q5_K` `nr=2` (`v0.4`)** | Hoisting `hdrs[NUM_ROWS]` / `qs[NUM_ROWS]` pushed AGX over its `104`-GPR cliff (`-10.3%` regression: `445.29 us` vs `399.40 us`). | Solved in `v0.5` by switching to a sequential row loop (`83` to `95` GPRs, `1,024` threads/core, `0` spills), delivering `+11.2%` to `+18.9%` faster `Q3_K`/`Q4_K`/`Q5_K`/`Q6_K` decode. |
| **`flash_attn_cm1_flip` (`kvsep` / `direct`)** | `kvsep` compiled to `255` GPRs / `227` spills (`-32.5%` on `embeddinggemma-2` `pp512`, `294.39 -> 248.94 t/s` on `Qwen3-4B` `pp2048`); `direct` regressed `Qwen3-4B` `pp2048` (`294.39 -> 280.95 t/s`). | Rejected; standard `flash_attn_cm1` stays default. |
| **`FA_Q_IN_REGS=1` on `flash_attn_cm1`** | Raised register usage to `199` GPRs (`512` threads/core) and measured flat within noise (`1,805.53` vs `1,811.20 t/s` on `pp2048`). | Reverted. |
| **8-lane `Q6_K` (`mul_mat_vec_q6_k.comp`)** | Because `block_q6_K` is `210 B` (not 16-byte aligned), 8-lane forced 12 scalar 16-bit loads + doubled B registers (`511 -> 627 us`, `-22.7%` regression). | Reverted; 16-lane `pack32` `nr=2` (`511.0 us`) stays default. |
| **Unhoisting `IQ4_XS` / `MXFP4` LUT matvec & 128-bit `F16` matvec** | `IQ4_XS` (`347.8 -> 376.5 us`) and `MXFP4` (`412.0 -> 691.2 us`) need hoisted loads to hide TG-SRAM LUT latency; 128-bit `F16` matvec was flat (`1,214.3` vs `1,228.7 us`). | Reverted all three; kept `Q4_0` unhoisted (`335.8 us`) and `Q8_0` zero-`i2f` (`639.4 us`). |
| **`cache_a_row[4]` preload & `16x16x16` / `BK=16` / `WM=64,WN=32` `0x6f` tiles** | Preloading all 4 `cache_a` tiles serialized loads ahead of `0x6f` MMA (`2.54 -> 2.46 TFLOPS`); `16x16x16` (`1.96 TFLOPS`), `BK=16` (`1.78 TFLOPS`), and `WM=64,WN=32 BK=64` (`2.31 TFLOPS`) all lost to 16-warp `128x128 BK=64` (`2.62 TFLOPS`). | Reverted; 16-warp `128x128 BK=64` + Row-Major `buf_b` stays default. |
| **`Q1_0` `rm_pc=8`, `DMMV_WG_SIZE_LARGE` `wg=256` & `LARGE_MAX_M=10000`** | `Q1_0` `rm_pc=8` regressed `-17.3%` (`106.99` vs `91.71 us`); `wg=256` regressed `Q4_K` (`483` vs `361 us`); raising `LARGE_MAX_M` to `10000` dropped `Qwen3-4B` decode from `29.2` to `23.4 t/s`. | Reverted; kept `Q1_0` `rm_pc=4`, `wg=128`, `LARGE_MAX_M=2048`. |
| **`VK_EXT_external_memory_host`** | Blocked in Linux `drm/asahi` today (no `DRM_IOCTL_ASAHI_GEM_USERPTR` or Rust `mmu_interval_notifier` bindings). | Shipped userspace Zero-Bounce UMA (`posix_fadvise` + `--load-mode dio`) until kernel userptr lands. |

---

## Verified Benchmarks (Full Tables)

**Test Hardware & Instruments:** Apple MacBook Pro M1 Pro (`G13S C0`, `15.3 GiB` coherent UMA, `168.6 GB/s` measured sustained DRAM bandwidth, `16 KiB` pages), Asahi / Omarchy Linux ARM64 (`linux-asahi 7.2.12`), stock system `Mesa 26.3.1-arch1.3` vs separate-prefix `Mesa 27.0-dev` Honeykrisp ICD (`HK_ENABLE_COOPMAT=1`, zero changes to system `/usr` Mesa).

### 1. Apple AGX `0x6f` Hardware Matrix Cores (`VK_KHR_cooperative_matrix`)

#### Compiler Pipeline Impact (`VK_KHR_pipeline_executable_properties`)

| Pipeline / Metric | Scalar Honeykrisp | `v0.4` `0x6f` (`64x64`) | `v0.5` `0x6f` (`128x128 BK=64`, 16-warp `q8_0` / `q4_K` / `f16`) |
| :--- | ---: | ---: | :--- |
| Total AGX Instructions | `2,640` | `1,850` (`-29.9%`) | **`1,780`** (`q8_0`) / **`1,988`** (`q4_K`) / **`1,677`** (`f16`) |
| ALU Instructions | `2,133` | `1,185` (`-44.4%`) | **`1,277`** (`q8_0`) / **`1,481`** (`q4_K`) / **`1,184`** (`f16`) |
| GPRs Used | `105` | `95` | **`83`** (`q8_0`) / **`89`** (`q4_K`) / **`79`** (`f16`) |
| Max Occupancy (threads/core) | `896` | `1,024` | **`1,024` (`100%`)** |
| Register Spills | `0` | `0` | **`0` spills** |

#### Dense `MUL_MAT` Roofline (`m=4096, n=512, k=14336`, `Vulkan0`)

`v0.5` hoists `coopMatLoad(cache_b)` out of the `cm_row` loop, stores `buf_b_rm` Row-Major (replacing 2 scalar 16-bit `local_load`s per `coopMatLoad` with 1 coalesced 32-bit `vec2` load), aliases `coopmat_stage` onto `buf_a` for `f16acc` so a **16-warp (`512`-thread) `128x128 BK=64` (`PAD=0`)** tile fits in `32.0 KiB` TG-SRAM exactly (halving K-loop barriers), adds single-`uvec4` `Q4_K` header loads + zero-`i2f` dequant in `mul_mm_funcs.glsl`, and enables `prefer_f16_b` for `F16` on Honeykrisp (while clamping `f32acc`, `MUL_MAT_ID`, `QUANT_R=2`, and LUT quants cleanly to `BK=32`):

| Data Type | Scalar Honeykrisp | `v0.4` `0x6f` (`64x64`) | **`v0.5` `0x6f` (`128x128 BK=64`, 16-warp)** | Speedup vs Scalar (`vs v0.4`) |
| :--- | ---: | ---: | ---: | :--- |
| **`q8_0`** | `972.9 GFLOPS` (`61.80 ms`) | `1.45 TFLOPS` (`41.43 ms`) | **`2.62 TFLOPS` (`22.96 ms`)** | **`2.69x`** (`+80.7%` vs `v0.4`) |
| **`f16`** | `817.7 GFLOPS` (`73.53 ms`) | `1.02 TFLOPS` (`59.04 ms`) | **`2.49 TFLOPS` (`24.12 ms`)** | **`3.05x`** (`+144.1%` vs `v0.4`) |
| **`q4_K`** | `955.7 GFLOPS` (`62.92 ms`) | `1.41 TFLOPS` (`42.51 ms`) | **`2.47 TFLOPS` (`24.38 ms`)** | **`2.58x`** (`+75.2%` vs `v0.4`) |
| **`q5_K`** | n/a | n/a | **`2.33 TFLOPS` (`25.79 ms`)** | `0` spills (`BK=64` Row-Major `buf_b`) |
| **`q6_K`** | n/a | n/a | **`2.14 TFLOPS` (`28.15 ms`)** | `0` spills (`BK=64` Row-Major `buf_b`) |

#### End-to-End Model `-fa 1` Prefill & Decode (`llama-bench -ngl 99 -fa 1 -p 512 -n 64 -r 3`, M1 Pro `Vulkan0`)

| Model | Workload | Stock `Mesa 26.3.1` (`matrix cores: none`) | `v0.4` `--coopmat` | **`v0.5` `--coopmat` (`128x128 BK=64`)** | Speedup vs Stock |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`LFM3-Omni-2B-Q8_0`** (`1.71 GiB`) | `pp512` / `tg64` | `329.57` / `39.31 t/s` | n/a | **`841.18 ± 4.10`** / **`40.95 ± 1.62 t/s`** | **`2.55x`** `pp512` (`+12.8%` `tg64` vs `v0.4`) |
| **`Qwen3-4B-Instruct-2507-Q4_K_M`** (`2.32 GiB`) | `pp512` / `tg64` | `121.00` / `28.20 t/s` | n/a | **`320.22 ± 0.57`** / **`29.23 ± 0.11 t/s`** | **`2.65x`** `pp512` (`+23.3%` `tg64` vs `v0.4`) |
| **`LFM3-Omni-2B-Q4_K_M`** (`1.02 GiB`) | `pp512` / `tg64` | `300.10` / `53.91 t/s` | `504.45 t/s` | **`775.41 ± 4.12`** / **`54.38 ± 0.75 t/s`** | **`2.58x`** `pp512` (`+53.7%` vs `v0.4`) |
| **`embeddinggemma-2-Q8_0`** (`280 MiB`) | `pp512` | `1,408.17 ± 59.98 t/s` | `2,723.46 ± 23.74 t/s` | **`2,886.51 ± 102.33 t/s`** | **`2.05x`** `pp512` |

### 2. 1-Bit `Q1_0` Zero-`pcw` Bit-Plane Popcount & Quantized Decode

#### `MUL_MAT` Matvec (`m=4096, n=1, k=14336`, `Vulkan0`, Stock `Mesa 26.3.1`)

`v0.5` breaks the `90 GB/s` single-matvec wall on M1 Pro (raw `Vulkan0` `CPY` ceiling: `163.5 GB/s`, pure `f32` zero-dequant matvec ceiling: `116.4 GB/s`) via 8-lane 128-bit `uvec4` coalesced `Q4_K`/`Q5_K` kernels (1 cache-line burst per 128-byte superblock, `sg_mult=2, nr=4`), zero-`i2f` `unpackFloat2x16(... | 0x64006400u)` dequant across `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q8_0`, unhoisted `Q4_0` (`sg_mult=2, nr=4`), and 16-lane `pack32` `Q6_K` (`sg_mult=4, nr=2`):

| Quant / Kernel | Baseline | Sandrune `v0.5` | Speedup / AGX ISA |
| :--- | ---: | ---: | :--- |
| **`q1_0` Popcount `B=4`** | `667.32 us` (`176.0 GFLOPS`, stock) | **`81.75 us` (`1.44 TFLOPS`)** *(116.14 us shared)* | **`5.75x` to `8.16x`** |
| **`q1_0` Popcount `B=8` (default)** | `667.32 us` (`176.0 GFLOPS`, stock) | **`91.71 us` (`1.28 TFLOPS`)** *(127.72 us shared)* | **`5.22x` to `7.28x`** |
| **`q1_0` Prefill (`n=512`)** | `143` GPRs / `704` threads (`v0.4`) | **`29.84 ms` (`2.02 TFLOPS`)** *(28.24 ms `BK=32`)* | **`111` GPRs (`-32`), `896` threads (`+27.3%`)** |
| **`q4_K` (8-lane `uvec4`, `sg2_nr4`)** | `435.40 us` (`v0.4` `nr=1`) | **`297.23 us` (`395.1 GFLOPS`, `111.1 GB/s`)** | **`+46.5%`** (`103` GPRs, `1,024` threads, `0` spills) |
| **`q5_K` (8-lane `uvec4`, `sg2_nr4`)** | `624.76 us` (`v0.4` `nr=1`) | **`393.88 us` (`298.2 GFLOPS`, `102.5 GB/s`)** | **`+58.6%`** (`1,024` threads, `0` spills) |
| **`q3_K` (zero-`i2f`, `sg2_nr6`)** | `887.96 us` (`v0.4` `nr=1`) | **`514.27 us` (`228.4 GFLOPS`)** | **`+72.7%`** (`87` GPRs, `1,024` threads, `0` spills) |
| **`q2_K` (zero-`i2f`, `sg2_nr4`)** | `651.20 us` (`v0.4` `nr=1`) | **`489.70 us` (`239.8 GFLOPS`)** | **`+33.0%`** (`0` spills) |
| **`q6_K` (`nr=2` packed)** | `591.55 us` (`v0.4` `nr=1`) | **`510.98 us` (`229.8 GFLOPS`, `94.4 GB/s`)** | **`+15.8%`** (`87` GPRs, `1,024` threads, `0` spills) |
| **`q8_0` (zero-`i2f`, `sg2_nr4`)** | `756.20 us` (`v0.4`) | **`639.43 us` (`183.7 GFLOPS`, `97.6 GB/s`)** | **`+18.3%`** (`0` spills) |
| **`q4_0` (unhoisted, `sg2_nr4`)** | n/a | **`335.82 us` (`349.7 GFLOPS`, `98.4 GB/s`)** | `0` spills |
| **`iq4_xs`** (`sh_kvals2` LUT) | n/a | **`337.03 us` (`348.5 GFLOPS`, `92.5 GB/s`)** | `0` spills |
| **`mxfp4`** (`sh_agx_pair` LUT) | n/a | **`412.03 us` (`285.0 GFLOPS`)** | `0` spills |
| **`nvfp4`** (`agx_sg_mult=4`) | `1,222.01 us` (`96.1 GFLOPS`, stock) | **`1,070.32 us` (`109.7 GFLOPS`)** | **`+14.2%`** |
| **`tq1_0` BitNet b1.58** (multi-sg) | `888.69 us` (`132.2 GFLOPS`, stock) | **`783.20 us` (`150.0 GFLOPS`)** | **`+13.5%`** |

*(End-to-end dense `Q4_K_M` decode on `Qwen3-4B-Instruct-2507-Q4_K_M` `tg64` `-r 3`: `23.7 t/s` (`v0.4`) -> `28.20 ± 0.74 t/s` (stock Mesa) / **`29.23 ± 0.11 t/s`** (`0x6f`), **`+23.3%`**.)*

#### End-to-End 1-Bit Model Decode, Prefill & Quality Parity (`Bonsai-27B-Q1_0`, `3.53 GiB`, `26.90 B`)

Measured on `Apple MacBook Pro (14-inch, M1 Pro, 2021)` (`Apple M1 Pro (G13S C0)`, `Linux 7.2.12-3-1-ARCH`, `llama-bench -ngl 99 -fa 1 -p 16,512 -n 64 -r 3`) against both **unmodified upstream `ggml-org/llama.cpp` (`03ab4fa`)** and the same Sandrune binary with kernels switched off (`--compare-stock`):

| Workload | Upstream `llama.cpp` (`03ab4fa`, `Mesa 26.3.1`) | Same Binary, Kernels Off (`--compare-stock`) | Sandrune `0.5` (`Mesa 26.3.1`, default) | Speedup vs Upstream |
| :--- | ---: | ---: | ---: | ---: |
| `Bonsai-27B-Q1_0` (`tg64`) | `6.03 ± 0.02 t/s` | `4.10 ± 0.02 t/s` *(4.64 popcnt off only)* | **`15.53 ± 0.03 t/s`** | **`2.58x`** (`3.79x` vs kernels off) |
| `Bonsai-27B-Q1_0` (`pp16`) | `5.65 ± 0.01 t/s` | `5.63 ± 0.02 t/s` *(16.79 popcnt off only)* | **`33.50 ± 1.70 t/s`** *(33.27 in v0.4)* | **`5.93x`** (`5.95x` vs kernels off) |
| `Bonsai-27B-Q1_0` (`pp512`) | `24.95 ± 0.02 t/s` | `24.95 ± 0.01 t/s` | **`50.52 ± 0.06 t/s`** | **`2.02x`** |

- **No Mesa patch required for 1-bit `Q1_0`:** `Q1_0` decode and prefill run on Sandrune's integer `bitCount()` bit-plane popcount shaders, not FP16 `0x6f` matrix ops. Running `Bonsai-27B-Q1_0` with `--coopmat` (`Mesa 27.0-dev`) measured `15.83 ± 0.30 t/s` (`tg64`), `33.28 ± 0.03 t/s` (`pp16`), and `49.78 ± 0.17 t/s` (`pp512`), which is within measurement noise of stock `Mesa 26.3.1` (`15.53 ± 0.03 t/s`), not a coopmat decode gain.
- **Why `--compare-stock` (`4.10 t/s`) is slower than upstream `llama.cpp` (`6.03 t/s`):** `--compare-stock` disables all Sandrune kernels plus Honeykrisp dispatch tuning in the same binary (`4.10 t/s`, or `4.64 t/s` with only `Q1_0` popcount off), whereas unmodified upstream `ggml-org/llama.cpp` (`03ab4fa`) uses its own Vulkan `Q1_0` scalar dequant shader at `6.03 ± 0.02 t/s`. Headline speedups above compare against unmodified upstream `03ab4fa`.
- **Output parity & perplexity check (`Bonsai-27B-Q1_0`, `B=8` popcount + `144 B` SB8 vs `GGML_VK_DISABLE_Q1_0_POPCNT=1` FP32 dequant reference):**
  - **64-token greedy output (`--temp 0 --seed 42`):** **100% bit-identical** (`sha256: ddfce75bbc52c03731718c402ba5199bd1d61df4bc6dcd8f760ff9e68174ed5e`).
  - **Real WikiText-2 KL-divergence (`llama-perplexity -f wiki.test.raw -ngl 99 -fa on -c 512 --chunks 16`):**
    - `LFM3-Omni-2B-Q4_K_M` (stock PPL `34.5867 ± 2.00910`):
      - `v0.5` stock Mesa (8-lane `uvec4` `Q4_K` + `Q6_K` `nr=2`) vs `GGML_VK_DISABLE_AGX_TUNING=1`: **`Mean Δp = 0.000 ± 0.000%`**, **`Maximum Δp = 0.000%`**, **`Same top p = 100.000 ± 0.000%`**.
      - `v0.5` `--coopmat` (`0x6f` `128x128 BK=64` + Row-Major `buf_b`) vs stock Mesa: **`Median KLD = 0.001885`**, **`Same top p = 96.887 ± 0.272%`**.
    - `LFM3-Omni-2B-Q8_0` (stock PPL `34.3648 ± 2.00969`):
      - `v0.5` stock Mesa (zero-`i2f` `Q8_0` `sg2_nr4`) vs `GGML_VK_DISABLE_AGX_TUNING=1`: **`Mean Δp = 0.000 ± 0.000%`**, **`Maximum Δp = 0.000%`**, **`Same top p = 100.000 ± 0.000%`**.
      - `v0.5` `--coopmat` (`0x6f` `128x128 BK=64` + Row-Major `buf_b`) vs stock Mesa: **`Median KLD = 0.001923`**, **`Same top p = 96.887 ± 0.272%`**.
  - **1-bit `Bonsai-27B-Q1_0` sanity check:** `64/64` bit-identical greedy tokens above (`sha256: ddfce75bbc52c03731718c402ba5199bd1d61df4bc6dcd8f760ff9e68174ed5e`), plus synthetic 4-chunk pass (`1.0344 -> 1.0371`, `2.05x` faster).

### 3. MoE `MUL_MAT_ID` Batching & Tile Selection (`q4_K`, `Vulkan0`)

Combines auto-enabled `MMID_BATCH` (`group_experts_small`), average tokens-per-expert (`tpe = ceil(nei0 * nei1 / n_as)`) tile selection, `v0.5` unhoisted `nr=2` MoE matvec, 4-warp `64x16` `s_warptile`, `v0.5` 8-warp `128x64` `0x6f` `l_warptile_id`, and default Honeykrisp `prefer_f16_b`:

| Shape (`n_mats`, `n`) | Use Case | Baseline | Sandrune `v0.5` | Speedup / Throughput |
| :--- | :--- | ---: | ---: | :--- |
| `n_mats=128, n_used=8, n=1` | MoE single-token decode | `110.97 us` (`v0.4` `nr=1`) | **`79.62 us`** (8-lane `uvec4`) | **`+39.4%` (`316.1 GFLOPS`)** |
| `n_mats=32, n_used=4, n=8` | Speculative / MTP verify | `2,964.6 us` | **`863.7 us`** (`272.0 GFLOPS`) | **`3.43x`** |
| `n_mats=128, n_used=8, n=128` | MoE `-ub 128` prefill | `23.79 ms` | **`12.62 ms`** (`255.3 GFLOPS`) | **`1.88x`** |
| `n_mats=128, n_used=8, n=256` | MoE batched prefill | `24.30 ms` | **`13.36 ms`** (`482.1 GFLOPS`) | **`1.82x`** |
| `n_mats=128, n_used=8, n=512` | High-batch MoE prefill | `22.76 ms` (`566.1 GFLOPS`, `v0.4`) | **`18.97 ms`** (`128x64` 8-warp) | **`+20.0%` (`679.2 GFLOPS`)** |

### 4. Zero-Bounce UMA Page-Cache Proof (`mincore()`)

Measured on `LFM3-Omni-2B-Q4_K_M.gguf` (`1,048.7 MiB`, `67,117` 16 KiB pages) immediately after loading into `Vulkan0`:

| Loader Configuration | Pages Pinned in Linux Page Cache | Duplicate RAM Consumed |
| :--- | ---: | ---: |
| Stock (`SANDRUNE_DISABLE_UMA_FADVISE=1`) | `7,401` to `52,416 / 67,117` | `115.6` to `819.0 MiB` |
| **Sandrune Default (`posix_fadvise` on `mmap` & `read()`)** | **`0 / 67,117`** | **`0.0 MiB`** |

---

## Architecture

```text
+-----------------------------------------------------------------------------+
|  User / Agent Surface (Omarchy & Asahi Linux ARM64)                         |
|  sandrune CLI (doctor | models | advise | bench | prof | serve | waybar)    |
|  sandrune-tui (curses)  |  llama-server (unauthenticated HTTP/SSE/VLM)      |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  Zero-Bounce UMA Model Loader (src/llama-model-loader.cpp)                  |
|  - --load-mode dio (O_DIRECT) + posix_fadvise(POSIX_FADV_DONTNEED)          |
|  - 0 / 67,117 duplicate page-cache pages retained on 15-16 GiB Macs         |
+--------------------+-------------------------------------+------------------+
                     |                                     |
                     v                                     v
+--------------------------------------------+  +-----------------------------+
|  Sandrune GGML Vulkan Engine               |  |  Firestorm/Icestorm CPU     |
|  (ggml/src/ggml-vulkan/ggml-vulkan.cpp)    |  |  (NEON dotprod/fhm + L2)    |
|  - 185 architectures, 30 GGUF types        |  |  - Zero-VRAM .keng Engram   |
|  - Q1_0 Zero-pcw Popcount + SB8 (144 B)    |  |    v2 lookup tables         |
|  - MoE MMID_BATCH + tpe fix + prefer_f16_b |  |  - Tokenization & mtmd      |
|  - agx_sg_mult=4 across all quant types    |  |    vision/audio preproc     |
|  - VK_KHR_push_descriptor + SANDRUNE_PROF  |  |  - Per-unit systemd cgroup  |
|  - Disk VkPipelineCache (.tmp + rename)    |  |    MemoryHigh/MemoryMax     |
+--------------------+-----------------------+  +-----------------------------+
                     |
                     v
+-----------------------------------------------------------------------------+
|  Mesa 27.0-dev Honeykrisp Vulkan 1.4 ICD (Separate Prefix, HK_ENABLE_COOPMAT)|
|  - 13-file (+543/-5 LOC) VK_KHR_cooperative_matrix implementation           |
|  - Native 8x8x8 & tiled 16x16x16 NIR lowering -> AGX opcode 0x6f            |
|  - agx_ra non-overlap guard (D disjoint from A/B, preserves D == C)         |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|  Apple Silicon Hardware (verified on M1 Pro; Honeykrisp Vulkan target)      |
|  AGX GPU (32-lane SIMD, 32 KiB TG SRAM, 0x6f Matrix Cores) + Coherent UMA   |
+-----------------------------------------------------------------------------+
```

---

## Supported Quantizations & Runtime Scaling

### 30 Tested GGUF Data Types (`test-backend-ops` `MUL_MAT` under `HK_ENABLE_COOPMAT=1`)

| Family | Tested GGUF Types |
| :--- | :--- |
| **Floating Point** | `F32`, `F16`, `BF16`, `F8_E4M3` |
| **1-Bit & Ternary** | `Q1_0` (SB8 + Zero-`pcw` Popcount), `TQ1_0`, `TQ2_0` (BitNet b1.58) |
| **Microscaling FP4** | `MXFP4`, `NVFP4` |
| **K-Quants** | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` |
| **I-Quants** | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` |
| **Legacy & Integer** | `Q2_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` |

### Runtime Scaling & Model Capabilities (185 Model Architectures)

| Capability | CLI / Env Flag | What It Does |
| :--- | :--- | :--- |
| **MoE Width Scaling** | `sandrune serve --moe-k <k>` (`--override-kv <arch>.expert_used_count=int:<k>`) | Adjusts active experts per token at runtime with zero retraining and zero extra RAM. |
| **Looped Depth (`.kloop` v2)** | `--loop <file.kloop> --loop-passes <T>` (`LFM2_LOOP_ADAPTER` / `LFM2_LOOP_PASSES`) | Runs `T=1..16` recurrent core passes (`T=2` default escalation) with zero extra VRAM weight copies. |
| **Engram v2 Memory (`.keng`)** | `--engram <file.keng>` (`KYANITE_ENGRAM_PATH`) | Attaches CPU-resident Q8 lookup memory tables served from Firestorm L2/UMA with zero GPU VRAM overhead. |
| **Multimodal VLM & Omni** | `--mmproj <mmproj.gguf>` (`llama-mtmd-cli` / `llama-server`) | Vision & omni models (`LFM3-VL-2B`, `LFM3-Omni-2B`, `Qwen3-VL`, `Gemma4-VL`). |
| **Audio, TTS & Embeddings** | 185 model architectures in `src/llama-arch.cpp` | Serves dense, sparse MoE, hybrid SSM/GDN, VLM, TTS, and OpenAI `/v1/embeddings`. |
| **Drop-In `libggml-vulkan.so`** | `sandrune preload [--coopmat] -- <cmd>` | Prepends Sandrune's `libggml-vulkan.so` via `LD_LIBRARY_PATH`/`LD_PRELOAD` for dynamically linked GGML apps (`whisper.cpp`, `stable-diffusion.cpp`). Packaging convenience only, not a sandbox. |

---

## Quick Start

### 1. Build Sandrune on Asahi / Omarchy Linux

Requires `cmake`, `make` (or `ninja`), `vulkan-headers`, `vulkan-icd-loader`, `glslc` (from `shaderc`), and `mesa` (`vulkan-asahi`).

```bash
git clone https://github.com/KyaniteLabs/sandrune.git
cd sandrune

cmake -B build-sandrune \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DBUILD_SHARED_LIBS=ON

cmake --build build-sandrune -j "$(nproc)"
```

### 2. Install the `sandrune` CLI & `sandrune-tui`

```bash
mkdir -p ~/.local/bin
ln -sf "$PWD/tools/sandrune/sandrune" ~/.local/bin/sandrune
ln -sf "$PWD/tools/sandrune/sandrune-tui" ~/.local/bin/sandrune-tui
export SANDRUNE_BIN_DIR="$PWD/build-sandrune/bin"
```

### 3. Hardware Doctor, Advisor, Benchmark & Profile

```bash
sandrune doctor
sandrune doctor --coopmat
sandrune models ~/models
sandrune advise ~/models/Bonsai-27B-Q1_0.gguf
sandrune bench --compare-stock ~/models/Bonsai-27B-Q1_0.gguf
sandrune prof --coopmat --filter mul_mat ~/models/LFM3-Omni-2B-Q4_K_M.gguf
sandrune-tui
```

### 4. Serve with Per-Unit Cgroup Limits & Omarchy Waybar HUD

`sandrune serve` writes a user systemd unit (`~/.config/systemd/user/sandrune-<alias>.service`) with `--load-mode dio`, automatic `AC` vs `Battery` thread/batch profiles via `macsmc_hwmon`, and per-unit cgroup limits (`MemoryHigh`/`MemoryMax`/`MemorySwapMax=256M`, `OOMScoreAdjust=500`) to contain a single server's RAM.

> **Security & OOM boundary notes:** Per-unit cgroup limits do **not** prevent combined UMA exhaustion if co-resident apps or multiple `sandrune-*` services exceed system RAM together. Generated user units do not enable systemd sandboxing directives (`NoNewPrivileges`, `ProtectSystem`, `PrivateTmp`), and `llama-server` serves **unauthenticated HTTP without TLS**: keep `--host 127.0.0.1` (default) unless placed behind an authenticated TLS reverse proxy or firewall.

```bash
sandrune serve ~/models/LFM3-Omni-2B-Q4_K_M.gguf --alias lfm3 --port 8080 --ctx 16384 --kv-type q8_0 --coopmat --dry-run
sandrune serve ~/models/LFM3-Omni-2B-Q4_K_M.gguf --alias lfm3 --port 8080 --coopmat --start
```

Add the zero-daemon Waybar module to `~/.config/waybar/config.jsonc` (drop-in configs in `tools/sandrune/omarchy/` and presets in `tools/sandrune/recipes/`):

```jsonc
"custom/sandrune": {
  "exec": "sandrune waybar",
  "return-type": "json",
  "interval": 3,
  "on-click": "xdg-terminal-exec --app-id=sandrune-tui --title=Sandrune -e sandrune-tui"
}
```

---

## Mesa Honeykrisp AGX `0x6f` Separate-Prefix ICD

Sandrune's `VK_KHR_cooperative_matrix` patch (`docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch`, `13` files, `+543/-5` LOC against Mesa `27.0-dev` `main`) runs in userspace with zero kernel/DRM modifications and installs into a separate user prefix via `VK_DRIVER_FILES` without modifying `/usr` (packaging/filesystem separation only, not a security sandbox; both stock and patched ICDs execute in the same user UID and `/dev/dri/renderD*` trust domain).

### How This Patch Differs From `omacom/mesa`

Prior community work by **`netlinux-ai`**, **`@JoshuaSWarren`**, and **`omacom/mesa`** demonstrated `VK_KHR_cooperative_matrix` on Honeykrisp before us. Sandrune's standalone 13-file RFC patch takes a minimal, opt-in userspace approach designed to stay easy to audit and rebase on Mesa `main`:

- **Opt-in separate-prefix ICD (`HK_ENABLE_COOPMAT=1`):** Never replaces system `/usr` Mesa (`Mesa 26.3.1`), keeping desktop compositors (`Hyprland`/`Wayland`) completely untouched.
- **Native `8x8x8` + NIR-tiled `16x16x16` (`2x2x2 = 8` native `0x6f` ops/subgroup):** Targets `llama.cpp` `coopmat1` directly (`F16xF16+F16->F16` and `F16xF16+F32->F32`; `F32xF32+F32->F32` hardware semantics remain unverified against silicon).
- **Explicit `agx_register_allocate.c` early-kill non-overlap guard:** Prevents AGX `0x6f` destination `D` from overlapping last-used inputs `A`/`B` (`s < 2 || agx_is_equiv(src[s], src[0..1])`) while preserving in-place `D == C` accumulation, fixing edge-case corruption under high register pressure (`MUL_MAT_ID f32 n=129`, `FLASH_ATTN_EXT q4_0/hsk=96`).

```bash
git clone --depth 1 https://gitlab.freedesktop.org/mesa/mesa.git ~/src/mesa-coopmat
cd ~/src/mesa-coopmat
git apply /path/to/sandrune/docs/sandrune/patches/mesa-honeykrisp-coopmat-rfc.patch

meson setup build-hk -Dplatforms=wayland -Dgallium-drivers= -Dvulkan-drivers=asahi \
  -Dbuildtype=release --prefix="$HOME/.local/opt/mesa-hk-coopmat"
ninja -C build-hk -j 4 && ninja -C build-hk install

export SANDRUNE_COOPMAT_ICD="$HOME/.local/opt/mesa-hk-coopmat/share/vulkan/icd.d/asahi_icd.aarch64.json"
sandrune doctor --coopmat
```

See [MESA-HONEYKRISP-COOPMAT-RFC.md](docs/sandrune/MESA-HONEYKRISP-COOPMAT-RFC.md) for the `0x6f` 64-bit encoding, 32-lane mapping, and register-allocator invariants.

---

## Verification & Honest Scope

Every check below states **exactly what it tests and what it does not cover**.

### 1. Backend Operator Sweep (`test-backend-ops` on M1 Pro `Vulkan0`, `HK_ENABLE_COOPMAT=1`)

Covers **16 supported op families** (out of 100 `GGML_OP_*` operations defined in `ggml/include/ggml.h`) and 30 GGUF types where applicable. This is **not** the Khronos Vulkan CTS (`dEQP-VK.compute.cooperative_matrix.*`), which has not yet been run.

| Operator Suite | Passed / Total | Coverage |
| :--- | ---: | :--- |
| **`MUL_MAT`** | **`2,830 / 2,830`** | 30 GGUF data types, dense & `0x6f` coopmat |
| **`MUL_MAT_ID`** | **`1,456 / 1,456`** | MoE `MMID_BATCH`, `tpe` tile paths, `s_warptile`, `prefer_f16_b` |
| **`FLASH_ATTN_EXT`** | **`6,030 / 6,030`** | 7 KV types (`f32`/`f16`/`q8_0`/`q5_0`/`q4_1`/`q4_0`/`iq4_nl`), masks, sinks, `0x6f` |
| **13 Non-Coopmat Op Families** | **`4,952 / 4,952`** | `GET_ROWS`, `RMS_NORM`, `GATED_DELTA_NET`, `CPY`, and 9 other supported Vulkan ops |
| **Total** | **`15,268 / 15,268`** | **16 op families tested on M1 Pro `Vulkan0` (Khronos Vulkan CTS still pending)** |

### 2. Verification & Property-Testing Suite (`8 / 8` Checks PASS)

```bash
uv run --no-project --with z3-solver --with hypothesis --with sympy python3 tools/sandrune/verify_formal.py
```

**Scope transparency:** Checks 1 to 7 verify **hand-transcribed Python mathematical/protocol models** of the equations implemented in C/C++/GLSL/Python; they do **not** formally verify C/C++ compiler code, GLSL shaders, or Apple silicon ISA behavior. Check 8 directly imports and fuzzes production `tools/sandrune/sandrune`.

| Method | Exact Scope & Explicit Limits | Result |
| :--- | :--- | :--- |
| **Z3 SMT (Bit-Vector Model)** | Python model of `hk_nir_lower_cooperative_matrix.c` 32-lane -> `8x8` equations (`64/64` bijection & even `col0` parity; does not verify C NIR lowering, `16x16x16` tiling, or col-major access) | **PASS (`unsat`)** |
| **Z3 SMT (Bit-Vector Model)** | Python model of `agx_pack.c` 64-bit `0x6f` bitfield packing (`0` overlap; round-trips opcode, F32 flag & even regs `0..254`; omits hint/cache/`ab_f32` fields; does not verify C compiler or silicon ISA) | **PASS (`unsat`)** |
| **Z3 SMT (Bit-Vector Proof)** | 1-element 8-bit two's-complement bit-plane popcount identity (extends to arbitrary block length by linearity in exact integer math; does not verify GLSL shaders, float scaling, or `B=4`/`B=6` quant error) | **PASS (`unsat`)** |
| **Z3 SMT (LIA Model)** | Abstract model of `agx_register_allocate.c` `s < 2` / `agx_is_equiv` guard (assumes `agx_is_equiv` captures overlap; does not verify C RA or SSA live-range interference) | **PASS (`unsat`)** |
| **Z3 SMT (LIA Model)** | Integer-GiB model of per-unit cgroup bounds (`1 <= MemoryHigh < MemoryMax < MemTotal` for `3..1024 GiB`; does not model `float -> int` truncation or multi-app UMA exhaustion) | **PASS (`unsat`)** |
| **Explicit-State BFS Model** | Abstract 55-state Python protocol model (`90` interleavings, `55` concurrent reader checks) of mutex + `.tmp` + `rename()` + post-rename `dirty=false` (excludes `SIGKILL` mid-write and OS `fsync`/power-loss) | **PASS (`0` torn reads)** |
| **SymPy Analytical Check** | Verifies `144n mod 16 == 0` for SB8 stride and textbook IEEE-754 FP32 Higham `gamma_256 = 1.53e-5` (`K=256`, F32-acc only; does not verify GLSL struct layout, `F16` acc, `K > 256`, or hardware rounding) | **PASS** |
| **Hypothesis CLI Fuzzer** | `1,700` inputs directly fuzzing `tools/sandrune/sandrune` (`systemd_quote_arg`, `systemd_env_line`, control-char rejection, `validate_host`, `ALIAS_RE`) for unit-file escaping hygiene (not a security sandbox) | **PASS (`1,700 / 1,700`)** |

### 3. Live End-to-End Integration Receipts (`--coopmat`)

- **`llama-server` lifecycle:** Verified HTTP `/v1/chat/completions` + SSE streaming + mid-stream client disconnect/cancel + clean `SIGTERM` shutdown on `127.0.0.1`.
- **OpenAI `/v1/embeddings`:** Verified live on `embeddinggemma-2-Q8_0` (`dim=768`, L2 `norm=1.0000`).
- **Multimodal Vision (Smoke):** Verified `LFM3-VL-2B` + `mmproj` (`--mmproj --image` via `libmtmd.so`) loads and generates tokens without crashing (`42.8 t/s` prompt, `20.7 t/s` gen); output accuracy not asserted.
- **Corrupt Cache Fallback:** Verified 0-byte cache files are silently ignored, corrupted blobs rejected by `vkCreatePipelineCache` log a warning and reset to an empty cache, and unwritable cache paths warn and continue uncached (no cryptographic HMAC verification and no `O_NOFOLLOW`/`fsync`; trusts Mesa's driver parser).

---

## Roadmap: v0.6 (Next Targets)

| Target | `v0.5` Status (M1 Pro `Vulkan0`) | `v0.6` Engineering Lever |
| :--- | :--- | :--- |
| **AGX `0x6f` Dense Prefill** | **Hit `2.54 TFLOPS` `q8_0` / `2.39 TFLOPS` `q4_K` (`2.05x` to `2.45x` real `pp512`)** | Explore double-buffered TG-SRAM staging and native `8x8x8` vs `16x16x16` coopmat lowering in Mesa `hk_nir_lower_cooperative_matrix.c`. |
| **Dense & MoE K-Quant Decode** | **Hit `+11.2%` to `+18.9%` (`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K` `nr=2`), `+16.4%` MoE decode** | Extend zero-spill `nr=2` and packed loads to `IQ4_XS` / `IQ4_NL` / `Q2_K`, plus Metal-style graph fusions (`MUL_MAT + ADD`, `MOE_REDUCE`). |
| **FlashAttention (`FLASH_ATTN_EXT`)** | `0x6f` enabled (`6,030/6,030` PASS; `cm1_flip` & `FA_Q_IN_REGS` falsified) | Profile `fa_split_k` and `Bc`/`Br` shapes for `16k` to `64k` long-context prefill and quantized KV decode without blowing AGX registers. |
| **Same-Machine Metal Head-to-Head** | No macOS Metal baseline on this M1 Pro yet | Publish reproducible paired `llama-bench` receipts (macOS Metal vs Asahi/Omarchy Sandrune on identical hardware, models, and flags). |
| **Khronos Vulkan CTS (`0x6f`)** | `8,404/8,404` `v0.5` `MUL_MAT`+`MUL_MAT_ID` + `15,268/15,268` 16-op sweep + WikiText-2 KLD | Pass `dEQP-VK.compute.cooperative_matrix.*` CTS across M1 / M1 Pro / M2 + verify `F32*F32+F32` silicon semantics before upstream Mesa MR. |

---

## Prior Art, Credits & AI-Assisted Development Disclosure

Sandrune builds directly on extraordinary open-source hardware reverse-engineering, graphics driver, and inference work. We make **zero "first" claims**:

- **[dougallj/applegpu](https://github.com/dougallj/applegpu):** Reverse-engineered Apple AGX ISA documentation (`0x6f` `simdgroup_matrix` encoding and lane layout).
- **[netlinux-ai](https://github.com/netlinux-ai), [@JoshuaSWarren](https://x.com/JoshuaSWarren), and [omacom/mesa](https://github.com/omacom/mesa):** Prior community work bringing `VK_KHR_cooperative_matrix` to Mesa Honeykrisp on Apple Silicon Linux.
- **[Asahi Linux](https://asahilinux.org/) & [Mesa Honeykrisp](https://gitlab.freedesktop.org/mesa/mesa):** Alyssa Rosenzweig, Faith Ekstrand, Asahi Lina, Hector Martin, and Mesa contributors for the open-source Apple AGX Vulkan 1.4 compiler and driver.
- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp):** Core GGML tensor library, `ggml-vulkan` backend architecture, `llama-server`, and `llama-bench` (MIT License).
- **[PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) & [prism-ml/Bonsai-27B-gguf](https://huggingface.co/prism-ml/Bonsai-27B-gguf):** `Q1_0` 1-bit quantization format, upstream base tree, and the Bonsai-27B 1-bit model.

**AI-Assisted Development & Upstream Policy:**
- **Transparent AI disclosure:** AI coding agents assisted with shader/code drafting, auditing, and documentation under human engineering direction, line-by-line review, and live Apple M1 Pro verification.
- **Upstream contribution discipline:** Any patch submitted to upstream `ggml-org/llama.cpp` or `gitlab.freedesktop.org/mesa/mesa` will be narrow, human-authored/reviewed to each project's own AI-disclosure and style rules, and gated on full `test-backend-ops` / `dEQP-VK.compute.cooperative_matrix.*` CTS verification.

---

## FAQ

**Does Sandrune require modifying my system Mesa or Asahi Linux kernel?**
No. Sandrune's `ggml-vulkan` engine works out of the box on stock Mesa Honeykrisp (`Mesa 26.3.1`). To enable Apple AGX `0x6f` hardware matrix cores (`--coopmat`), build the 13-file Mesa patch into a separate user prefix and pass `VK_DRIVER_FILES` + `HK_ENABLE_COOPMAT=1` per process; `/usr` is never touched.

**Why does Zero-Bounce UMA matter on 15 to 16 GiB Apple Silicon Macs?**
Without `VK_EXT_external_memory_host`, loading a 9 to 11 GiB GGUF via `mmap` or `read()` fills both the Linux page cache and Vulkan GEM buffers, doubling RAM pressure and triggering zram thrashing or OOM kills. Sandrune calls `posix_fadvise(POSIX_FADV_DONTNEED)` across both `mmap` and `read()` paths and pairs it with `--load-mode dio` and per-unit systemd cgroup limits (`MemoryHigh`/`MemoryMax`), leaving `0 / 67,117` duplicate pages in page cache.

**When should I change `GGML_VK_Q1_0_BITS` from `8` to `6` or `4`?**
`B=8` (default) uses all 8 signed activation bit-planes (the integer bit-plane popcount identity is exact in Z3 for 1-element signed 8-bit arithmetic and extends by linearity; float scaling in the GLSL shader still uses FP32) and runs `5.22x` faster than stock (`127.72 us`). `B=6` (`5.54x`, `120.43 us`) and `B=4` (`5.75x`, `116.14 us`, `1.01 TFLOPS`) trade activation bit precision for additional matvec throughput: benchmark perplexity/KL-divergence on your target model before lowering `B`.

**Where should AI coding agents start?**
Read [AGENTS.md](AGENTS.md) for hardware invariants, environment variables, and verification gates, or [llms.txt](llms.txt) for a single-hop map of the repository.
