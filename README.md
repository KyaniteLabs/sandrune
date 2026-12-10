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

| Workload | Upstream `llama.cpp` (`03ab4fa`, `Mesa 26.3.1`) | Sandrune `0.4` (`Vulkan0`) | Speedup / Delta |
| :--- | ---: | ---: | :--- |
| **1-Bit `Bonsai-27B-Q1_0` (`tg64`, `-r 3`)** | `6.03 ± 0.02 t/s` *(4.10 kernels off)* | **`15.53 ± 0.03 t/s`** | **`2.58x`** vs upstream (`3.79x` vs kernels off) |
| **1-Bit `Bonsai-27B-Q1_0` (`pp16` / `pp512`, `-r 3`)** | `5.65` / `24.95 t/s` | **`33.27`** / **`50.52 t/s`** | **`5.89x`** (`pp16`) / **`2.02x`** (`pp512`) |
| **1-Bit `Q1_0` Matvec (`4096×1×14336`)** | `667.32 us` (`176.0 GFLOPS`) | **`116.14–127.72 us`** (`0.92–1.01 TFLOPS`) | **`5.22x` (`B=8`) – `5.75x` (`B=4`)** |
| **Dense Prefill (`--coopmat`, `-fa 1` `pp512`, `-r 3`)** | `330.74` / `1,416.0 t/s` | **`504.45`** / **`2,723.5 t/s`** | **`+52.5%`** (`LFM3-Omni-2B`) / **`+92.3%`** (`embeddinggemma-2`) |
| **MoE `MUL_MAT_ID` (`q4_K`, `32×8` / `128×128`)** | `2,964.6 us` / `23.79 ms` | **`863.7 us`** / **`12.62 ms`** | **`3.43x`** / **`1.88x`** (`566.1 GFLOPS` @ `n=512`) |
| **16 GB Zero-Bounce UMA (`mincore()` on 1 GiB GGUF)** | `7,401–52,416` pages (`115.6–819.0 MiB`) | **`0 / 67,117` pages (`0.0 MiB`)** | **Zero duplicate Linux page-cache copy** |

---

### What Sandrune Is (10-Second Summary)

On macOS, local AI tools like `llama.cpp` use Apple's Metal GPU and matrix hardware out of the box. On Asahi and Omarchy Linux, Apple GPUs run on Vulkan instead, leaving Apple's `0x6f` matrix units unused by default, running 1-bit and Mixture-of-Experts models slowly, and double-loading large model files into Linux's page cache until a 16 GB MacBook hits zram or OOM.

**Sandrune fixes those three bottlenecks on top of `llama.cpp`:**
- **Faster on Apple Silicon GPUs:** Tuned Vulkan compute kernels give **5.22x–5.75x** faster 1-bit (`Q1_0`) matvec (**2.58x** end-to-end `tg64` decode on `Bonsai-27B` vs unmodified upstream `ggml-org/llama.cpp`: `6.03 -> 15.53 t/s` on stock `Mesa 26.3.1`, and `3.79x` vs the same binary with Sandrune kernels switched off at `4.10 t/s`) and **1.88x–3.43x** faster MoE `MUL_MAT_ID`, plus an optional separate-prefix Mesa `27.0-dev` patch (`--coopmat`) driving Apple's `0x6f` hardware matrix units (**+52.5% to +92.3%** faster dense `pp512` prefill) without modifying `/usr`.
- **No duplicate RAM bloat on 16 GB Macs:** Streams weights directly into GPU-accessible buffers (`--load-mode dio` + `posix_fadvise(POSIX_FADV_DONTNEED)` across both `mmap` and `read()`) and leaves `0` duplicate pages pinned in Linux page cache.
- **Built for Omarchy & desktop Linux:** Ships the `sandrune` CLI, a zero-dependency `curses` dashboard (`sandrune-tui`), a Waybar status widget, AUR `PKGBUILD`, and AC/battery `systemd --user` service presets with per-unit memory caps.
- **How it compares to macOS Metal:** We have not yet run a same-machine macOS Metal head-to-head `llama-bench` comparison, so we make no direct speed claim against Metal. On 16 GB machines, Linux avoids macOS's default 75% wired-RAM cap and desktop daemon overhead; closing the remaining dense-decode (`66.3%` -> `75%+` DRAM bus) and `0x6f` prefill (`1.45` -> `2.0+ TFLOPS`) headroom is our explicit `v0.5` target.

*Status: `v0.4` (`185` model architectures in `src/llama-arch.cpp`). Verified on Apple M1 Pro (`15,268 / 15,268` supported `test-backend-ops` cases across 16 of 100 GGML op families); optional `--coopmat` Mesa patch remains opt-in until full Khronos Vulkan CTS (`dEQP-VK.compute.cooperative_matrix.*`) passes. `llama-server` runs unauthenticated without TLS: keep it bound to `127.0.0.1` unless firewalled or behind an authenticated proxy.*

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
| **`128x128` `l_warptile` on AGX `0x6f`** | Spilled AGX registers and dropped `q8_0` from `1.38 TFLOPS` down to `772 GFLOPS`. | Reverted cleanly; `mul_mat_l = false` on Honeykrisp (`64x64` zero-spill `m_warptile` wins). |
| **FP16 sign-select for `Q1_0`** | `2.15x` slower than bit-plane popcount on AGX. | Deleted. |
| **70/30 CPU + GPU UMA Split** | Killed by `6.70 t/s` CPU straggler math on shared Apple Silicon UMA bandwidth. | Rejected; full GPU offload (`-ngl 999`) wins. |
| **`Q4_K` / `Q5_K` `nr=2, mult=4`** | Register over-packing caused a `-10.3%` decode regression (`445.29 us` vs `399.40 us` stock). | Fixed to `nr=1, mult=4` (`398.76 us`). |
| **`VK_EXT_external_memory_host`** | Blocked in Linux `drm/asahi` today (no `DRM_IOCTL_ASAHI_GEM_USERPTR` or Rust `mmu_interval_notifier` bindings). | Shipped userspace Zero-Bounce UMA (`posix_fadvise` + `--load-mode dio`) until kernel userptr lands. |

---

## Verified Benchmarks (Full Tables)

**Test Hardware & Instruments:** Apple MacBook Pro M1 Pro (`G13S C0`, `15.3 GiB` coherent UMA, `168.6 GB/s` measured sustained DRAM bandwidth, `16 KiB` pages), Asahi / Omarchy Linux ARM64 (`linux-asahi 7.2.12`), stock system `Mesa 26.3.1-arch1.3` vs separate-prefix `Mesa 27.0-dev` Honeykrisp ICD (`HK_ENABLE_COOPMAT=1`, zero changes to system `/usr` Mesa).

### 1. Apple AGX `0x6f` Hardware Matrix Cores (`VK_KHR_cooperative_matrix`)

#### Compiler Pipeline Impact (`matmul_f16` via `VK_KHR_pipeline_executable_properties`)

| Metric | Scalar Honeykrisp | AGX `0x6f` Coopmat | Delta |
| :--- | ---: | ---: | ---: |
| Total AGX Instructions | `2,640` | **`1,850`** | **`-29.9%`** |
| ALU Instructions | `2,133` | **`1,185`** | **`-44.4%`** |
| GPRs Used | `105` | **`95`** | **`-9.5%`** |
| Max Occupancy (threads/core) | `896` | **`1,024`** | **`+14.3%`** |
| Register Spills | `0` | **`0`** | `0` spills |

#### Dense `MUL_MAT` Roofline (`m=4096, n=512, k=14336`, `Vulkan0`)

| Data Type | Scalar Honeykrisp | AGX `0x6f` Coopmat | Speedup |
| :--- | ---: | ---: | ---: |
| **`q8_0`** | `972.9 GFLOPS` (`61.80 ms`) | **`1.45 TFLOPS`** (`41.43 ms`) | **`+49.2%` (`1.49x`)** |
| **`q4_K`** | `955.7 GFLOPS` (`62.92 ms`) | **`1.41 TFLOPS`** (`42.51 ms`) | **`+48.0%` (`1.48x`)** |
| **`f16`** | `817.7 GFLOPS` (`73.53 ms`) | **`1.02 TFLOPS`** (`59.04 ms`) | **`+24.5%` (`1.25x`)** |

#### End-to-End Model `-fa 1` Prefill (`llama-bench -ngl 99 -fa 1 -p 512 -n 0 -r 3`, M1 Pro `Vulkan0`)

| Model | Prompt Length | Stock `Mesa 26.3.1` (`matrix cores: none`) | Sandrune `--coopmat` (`Mesa 27.0-dev` `0x6f`) | Speedup |
| :--- | :---: | ---: | ---: | ---: |
| **`embeddinggemma-2-Q8_0`** | `pp512` (`-r 3`) | `1,416.04 ± 20.41 t/s` | **`2,723.46 ± 23.74 t/s`** | **`+92.3%` (`1.92x`)** |
| **`LFM3-Omni-2B-Q4_K_M`** | `pp512` (`-r 3`) | `330.74 ± 0.47 t/s` | **`504.45 ± 3.44 t/s`** | **`+52.5%` (`1.53x`)** |

### 2. 1-Bit `Q1_0` Zero-`pcw` Bit-Plane Popcount & Quantized Decode

#### `MUL_MAT` Matvec (`m=4096, n=1, k=14336`, `Vulkan0`)

| Quant / Kernel | Stock OFF | Sandrune `v0.4` | Speedup |
| :--- | ---: | ---: | :--- |
| **`q1_0` Popcount `B=4`** | `667.32 us` (`176.0 GFLOPS`) | **`116.14 us` (`1.01 TFLOPS`)** | **`5.75x`** |
| **`q1_0` Popcount `B=6`** | `667.32 us` (`176.0 GFLOPS`) | **`120.43 us` (`975.2 GFLOPS`)** | **`5.54x`** |
| **`q1_0` Popcount `B=8` (default)** | `667.32 us` (`176.0 GFLOPS`) | **`127.72 us` (`919.5 GFLOPS`)** | **`5.22x`** |
| **`nvfp4`** (`agx_sg_mult=4`) | `1,222.01 us` (`96.1 GFLOPS`) | **`1,070.32 us` (`109.7 GFLOPS`)** | **`+14.2%`** |
| **`tq1_0` BitNet b1.58** (multi-sg) | `888.69 us` (`132.2 GFLOPS`) | **`783.20 us` (`150.0 GFLOPS`)** | **`+13.5%`** |
| **`q4_K`** (`nr=1, mult=4`) | `402.25 us` (`292.0 GFLOPS`) | **`398.76 us` (`294.5 GFLOPS`)** | Fixed `-10.3%` regression |
| **`q6_K`** | `438.17 us` (`268.0 GFLOPS`) | **`431.62 us` (`272.1 GFLOPS`)** | **`+1.5%`** (`111.7 GB/s`, `66.3%` bus) |

#### End-to-End 1-Bit Model Decode, Prefill & Quality Parity (`Bonsai-27B-Q1_0`, `3.53 GiB`, `26.90 B`)

Measured on `Apple MacBook Pro (14-inch, M1 Pro, 2021)` (`Apple M1 Pro (G13S C0)`, `Linux 7.2.12-3-1-ARCH`, `llama-bench -ngl 99 -fa 1 -p 16,512 -n 64 -r 3`) against both **unmodified upstream `ggml-org/llama.cpp` (`03ab4fa`)** and the same Sandrune binary with kernels switched off (`--compare-stock`):

| Workload | Upstream `llama.cpp` (`03ab4fa`, `Mesa 26.3.1`) | Same Binary, Kernels Off (`--compare-stock`) | Sandrune `0.4` (`Mesa 26.3.1`, default) | Speedup vs Upstream |
| :--- | ---: | ---: | ---: | ---: |
| `Bonsai-27B-Q1_0` (`tg64`) | `6.03 ± 0.02 t/s` | `4.10 ± 0.02 t/s` *(4.64 popcnt off only)* | **`15.53 ± 0.03 t/s`** | **`2.58x`** (`3.79x` vs kernels off) |
| `Bonsai-27B-Q1_0` (`pp16`) | `5.65 ± 0.01 t/s` | `5.63 ± 0.02 t/s` *(16.79 popcnt off only)* | **`33.27 ± 0.04 t/s`** | **`5.89x`** (`5.91x` vs kernels off) |
| `Bonsai-27B-Q1_0` (`pp512`) | `24.95 ± 0.02 t/s` | `24.95 ± 0.01 t/s` | **`50.52 ± 0.06 t/s`** | **`2.02x`** |

- **No Mesa patch required for 1-bit `Q1_0`:** `Q1_0` decode and prefill run on Sandrune's integer `bitCount()` bit-plane popcount shaders, not FP16 `0x6f` matrix ops. Running `Bonsai-27B-Q1_0` with `--coopmat` (`Mesa 27.0-dev`) measured `15.83 ± 0.30 t/s` (`tg64`), `33.28 ± 0.03 t/s` (`pp16`), and `49.78 ± 0.17 t/s` (`pp512`), which is within measurement noise of stock `Mesa 26.3.1` (`15.53 ± 0.03 t/s`), not a coopmat decode gain.
- **Why `--compare-stock` (`4.10 t/s`) is slower than upstream `llama.cpp` (`6.03 t/s`):** `--compare-stock` disables all Sandrune kernels plus Honeykrisp dispatch tuning in the same binary (`4.10 t/s`, or `4.64 t/s` with only `Q1_0` popcount off), whereas unmodified upstream `ggml-org/llama.cpp` (`03ab4fa`) uses its own Vulkan `Q1_0` scalar dequant shader at `6.03 ± 0.02 t/s`. Headline speedups above compare against unmodified upstream `03ab4fa`.
- **Output parity & perplexity check (`Bonsai-27B-Q1_0`, `B=8` popcount + `144 B` SB8 vs `GGML_VK_DISABLE_Q1_0_POPCNT=1` FP32 dequant reference):**
  - **64-token greedy output (`--temp 0 --seed 42`):** **100% bit-identical** (`sha256: ddfce75bbc52c03731718c402ba5199bd1d61df4bc6dcd8f760ff9e68174ed5e`).
  - **Perplexity sanity check (`llama-perplexity -c 512 --chunks 4` on a repeated synthetic technical paragraph, not WikiText-2):** FP32 reference `1.0344 ± 0.00158` (`83.51 s/pass`) vs Sandrune `B=8` **`1.0371 ± 0.00171`** (`40.83 s/pass`, `2.05x` faster pass, `delta = +0.0027` / `+0.26%`). Full WikiText-2 KL-divergence eval is tracked for `v0.5`.

### 3. MoE `MUL_MAT_ID` Batching & Tile Selection (`q4_K`, `Vulkan0`)

Combines auto-enabled `MMID_BATCH` (`group_experts_small`), average tokens-per-expert (`tpe = ceil(nei0 * nei1 / n_as)`) tile selection, 4-warp `64x16` AGX `0x6f` `s_warptile`, and default Honeykrisp `prefer_f16_b` (`+6.3%`):

| Shape (`n_mats`, `n`) | Use Case | Baseline | Sandrune `v0.4` | Speedup / Throughput |
| :--- | :--- | ---: | ---: | :--- |
| `n_mats=32, n=8` | Speculative / MTP verify | `2,964.6 us` | **`863.7 us`** (`272.0 GFLOPS`) | **`3.43x`** |
| `n_mats=128, n=128` | MoE `-ub 128` prefill | `23.79 ms` | **`12.62 ms`** (`255.3 GFLOPS`) | **`1.88x`** |
| `n_mats=128, n=256` | MoE batched prefill | `24.30 ms` | **`13.36 ms`** (`482.1 GFLOPS`) | **`1.82x`** |
| `n_mats=128, n=512` | High-batch MoE prefill | n/a | **`22.76 ms`** | **`566.1 GFLOPS`** |

### 4. Zero-Bounce UMA Page-Cache Proof (`mincore()`)

Measured on `LFM3-Omni-2B-Q4_K_M.gguf` (`1,048.7 MiB`, `67,117` 16 KiB pages) immediately after loading into `Vulkan0`:

| Loader Configuration | Pages Pinned in Linux Page Cache | Duplicate RAM Consumed |
| :--- | ---: | ---: |
| Stock (`SANDRUNE_DISABLE_UMA_FADVISE=1`) | `7,401`–`52,416 / 67,117` | `115.6–819.0 MiB` |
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

**Scope transparency:** Checks 1–7 verify **hand-transcribed Python mathematical/protocol models** of the equations implemented in C/C++/GLSL/Python; they do **not** formally verify C/C++ compiler code, GLSL shaders, or Apple silicon ISA behavior. Check 8 directly imports and fuzzes production `tools/sandrune/sandrune`.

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

## Roadmap: v0.5 (Closing & Beating the macOS Metal Gap)

| Target | v0.4 Baseline (M1 Pro `Vulkan0`) | v0.5 Engineering Lever |
| :--- | :--- | :--- |
| **Dense Decode Roofline** (`q4_K` / `q6_K` / `q8_0`) | `111.7 GB/s` (`66.3%` of `168.6 GB/s` DRAM bus) | Target **`75%–85%` DRAM bus** (`126–143 GB/s`): vectorized 128-bit (`uvec4`) matvec loads, tuned unroll & subgroup reduction paths, and AGX dequant scheduling. |
| **AGX `0x6f` Dense Prefill** (`MUL_MAT`) | `1.45 TFLOPS` `q8_0` / `1.41 TFLOPS` `q4_K` | Target **`2.0+ TFLOPS`**: double-buffered TG-SRAM staging, native `8x8x8` vs `16x16x16` coopmat tile sweep, and register-pressure-aware `k`-unrolling (`0` spills). |
| **FlashAttention (`FLASH_ATTN_EXT`)** | `0x6f` enabled (`6,030/6,030` PASS) | Profile `fa_split_k` / tile shapes (`Bc`/`Br`) on AGX `32 KiB` TG SRAM for long-context (`16k–64k`) prefill & quantized KV decode. |
| **Same-Machine Metal Head-to-Head** | No macOS Metal baseline on this M1 Pro yet | Publish reproducible paired `llama-bench` receipts (macOS Metal vs Asahi/Omarchy Sandrune on identical hardware, models, and flags). |
| **Khronos Vulkan CTS (`0x6f`)** | `15,268/15,268` `test-backend-ops` (16 op families) | Pass `dEQP-VK.compute.cooperative_matrix.*` CTS across M1 / M1 Pro / M2 + verify `F32*F32+F32` silicon semantics before upstream Mesa MR. |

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

**Why does Zero-Bounce UMA matter on 15–16 GiB Apple Silicon Macs?**
Without `VK_EXT_external_memory_host`, loading a 9–11 GiB GGUF via `mmap` or `read()` fills both the Linux page cache and Vulkan GEM buffers, doubling RAM pressure and triggering zram thrashing or OOM kills. Sandrune calls `posix_fadvise(POSIX_FADV_DONTNEED)` across both `mmap` and `read()` paths and pairs it with `--load-mode dio` and per-unit systemd cgroup limits (`MemoryHigh`/`MemoryMax`), leaving `0 / 67,117` duplicate pages in page cache.

**When should I change `GGML_VK_Q1_0_BITS` from `8` to `6` or `4`?**
`B=8` (default) uses all 8 signed activation bit-planes (the integer bit-plane popcount identity is exact in Z3 for 1-element signed 8-bit arithmetic and extends by linearity; float scaling in the GLSL shader still uses FP32) and runs `5.22x` faster than stock (`127.72 us`). `B=6` (`5.54x`, `120.43 us`) and `B=4` (`5.75x`, `116.14 us`, `1.01 TFLOPS`) trade activation bit precision for additional matvec throughput: benchmark perplexity/KL-divergence on your target model before lowering `B`.

**Where should AI coding agents start?**
Read [AGENTS.md](AGENTS.md) for hardware invariants, environment variables, and verification gates, or [llms.txt](llms.txt) for a single-hop map of the repository.
