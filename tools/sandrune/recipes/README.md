# Sandrune Declarative Recipes

Dotfiles-first, version-controllable inference recipes for Apple Silicon Linux
(Asahi / Omarchy / Mesa Honeykrisp Vulkan).

Each TOML recipe captures a complete, UMA-safe serving profile across Sandrune's
four orthogonal tuning axes—so you can fit large-parameter coding, reasoning, or
long-context models into a **16 GiB Unified Memory (UMA)** Mac without manual
flag-wrangling or OOM kills.

## The Four Sandrune Tuning Axes

| Axis | Knob | What It Trades | Extra RAM |
| :--- | :--- | :--- | :--- |
| **1. Quantization** | GGUF quant (`Q4_K_M`, `Q1_0` 1-bit popcount) | Weight footprint vs. precision (`Q1_0` enables 5.22× (B=8 default; 5.75× at B=4) Zero-`pcw` popcount on AGX) | Shrinks weights |
| **2. MoE Width** | `--moe-k <n>` (`expert_used_count`) | Active experts per token (`k` escalation boosts coding/reasoning accuracy, zero retraining) | **0 B** |
| **3. Loop Depth** | `--loop <file.kloop>` + `--loop-passes <T>` | Recurrent depth escalation (`T=1 → T=2..4`) via `.kloop` v2 adapters | **~0 B VRAM** |
| **4. Engram Memory** | `--engram <file.keng>` | Static factual lookup offloaded to CPU-resident Q8 `.keng` v2 tables | **0 B GPU/VRAM** |

Combined with **Mesa Honeykrisp `0x6f` cooperative matrix** (`--coopmat`),
**`O_DIRECT` Zero-Bounce UMA loading** (`--load-mode dio`), **quantized KV cache**
(`q8_0` / `q4_0`), and **systemd user cgroup guardrails** (`MemoryHigh` / `MemoryMax`
/ `OOMScoreAdjust=500`), every recipe keeps the Wayland desktop responsive under load.

## Included 16 GiB Mac Recipes

| Recipe | Model Class | KV Cache | Key Levers | Best For |
| :--- | :--- | :--- | :--- | :--- |
| [`16gb-mac-coding-moe.toml`](./16gb-mac-coding-moe.toml) | 15B Sparse MoE (`Q4_K_M`) | `q8_0` | `0x6f` coopmat, `--moe-k` width scaling, `.kloop` `T=2`, optional `.keng` | Daily local coding assistant & tool use |
| [`16gb-mac-1bit-27b.toml`](./16gb-mac-1bit-27b.toml) | 27B Dense (`Q1_0` 1-bit) | `q8_0` | Zero-`pcw` popcount (`5.22×` B=8 default; `5.75×` at B=4), `O_DIRECT` Zero-Bounce UMA, stock Mesa 26.3.1 | Maximum parameter count on 16 GiB UMA |
| [`16gb-mac-longctx-64k.toml`](./16gb-mac-longctx-64k.toml) | 2B–8B Dense (`Q4_K_M`) | `q4_0` | 64k context, Flash Attention, strict cgroups, battery-safe power cap | Unplugged repo / PDF / log analysis |

## Quick Workflow

1. **Check host hardware, UMA budget & `0x6f` readiness:**

   ```bash
   sandrune doctor
   sandrune doctor --coopmat   # optional: only if you built the separate-prefix Mesa 0x6f ICD
   ```

2. **Inspect your local model against the Mac's UMA & DRAM bandwidth roofline:**

   ```bash
   sandrune advise ~/models/your-model.gguf
   ```

3. **Benchmark with live `macsmc_hwmon` watts & roofline efficiency:**

   ```bash
   sandrune bench ~/models/your-model.gguf --compare-stock
   ```

4. **Generate & preview a cgroup-safe systemd user unit (matching the recipe):**

   ```bash
   sandrune serve ~/models/your-model.gguf \
     --alias coding-moe \
     --host 127.0.0.1 --port 8080 \
     --ctx 16384 --kv-type q8_0 \
     --moe-k 6 \
     --loop ~/models/coding-moe.kloop --loop-passes 2 \
     --coopmat \
     --dry-run
   ```

   Pass `--start` instead of `--dry-run` to install `~/.config/systemd/user/sandrune-<alias>.service`
   and start it immediately. Monitor live UMA, watts, fan RPMs, and active units via
   Waybar (`sandrune waybar`) or `Super+Shift+I` (`sandrune-tui`).

## Portable Paths Convention

Recipes assume XDG-compliant, user-local paths:

- Models & adapters: `~/models/` (or `$XDG_DATA_HOME/sandrune/models/`)
- Vulkan pipeline cache: `$XDG_CACHE_HOME/sandrune/`
- Sandrune CLI / TUI: `~/.local/bin/sandrune` or `/usr/bin/sandrune`
- Bind address: `127.0.0.1:8080` (loopback only by default)
