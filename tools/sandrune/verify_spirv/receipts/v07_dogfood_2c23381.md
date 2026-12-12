# Sandrune v0.7 (`2c233816`) SPIR-V Formal Verification Receipt

- **Target Snapshot:** Read-only snapshot of v0.7 commit `2c2338166acfaabe1f7f6a240439b8eeaec6dd81` (`vulkan-shaders`, deleted from `/tmp/m2-v07-dogfood` after verification)
- **Verification Engine:** `tools.sandrune.verify_spirv` `dogfood_v07` run CPU-only on `x86_64` Linux (`--workers 2` replay across cached `2c23381` `.spv` binaries, `load1=11.98`; `128,680.8 ms` on `--workers 4` at `load1=5.26`; CPU-only execution, zero Vulkan/GPU execution)
- **Compiled Shaders:** `29 / 29` (`glslc` + `spirv-val` clean)
- **Aggregate Verdict:** `62 PASS`, `0 HOST-GUARDED`, `0 FAIL` (`227,802.9 ms` final `--workers 2` replay)
- **Machine Receipt:** [v07_dogfood_2c23381.json](v07_dogfood_2c23381.json)

---

## 1. Decode & Mathematical Equivalence (`28 / 28 PASS`)

| Family / Check | Shaders Tested | Coverage & Result | Wall Time (ms) |
| :--- | :--- | :--- | ---: |
| `Q8_0_SB8` & `Q8_0_SB8_K8` | `v07_dequant_q8_0_sb8`, `v07_dmmv_q8_0_sb8_{f32,f16}_sg`, `v07_dmmv_q8_0_sb8_k8_f32_sg` | `96` dequant elements (`bi` in `{0,1,5,7}`, `il` in `{0,1}`) + `256/256` SB8 weights bit-exact `int8` & 1-to-1 paired across `nc in {1,2,5}` & `k8` (`6/6 PASS`) | `18,023.5` |
| `Q4_0_SB8` & `Q4_0_SB8_K8` | `v07_dequant_q4_0_sb8`, `v07_dmmv_q4_0_sb8_{f32,f16}_sg`, `v07_dmmv_q4_0_sb8_k8_f32_sg` | `96` nibble dequants + `256/256` zero-`i2f` nibble decodes & `(nibble, b)` pairings across `nc in {1,2,5}` & `k8` (`6/6 PASS`) | `25,793.8` |
| `IQ4_XS_SB2` (272 B SoA) | `v07_dequant_iq4_xs_sb2`, `v07_dmmv_iq4_xs_sb2_{f32,f16}_sg` | `16/16` `sh_kvals` + `512/512` `bi in {0,1}` dequants; `256/256` `sh_kvals2`, SoA `meta[0..1]` 6-bit scales & `512/512` `B` paired across `nc in {1,3,5}` (`5/5 PASS`) | `11,506.3` |
| `Q6_K_SB8` (1680 B SoA) | `v07_dequant_q6_k_sb8`, `v07_dmmv_q6_k_sb8_{f32,f16}_sg` | `32` `wgy=0..7` dequants + `nc in {1,2,5}` (`row=0->bi=0` & cross-SB `row=1->bi=4`, `phased in {0,1}`) matching raw `ql`/`qh` (`6/6 PASS`) | `6,402.7` |
| Phased `Q2_K` & `Q3_K` (`nc=2`) | `v07_dmmv_q2_k_f32_sg`, `v07_dmmv_q3_k_f32_sg` | Two-half phased `calc_superblock`: `256/256` `B` covered across both halves & bit-exact unit-basis match vs `nc=1` (`2/2 PASS`) | `5,110.4` |
| FWHT (`N=64`) & Fused `mul_f16` | `v07_fwht_f32`, `v07_fwht_shmem_f32`, `v07_fwht_mul_f16` | `128` shuffle outputs bit-exact IEEE-754 == shmem (`0` races) & exact `0.125 * H_64`; `packHalf2x16->unpackHalf2x16` & `vec_flags={0,7}` (`2/2 PASS`) | `156,545.6` |
| `Q1_0` Producer-Consumer (`SG x B`) | `v07_quantize_q1_0_planes`, `v07_dmmv_q1_0_pc_sg` | Full `9/9` (`SG in {16,32,64} x B in {4,6,8}`) Stage-1 producer (`amax`/`sq`/`sy2`/`sysq4`/planes) + Stage-2 (`BV` popcount + `FMA` + corner e2e) (`PASS`) | `70,487.2` |

## 2. Workgroup / Buffer Bounds Safety (`3 / 3 PASS`, 0 Truncations)

| Check | Shaders | Scope Proven Safe | Wall Time (ms) |
| :--- | :--- | :--- | ---: |
| `v07_bounds_dequant_sb8_all4` | `v07_dequant_{q8_0,q4_0,iq4_xs,q6_k}_sb8` | `sh_kvals[16]` + `128` active SSBO stores & inputs `0` OOB for all `lid < 64` | `2,970.8` |
| `v07_bounds_iq4_xs_sb2_sh_kvals2` | `v07_dmmv_iq4_xs_sb2_f32_sg` | `sh_kvals2[256]` across `nc in {1, 5}`: `52` WG accesses `0` OOB for all `lid < 128` | `18,553.8` |
| `v07_bounds_fwht_shmem` | `v07_fwht_shmem_f32`, `v07_fwht_mul_shmem_f16` | `N in {64, 2048}`, `USE_VEC4 in {0, 1}`, symbolic `1 <= n_rows <= 4`: `640` WG accesses & boundary stores `0` OOB | `4,149.0` |

## 3. Genuine Subgroup Portability Across `{16, 32, 64}` (`12 / 12 PASS`)

Every `v0.7` kernel proved unique writer, zero out-of-bounds mask/load hazards, and full `K` coverage across ALL three subgroup sizes (`16, 32, 64`), with `v07_dmmv_q1_0_pc_sg` and `v07_dmmv_id_q1_0_pc_sg` graduating from `HOST-GUARDED` in `v0.6` (`origin/main`) to native `SG in {16, 32, 64}` portability in `v0.7`:

- `v07_subgroup_v07_dmmv_q1_0_pc_sg` (`12,867.1 ms`), `v07_subgroup_v07_dmmv_id_q1_0_pc_sg` (`2,735.7 ms`), `v07_subgroup_quantize_q1_0_planes` (`265.6 ms`)
- `v07_subgroup_v07_fwht_f32` (`807.9 ms`), `v07_subgroup_v07_fwht_mul_f16` (`1,219.8 ms`)
- `v07_subgroup_v07_dmmv_q8_0_sb8_f32_sg_nc1` (`2,746.3 ms`), `v07_subgroup_v07_dmmv_q4_0_sb8_f32_sg_nc1` (`3,213.0 ms`), `v07_subgroup_v07_dmmv_iq4_xs_sb2_f32_sg_nc1` (`8,445.1 ms`)
- `v07_subgroup_v07_dmmv_q6_k_sb8_f32_sg_nc1` (`2,651.8 ms`), `v07_subgroup_v07_dmmv_q6_k_sb8_f32_sg_nc2` (`4,877.5 ms`)
- `v07_subgroup_v07_dmmv_q2_k_f32_sg_nc2` (`4,909.2 ms`), `v07_subgroup_v07_dmmv_q3_k_f32_sg_nc2` (`4,359.8 ms`)

## 4. Compositional Binary16 Numeric Safety Ceilings (`19 / 19 PASS`)

- `v07_numeric_zero_nan_v2half`: **192 / 192** compiled `v2half` bitcast lanes across 8 `v0.7` specializations produce zero `NaN`/`Inf` (`921.0 ms`).
- Exact 1-step compositional binary16 DAG ceilings (`|b| <= ceiling` UNSAT across all live nodes, `next_fp16` SAT overflow witness):

| Shader Specialization | Safe `|b|` Ceiling | Overflow Witness (`next_fp16`) | Live Nodes / Pure-W | Peak Intermediate |
| :--- | ---: | ---: | ---: | ---: |
| `q4_0_sb8` (`nc=1,2,5` & `k8 nc=2`) | `32,752` | `32,768` | `32 / 64 / 160 / 16` | `65,504` |
| `q8_0_sb8` (`nc=1,2` & `k8 nc=2`) | `16,376` | `16,384` | `16 / 32 / 16` | `65,504` |
| `q8_0_sb8` (`nc=5`) | `32,752` | `32,768` | `80` (`16` pure-w) | `65,504` |
| `iq4_xs_sb2` (`nc=1,3,5`) | `2,062` | `2,064` | `32 / 96 / 160` (`0` pure-w) | `65,440` |
| `q6_k_sb8` (`nc=1,2,5`) | `1,023.5` | `1,024` | `32 / 32 / 80` | `65,504` |
| `q2_k` (`nc=1` baseline) | `2,910` | `2,912` | `52` (`32` pure-w) | `65,472` |
| **`q2_k_phased` (`nc=2`, 2x headroom)** | **`5,820`** | **`5,824`** | `72` (`48` pure-w) | `65,472` |
| `q3_k` (`nc=1` baseline) | `2,047` | `2,048` | `30` (`24` pure-w) | `65,504` |
| **`q3_k_phased` (`nc=2`, 2x headroom)** | **`4,094`** | **`4,096`** | `40` (`40` pure-w) | `65,504` |
