"""Unit & property tests for Sandrune-Evolve GF(2) layout engine & Constrained MAP-Elites."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tools.sandrune.evolve.device_profiles import (
    DEVICE_PROFILES,
    compute_occupancy,
    get_device_profile,
)
from tools.sandrune.evolve.gf2_layout import (
    CuTeSwizzle,
    GeneralShearGF2,
    GF2Matrix,
    TileFragSwizzleGF2,
    WarpLanePermGF2,
    enumerate_gf2_candidates,
    simulate_coalesced_uvec4,
    simulate_shmem_bank_conflicts,
    verify_layout_bijection_and_bounds,
)
from tools.sandrune.evolve.glsl_emitter import emit_and_compile
from tools.sandrune.evolve.hardware_eval import (
    REMOTE_HOST,
    _vk_env_and_device_args,
    assert_safe_target,
    estimate_vram_mib,
)
from tools.sandrune.evolve.kernel_space import (
    KernelGenome,
    baseline_genome,
    crossover,
    is_falsified_on_device,
    mutate,
)
from tools.sandrune.evolve.map_elites import (
    ArchiveEntry,
    ConstrainedMapElitesArchive,
    regime_key,
)
from tools.sandrune.evolve.static_prefilter import (
    compute_exact_shmem_bytes,
    static_prefilter,
)


class TestGF2Layout(unittest.TestCase):
    def test_cute_swizzle_bijection_and_involution(self) -> None:
        swz = CuTeSwizzle(3, 1, 2, 5, 5)
        mat = swz.to_matrix()
        self.assertTrue(mat.is_invertible())
        self.assertEqual(mat.inverse().rows, mat.rows)
        seen = set()
        for r in range(32):
            for c in range(32):
                r1, c1 = swz.apply_rc(r, c)
                r2, c2 = swz.apply_rc(r1, c1)
                self.assertEqual((r2, c2), (r, c))
                seen.add((r1, c1))
        self.assertEqual(len(seen), 1024)
        self.assertTrue(verify_layout_bijection_and_bounds(swz, use_z3=False).passed)

    def test_general_shear_and_bank_conflict_elimination(self) -> None:
        shear = GeneralShearGF2(row_bits=5, col_bits=5, col_shear_masks=(1, 2, 4, 8, 16))
        mat = shear.to_matrix()
        self.assertTrue(mat.is_invertible())
        inv = mat.inverse()
        self.assertTrue(inv.matmul(mat).is_identity())

        tur = get_device_profile("nvidia_turing")
        lin = CuTeSwizzle(0, 0, 0, 5, 5)
        swz5 = CuTeSwizzle(5, 0, 0, 5, 5)
        rep_lin = simulate_shmem_bank_conflicts(lin, tur, 32, 32, 32, 4, vec_elems=1)
        rep_swz = simulate_shmem_bank_conflicts(swz5, tur, 32, 32, 32, 4, vec_elems=1)
        self.assertGreater(rep_lin.read_conflicts, 0)
        self.assertEqual(rep_swz.read_conflicts, 0)
        self.assertEqual(rep_swz.write_conflicts, 0)

        # AGX broadcast TG-SRAM reports zero conflicts even without swizzle
        agx = get_device_profile("apple_agx_m1")
        rep_agx = simulate_shmem_bank_conflicts(lin, agx, 128, 32, 32, 4)
        self.assertEqual(rep_agx.read_conflicts, 0)
        self.assertEqual(rep_agx.write_conflicts, 0)

    def test_warp_lane_perm_and_uvec4_coalescing(self) -> None:
        lp = WarpLanePermGF2.xor_swap_groups(5, 1, 0, 2)
        self.assertTrue(lp.matrix.is_invertible())
        self.assertEqual(len({lp.apply(i) for i in range(32)}), 32)
        coal = simulate_coalesced_uvec4(lp, lanes_per_block=8, block_bytes=144, access_bytes=16, warp_size=32)
        self.assertTrue(coal.uvec4_aligned)
        self.assertIn("^", lp.to_glsl_expr("tid"))

    def test_frag_contiguity_and_enumeration(self) -> None:
        safe = TileFragSwizzleGF2(CuTeSwizzle(1, 3, 4, 7, 5), min_contiguous_elems=8)
        bad = TileFragSwizzleGF2(CuTeSwizzle(2, 0, 2, 7, 5), min_contiguous_elems=8)
        self.assertTrue(safe.is_coopmat_safe())
        self.assertFalse(bad.is_coopmat_safe())

        tur = get_device_profile("nvidia_turing")
        cands = enumerate_gf2_candidates(5, 5, tur, 32, 32, 4, vec_elems=1, min_m_base=0, top_k=5)
        self.assertTrue(len(cands) >= 1)
        self.assertLessEqual(cands[0][1].read_conflicts, rep_lin := simulate_shmem_bank_conflicts(CuTeSwizzle(0, 0, 0, 5, 5), tur, 32, 32, 32, 4, vec_elems=1).read_conflicts)
        _ = rep_lin


class TestDeviceProfilesAndFalsifications(unittest.TestCase):
    def test_turing_and_agx_occupancy_cliffs(self) -> None:
        tur = get_device_profile("nvidia_turing")
        occ_low = compute_occupancy(tur, 128, 64, 2112, 32)
        occ_cliff = compute_occupancy(tur, 128, 66, 2112, 32)
        self.assertGreater(occ_low.occupancy, occ_cliff.occupancy)

        agx = get_device_profile("apple_agx_m1")
        agx_hi = compute_occupancy(agx, 512, 89, 32768, 32)
        agx_cliff = compute_occupancy(agx, 128, 255, 16384, 32)
        self.assertGreater(agx_hi.occupancy, agx_cliff.occupancy)

        cpu = get_device_profile("cpu_avx2_neon")
        cpu_occ = compute_occupancy(cpu, 8, 44, 3072, 8)
        self.assertGreater(cpu_occ.active_warps_per_sm, 0)

    def test_known_falsifications_enforced_per_vendor(self) -> None:
        agx = get_device_profile("apple_agx_m1")
        agx_base = baseline_genome(agx, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
        self.assertIsNone(is_falsified_on_device(agx_base, agx))
        self.assertIsNotNone(is_falsified_on_device(replace(agx_base, quant_type="bf16"), agx))
        self.assertIsNotNone(is_falsified_on_device(replace(agx_base, swizzle_a=CuTeSwizzle(1, 3, 4, 7, 5)), agx))

        # Localization: BF16 128x128 rule on AGX must NOT falsify unrelated NVIDIA Turing f16/q4_K
        tur = get_device_profile("nvidia_turing")
        tur_base = baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
        self.assertIsNone(is_falsified_on_device(tur_base, tur))


class TestPrefilterEmitterArchiveSafety(unittest.TestCase):
    def test_exact_shmem_and_prefilter_invariants(self) -> None:
        tur = get_device_profile("nvidia_turing")
        agx = get_device_profile("apple_agx_m1")

        # Exact shmem matches observed hardware executable properties on Turing & AGX
        g_t_l = baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
        self.assertEqual(compute_exact_shmem_bytes(g_t_l, tur), 18944)
        g_t_n32 = baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 32, 14336)
        self.assertEqual(compute_exact_shmem_bytes(g_t_n32, tur), 5120)
        g_agx = baseline_genome(agx, "mul_mm_cm1", "q4_K", 4096, 512, 14336)
        self.assertEqual(compute_exact_shmem_bytes(g_agx, agx), 32768)

        # Fragment contiguity violation rejected cleanly before compilation
        bad_swz = replace(g_t_l, swizzle_a=CuTeSwizzle(1, 0, 4, 7, 5), origin="bad_frag")
        ver = static_prefilter(bad_swz, tur, compile_spirv=False)
        self.assertFalse(ver.passed)
        self.assertEqual(ver.stage_failed, "stage1_invariants")

    def test_glsl_emitter_ascii_and_roundtrip_mutation(self) -> None:
        import random

        rng = random.Random(7)
        tur = get_device_profile("nvidia_turing")
        g1 = baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        g2 = mutate(g1, rng, tur, n_cols=1)
        g3 = crossover(g1, g2, rng, tur)
        d = g3.to_dict()
        g3_rt = KernelGenome.from_dict(d)
        self.assertEqual(g3.genome_id(), g3_rt.genome_id())

        with tempfile.TemporaryDirectory() as td:
            em = emit_and_compile(replace(g1, k_unroll=2, use_hoist=1, block_size=64, num_rows=6), tur, out_dir=Path(td))
            self.assertTrue(em.spirv_valid, em.validation_msg)
            self.assertIsNotNone(em.stats)
            txt = em.glsl_path.read_text(encoding="utf-8")
            self.assertTrue(all(ord(c) < 128 for c in txt))

    def test_archive_dominance_and_serialization(self) -> None:
        tur = get_device_profile("nvidia_turing")
        g = baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        rk = regime_key("nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        arch = ConstrainedMapElitesArchive()

        e_stat = ArchiveEntry(g, True, "static", 150.0, 0.0, 0.0, 44, 0, 0, 0.0, 1.0, (3, 0, 2), 150.0)
        e_infeas = ArchiveEntry(g, False, "hardware", -1e6, 500.0, 100.0, 66, 0, 0, 1.0, 0.5, (3, 0, 2), 150.0)
        e_hw = ArchiveEntry(g, True, "hardware", 420.0, 280.0, 420.0, 44, 0, 0, 1e-12, 1.0, (3, 0, 2), 150.0)

        self.assertTrue(arch.insert(rk, e_stat))
        self.assertTrue(arch.insert(rk, e_infeas))  # hardware entry replaces static initially
        self.assertTrue(arch.insert(rk, e_hw))      # feasible hardware dominates infeasible hardware
        self.assertEqual(arch.best_entry(rk).fitness, 420.0)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "arch.json"
            arch.save(p)
            loaded = ConstrainedMapElitesArchive.load(p)
            self.assertEqual(loaded.best_entry(rk).genome.genome_id(), g.genome_id())

    def test_fleet_safety_vram_and_icd_isolation(self) -> None:
        for bad in ("blocked-host", "localhost", "127.0.0.1", ""):
            with self.assertRaises(RuntimeError):
                assert_safe_target(bad, 1)
        assert_safe_target(REMOTE_HOST, 1)
        self.assertLess(estimate_vram_mib("mul_mm_cm1", "q4_K", 4096, 512, 14336), 150.0)
        self.assertLess(estimate_vram_mib("mul_mat_vecq", "q8_0", 4096, 1, 14336), 150.0)
        self.assertGreater(estimate_vram_mib("mul_mm_cm1", "f16", 4096, 512, 14336), 150.0)
        env, dev_args = _vk_env_and_device_args(1)
        self.assertIn("nvidia_icd.json", env)
        self.assertEqual(dev_args, ["--device-match", "NVIDIA"])
        self.assertEqual(len(DEVICE_PROFILES), 7)

    def test_crossover_resets_mismatched_swizzle_and_bounds(self) -> None:
        import random

        tur = get_device_profile("nvidia_turing")
        pa = replace(
            baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336),
            bm=32,
            bn=32,
            bk=64,
            wm=16,
            wn=16,
            block_size=128,
            swizzle_a=CuTeSwizzle(1, 4, 4, 5, 5),
            swizzle_b=None,
        )
        pb = replace(
            pa,
            bk=32,
            swizzle_a=None,
        )
        rng = random.Random(1)
        for _ in range(10):
            child = crossover(pa, pb, rng, tur)
            if child.bk == 32 and child.swizzle_a is not None:
                self.assertLessEqual(1 << (child.swizzle_a.m_base + child.swizzle_a.b_bits), child.bk // 2)
        ver_bad = static_prefilter(replace(pa, bk=32), tur, compile_spirv=False)
        self.assertFalse(ver_bad.passed)
        self.assertEqual(ver_bad.stage_failed, "stage1_invariants")

    def test_static_prefilter_agx_non_aliased_and_b_swizzle(self) -> None:
        agx = get_device_profile("apple_agx_m1")
        g_agx = baseline_genome(agx, "mul_mm_cm1", "q8_0", 4096, 512, 14336)
        g_no_alias = replace(g_agx, stage_alias_buf_a=0)
        self.assertEqual(compute_exact_shmem_bytes(g_no_alias, agx), 34816)
        ver = static_prefilter(g_no_alias, agx, compile_spirv=False)
        self.assertFalse(ver.passed)
        self.assertEqual(ver.stage_failed, "stage2_shmem")

        g_b_swz = replace(g_agx, swizzle_b=CuTeSwizzle(2, 3, 2, 6, 6))
        ver_b = static_prefilter(g_b_swz, agx, compile_spirv=False)
        self.assertFalse(ver_b.passed)
        self.assertEqual(ver_b.stage_failed, "stage1_invariants")

        # Turing >255 VGPR detection is NOT clamped to 255
        tur = get_device_profile("nvidia_turing")
        g_t_huge = replace(
            baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 512, 14336),
            block_size=32, bm=128, bn=128, wm=128, wn=128, f16acc=0, stage_alias_buf_a=0,
        )
        ver_t = static_prefilter(g_t_huge, tur, compile_spirv=False, require_zero_spills=True)
        self.assertFalse(ver_t.passed)
        self.assertEqual(ver_t.stage_failed, "stage4_spills")
        self.assertGreater(ver_t.est_vgprs, 255)
        self.assertGreater(ver_t.est_spills, 0)

    def test_warp_lane_perm_gf2_glsl_equivalence(self) -> None:
        perm = WarpLanePermGF2(lane_bits=2, matrix=GF2Matrix(2, (2, 1)))
        expr = perm.to_glsl_expr("tid")
        for tid in range(4):
            expected = perm.apply(tid)
            # Evaluate GLSL bitwise expression directly in Python
            actual = eval(expr.replace("u", ""), {"tid": tid})
            self.assertEqual(actual, expected)
        self.assertEqual([perm.apply(t) for t in range(4)], [0, 2, 1, 3])

    def test_export_patch_multisg_and_strict_gates(self) -> None:
        from tools.sandrune.evolve.export_patch import (
            export_turing_patch,
            select_turing_winner,
        )

        tur = get_device_profile("nvidia_turing")
        arch = ConstrainedMapElitesArchive()

        def add_win(op: str, quant: str, m: int, n: int, k: int, win_g: KernelGenome, spd: float) -> None:
            rk = regime_key("nvidia_turing", op, quant, m, n, k)
            arch.insert(rk, ArchiveEntry(win_g, True, "hardware", 900.0, 200.0, 900.0, 48, 0, 0, 1e-9, 0.8, (1, 0, 1), 900.0))
            arch.abba_receipts[rk] = {
                "map_elites_best": {"genome": win_g.to_dict(), "gflops": 900.0},
                "map_elites_abba": {
                    "ok": True,
                    "a_parity_ok": True,
                    "b_parity_ok": True,
                    "ab_parity_ok": True,
                    "speedup_pct": spd,
                    "ci95_low_pct": spd - 1.0,
                    "ci95_high_pct": spd + 1.0,
                },
                "random_search_control": {
                    "completed": True,
                    "abba_vs_baseline": {"speedup_pct": 1.0},
                },
            }

        base_q8 = baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        win_q8 = replace(base_q8, block_size=128, num_rows=4, reduction="hybrid", k_unroll=1, use_hoist=0)
        base_q4k_n1 = baseline_genome(tur, "mul_mat_vecq", "q4_K", 4096, 1, 14336)
        win_q4k_n1 = replace(base_q4k_n1, block_size=128, num_rows=4, reduction="hybrid", k_unroll=1, use_hoist=0)
        base_q4k_n4 = baseline_genome(tur, "mul_mat_vecq", "q4_K", 4096, 4, 14336)
        win_q4k_n4 = replace(base_q4k_n4, block_size=64, num_rows=4, reduction="subgroup_no_shmem", k_unroll=2, use_hoist=1)

        add_win("mul_mat_vecq", "q8_0", 4096, 1, 14336, win_q8, 16.0)
        add_win("mul_mat_vecq", "q4_K", 4096, 1, 14336, win_q4k_n1, 6.5)
        add_win("mul_mat_vecq", "q4_K", 4096, 4, 14336, win_q4k_n4, 31.1)

        # Verify strict gates reject ab_parity_ok=False and incomplete random search
        rk_q8 = regime_key("nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        arch.abba_receipts[rk_q8]["map_elites_abba"]["ab_parity_ok"] = False
        self.assertIsNone(select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))
        arch.abba_receipts[rk_q8]["map_elites_abba"]["ab_parity_ok"] = True
        arch.abba_receipts[rk_q8]["random_search_control"]["completed"] = False
        self.assertIsNone(select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))
        arch.abba_receipts[rk_q8]["random_search_control"]["completed"] = True

        with tempfile.TemporaryDirectory() as td:
            arch_p = Path(td) / "mock_arch.json"
            patch_p = Path(td) / "mock.patch"
            arch.save(arch_p)
            out = export_turing_patch(archive_path=arch_p, out_patch=patch_p)
            ptxt = out.read_text(encoding="utf-8")
            self.assertIn("vk_device_architecture::NVIDIA_TURING", ptxt)
            self.assertIn("mmvq_spec[0] = 64u", ptxt)
            self.assertIn("MMVQ_K_UNROLL", ptxt)
            self.assertIn("MMVQ_ALLOW_HOIST", ptxt)
            self.assertIn("GGML_TYPE_Q8_0", ptxt)
            self.assertIn("GGML_TYPE_Q4_K", ptxt)
            self.assertIn("gl_SubgroupInvocationID", ptxt)
            self.assertIn("+    if (b_type == GGML_TYPE_Q8_1 && !ggml_vk_agx_tuning_disabled() &&", ptxt)
            self.assertIn("+        dmmv_wg = DMMV_WG_SIZE_SUBGROUP;", ptxt)
            self.assertGreater(ptxt.index("dmmv_wg = DMMV_WG_SIZE_LARGE;"), 0)
            self.assertGreater(
                ptxt.index("+        dmmv_wg = DMMV_WG_SIZE_SUBGROUP;"),
                ptxt.index("dmmv_wg = DMMV_WG_SIZE_LARGE;"),
            )

    def test_export_patch_rejects_e2e_falsified_surrogate(self) -> None:
        from tools.sandrune.evolve.export_patch import (
            record_e2e_kill_gate_feedback,
            select_turing_winner,
        )

        tur = get_device_profile("nvidia_turing")
        arch = ConstrainedMapElitesArchive()
        base_q8 = baseline_genome(tur, "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        win_q8 = replace(base_q8, block_size=64, num_rows=2, reduction="subgroup_no_shmem", k_unroll=1, use_hoist=0)
        rk = regime_key("nvidia_turing", "mul_mat_vecq", "q8_0", 4096, 1, 14336)
        arch.insert(rk, ArchiveEntry(win_q8, True, "hardware", 475.1, 200.0, 475.1, 31, 0, 0, 1e-9, 1.0, (3, 0, 2), 475.1))
        arch.abba_receipts[rk] = {
            "map_elites_best": {"genome": win_q8.to_dict(), "gflops": 475.1},
            "map_elites_abba": {
                "ok": True,
                "a_parity_ok": True,
                "b_parity_ok": True,
                "ab_parity_ok": True,
                "speedup_pct": 17.98,
            },
            "random_search_control": {
                "completed": True,
                "abba_vs_baseline": {"speedup_pct": 10.95},
            },
        }
        self.assertIsNotNone(select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))

        # Recording E2E Kill-Gate failure for win_q8 blocks promotion
        updated = record_e2e_kill_gate_feedback(
            arch,
            [{
                "regime": rk,
                "genome_id": win_q8.genome_id(),
                "passed": False,
                "e2e_abba_speedup_pct": -3.42,
                "stock_us": 250.16,
                "patched_us": 259.02,
                "reason": "E2E test-backend-ops KHR_coopmat speedup -3.42% < 5.0% Kill Gate",
            }],
        )
        self.assertEqual(updated, 1)
        self.assertIsNone(select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))

        # Older E2E rejection with a different genome_id must NOT block a newly evolved winner
        arch.abba_receipts[rk]["e2e_kill_gate"]["genome_id"] = "0000000000000000"
        self.assertIsNotNone(select_turing_winner(arch, "mul_mat_vecq", "q8_0", 4096, 1, 14336))

    def test_exported_production_genome_identity(self) -> None:
        from tools.sandrune.evolve.export_patch import exported_production_genome

        tur = get_device_profile("nvidia_turing")
        g = replace(
            baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 32, 14336),
            block_size=512, bm=128, bn=32, bk=64, wm=16, wn=16, wmiter=2,
            shmem_pad=8, k_loop_unroll=0, load_unroll=1, origin="mutated",
        )
        self.assertEqual(g.genome_id(), "67cc2224d9b56614")
        g_exp = exported_production_genome(g)
        self.assertEqual(g_exp.genome_id(), "876062c2f8f6e689")
        self.assertEqual(g_exp.shmem_pad, 4)
        self.assertEqual(g_exp.k_loop_unroll, 1)
        self.assertEqual((g_exp.bm, g_exp.bn, g_exp.bk, g_exp.wm, g_exp.wn), (128, 32, 64, 16, 16))

    def test_collect_archive_gf2_specs_includes_controls(self) -> None:
        from tools.sandrune.evolve.cli import _collect_archive_gf2_specs

        tur = get_device_profile("nvidia_turing")
        arch = ConstrainedMapElitesArchive()
        rnd_g = replace(
            baseline_genome(tur, "mul_mm_cm1", "q4_K", 4096, 32, 14336),
            bm=64, bn=32, bk=32, wm=32, wn=16, swizzle_a=CuTeSwizzle(1, 3, 4, 6, 4), origin="random",
        )
        rk = regime_key("nvidia_turing", "mul_mm_cm1", "q4_K", 4096, 32, 14336)
        arch.abba_receipts[rk] = {
            "random_search_control": {"best_genome": rnd_g.to_dict()},
        }
        specs = _collect_archive_gf2_specs(arch)
        names = [s["name"] for s in specs]
        self.assertTrue(any("rnd_mul_mm_cm1_swz_a_1_3_4_64x32" in nm for nm in names))

    def test_kill_gate_vram_telemetry_fail_closed(self) -> None:
        from tools.sandrune.evolve.verify_kill_gate import (
            _parse_vram_telemetry,
            _suite_vram_ok,
        )

        # Missing monitor output or 0 samples MUST fail closed
        self.assertEqual(_parse_vram_telemetry("414/414 tests passed", 5427), (0, 0, -1))
        self.assertEqual(_parse_vram_telemetry("__VRAM_SAMPLES__=0\n__VRAM_PEAK_MIB__=5427", 5427), (0, 0, -1))
        self.assertFalse(_suite_vram_ok({"vram_samples": 0, "vram_peak_mib": 5427, "vram_peak_delta_mib": 0}))
        self.assertFalse(_suite_vram_ok({"vram_samples": 10, "vram_peak_mib": 0, "vram_peak_delta_mib": -1}))

        # Valid live sample peak < 150 MiB passes
        s, pk, d = _parse_vram_telemetry("__VRAM_SAMPLES__=42\n__VRAM_PEAK_MIB__=5519", 5427)
        self.assertEqual((s, pk, d), (42, 5519, 92))
        self.assertTrue(_suite_vram_ok({"vram_samples": s, "vram_peak_mib": pk, "vram_peak_delta_mib": d}))

        # Peak delta >= 150 MiB fails closed
        s2, pk2, d2 = _parse_vram_telemetry("__VRAM_SAMPLES__=42\n__VRAM_PEAK_MIB__=5577", 5427)
        self.assertEqual((s2, pk2, d2), (42, 5577, 150))
        self.assertFalse(_suite_vram_ok({"vram_samples": s2, "vram_peak_mib": pk2, "vram_peak_delta_mib": d2}))

    def test_intel_uhd_gen9_scalar_baseline_prefilter_and_safety(self) -> None:
        from tools.sandrune.evolve.glsl_emitter import mul_mm_b_type
        from tools.sandrune.evolve.hardware_eval import _ps_conflict_filter

        intel = get_device_profile("intel_uhd_gen9")
        self.assertEqual(intel.warp_size, 32)
        self.assertEqual(intel.max_regs_per_thread, 128)

        # Stock Intel Gen9 baselines match exact Vulkan0 shmem (4352 B and 8704 B) and flag spill risk (>128 GRFs)
        g_s = baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 32, 4096)
        g_m = baseline_genome(intel, "mul_mm_scalar", "q4_K", 4096, 64, 4096)
        self.assertEqual(compute_exact_shmem_bytes(g_s, intel), 4352)
        self.assertEqual(compute_exact_shmem_bytes(g_m, intel), 8704)
        self.assertEqual(mul_mm_b_type(g_m, intel), "f32")

        vs = static_prefilter(g_s, intel, 4096, 32, 4096, compile_spirv=False, require_zero_spills=True)
        vm = static_prefilter(g_m, intel, 4096, 64, 4096, compile_spirv=False, require_zero_spills=True)
        self.assertFalse(vs.passed)
        self.assertFalse(vm.passed)
        self.assertEqual(vs.stage_failed, "stage4_spills")
        self.assertEqual(vm.stage_failed, "stage4_spills")

        # Lowered zero-spill 8-warp 64x64 candidate passes prefilter, glslc, and spirv-val cleanly
        low_reg = KernelGenome(
            op="mul_mm_scalar", quant_type="q4_K", device_profile="intel_uhd_gen9",
            block_size=256, warp_size=32, bm=64, bn=64, bk=32,
            wm=16, wn=32, wmiter=1, tm=4, tn=2, tk=1,
            shmem_pad=0, b_row_major=0, stage_alias_buf_a=0,
            f16acc=1, aligned=1, k_loop_unroll=1, load_unroll=1,
            swizzle_a=CuTeSwizzle(3, 0, 1, 6, 4), swizzle_b=CuTeSwizzle(3, 0, 1, 6, 4),
        )
        v_ok = static_prefilter(low_reg, intel, 4096, 64, 4096, compile_spirv=True, require_zero_spills=True)
        self.assertTrue(v_ok.passed, v_ok.reason)
        self.assertIsNotNone(v_ok.emitted)
        assert v_ok.emitted is not None
        self.assertTrue(v_ok.emitted.spirv_valid, v_ok.emitted.validation_msg)
        self.assertLessEqual(v_ok.est_vgprs, 128)

        # Also validate f16 scalar swizzle emission + spirv-val
        low_f16 = replace(low_reg, quant_type="f16")
        v_f16 = static_prefilter(low_f16, intel, 4096, 64, 4096, compile_spirv=True, require_zero_spills=True)
        self.assertTrue(v_f16.passed, v_f16.reason)

        # Bad scalar TM (odd) or bad f16 BK=64 rejected at Stage 1
        bad_tm = replace(low_reg, tm=3)
        self.assertEqual(static_prefilter(bad_tm, intel, compile_spirv=False).stage_failed, "stage1_invariants")
        bad_bk = replace(low_f16, bk=64)
        self.assertEqual(static_prefilter(bad_bk, intel, compile_spirv=False).stage_failed, "stage1_invariants")

        # Symmetric conflict filter + isolated Vulkan0 ICD env
        self.assertIn("Vulkan1", _ps_conflict_filter(0))
        self.assertIn("Vulkan0", _ps_conflict_filter(1))
        env0, args0 = _vk_env_and_device_args(0)
        self.assertIn("intel_icd.json", env0)
        self.assertEqual(args0, ["--device-match", "Intel"])

    def test_intel_uhd_gen9_sg_slm_ai_export_and_anv_prof_parsing(self) -> None:
        import subprocess
        from tools.sandrune.evolve.export_patch import (
            export_intel_gen9_patch,
            exported_production_genome,
            get_verified_intel_gen9_winners,
        )
        from tools.sandrune.evolve.verify_kill_gate import _build_provenance_sha256, _parse_perf_and_prof

        intel = get_device_profile("intel_uhd_gen9")

        # 2D subgroup SLM AI ranks balanced 16x64 / 32x16 above skinny 64x8 and 8x64
        bal = KernelGenome(
            op="mul_mm_scalar", quant_type="q4_K", device_profile="intel_uhd_gen9",
            block_size=256, warp_size=32, bm=128, bn=64, bk=64,
            wm=16, wn=64, wmiter=1, tm=4, tn=4, tk=1,
            shmem_pad=1, b_row_major=0, stage_alias_buf_a=0,
            f16acc=1, aligned=1, k_loop_unroll=0, load_unroll=1,
        )
        skinny_m = replace(bal, warp_size=16, wm=64, wn=8)
        skinny_n = replace(bal, warp_size=16, wm=8, wn=64)
        v_bal = static_prefilter(bal, intel, 4096, 64, 4096, compile_spirv=False)
        v_sm = static_prefilter(skinny_m, intel, 4096, 64, 4096, compile_spirv=False)
        v_sn = static_prefilter(skinny_n, intel, 4096, 64, 4096, compile_spirv=False)
        self.assertTrue(v_bal.passed and v_sm.passed and v_sn.passed)
        self.assertGreater(v_bal.static_score, v_sm.static_score)
        self.assertGreater(v_bal.static_score, v_sn.static_score)

        # exported_production_genome strips swizzles and fixes shmem_pad=1, load_unroll=1 while keeping k_loop_unroll
        swz_raw = replace(
            bal,
            shmem_pad=4,
            load_unroll=0,
            k_loop_unroll=0,
            b_row_major=1,
            stage_alias_buf_a=1,
            swizzle_a=CuTeSwizzle(3, 0, 1, 7, 5),
        )
        projected = exported_production_genome(swz_raw)
        self.assertEqual(projected.shmem_pad, 1)
        self.assertEqual(projected.load_unroll, 1)
        self.assertEqual(projected.b_row_major, 0)
        self.assertEqual(projected.stage_alias_buf_a, 0)
        self.assertEqual(projected.k_loop_unroll, 0)
        self.assertIsNone(projected.swizzle_a)
        self.assertIsNone(projected.swizzle_b)

        # Synthetic Intel Gen9 archive exports localized patch with ROLL_SCALAR_K, BK=64->32 clamp, and clean git apply
        arch = ConstrainedMapElitesArchive()
        for slot_q, m, n, k, w_g, spd in [
            ("q4_K", 4096, 64, 4096, bal, 92.85),
            ("q4_K", 4096, 32, 4096, replace(bal, block_size=128, warp_size=16, bm=128, bn=32, bk=32, wm=16, wn=32, tm=4, tn=2), 134.08),
            ("f16", 4096, 64, 4096, replace(bal, quant_type="f16", bk=32), 83.39),
        ]:
            rk = regime_key("intel_uhd_gen9", "mul_mm_scalar", slot_q, m, n, k)
            base_g = baseline_genome(intel, "mul_mm_scalar", slot_q, m, n, k)
            arch.insert(rk, ArchiveEntry(
                genome=w_g, feasible=True, eval_kind="hardware",
                fitness=200.0, median_us=9000.0, gflops=200.0,
                reg_count=100, shmem_bytes=25344, stack_bytes=0, nmse=1e-4, occupancy=0.6,
                bd=(2, 2, 1), static_score=320.0,
            ))
            arch.abba_receipts[rk] = {
                "baseline": {"genome": base_g.to_dict()},
                "map_elites_best": {"genome": w_g.to_dict()},
                "map_elites_abba": {"ok": True, "speedup_pct": spd, "a_parity_ok": True, "b_parity_ok": True, "ab_parity_ok": True},
                "random_search_control": {"completed": True, "abba_vs_baseline": {"speedup_pct": 10.0}},
            }
        self.assertEqual(set(get_verified_intel_gen9_winners(arch).keys()), {"mm_m_q4k", "mm_s_q4k", "mm_m_f16"})
        with tempfile.TemporaryDirectory() as td:
            arch_path = Path(td) / "archive.json"
            arch.save(arch_path)
            out_patch = Path(td) / "intel_test.patch"
            res_patch = export_intel_gen9_patch(archive_path=arch_path, out_patch=out_patch)
            patch_txt = res_patch.read_text(encoding="utf-8")
            intel_guard = "device->vendor_id == VK_VENDOR_ID_INTEL && !device->coopmat_support && !device->integer_dot_product && !ggml_vk_agx_tuning_disabled()"
            self.assertEqual(patch_txt.count(intel_guard), 3)
            self.assertIn("ROLL_SCALAR_K", patch_txt)
            self.assertIn("ggml_vk_agx_bk64_safe(key.type_a)", patch_txt)
            self.assertIn("s_align          = 32;", patch_txt)
            repo_root = Path(__file__).resolve().parents[3]
            chk = subprocess.run(
                ["git", "apply", "--check", str(out_patch)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)

        # Build provenance hash invalidates --skip-build if either the patch OR an included Vulkan shader changes
        with tempfile.TemporaryDirectory() as td:
            fake_repo = Path(td)
            shader_inc = fake_repo / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders" / "mul_mm_funcs.glsl"
            test_ops = fake_repo / "tests" / "test-backend-ops.cpp"
            patch_f = fake_repo / "cand.patch"
            shader_inc.parent.mkdir(parents=True, exist_ok=True)
            test_ops.parent.mkdir(parents=True, exist_ok=True)
            shader_inc.write_text("uint a_idx(uint m) { return m; }\n", encoding="utf-8")
            test_ops.write_text("// test-backend-ops\n", encoding="utf-8")
            patch_f.write_text("diff --git a/x b/x\n", encoding="utf-8")
            p0 = _build_provenance_sha256(patch_f, repo_root=fake_repo)
            shader_inc.write_text("uint a_idx(uint m) { return m ^ 1u; }\n", encoding="utf-8")
            p1 = _build_provenance_sha256(patch_f, repo_root=fake_repo)
            patch_f.write_text("diff --git a/x b/x\n+1\n", encoding="utf-8")
            p2 = _build_provenance_sha256(patch_f, repo_root=fake_repo)
            self.assertNotEqual(p0, p1)
            self.assertNotEqual(p1, p2)

        # Mesa ANV SANDRUNE_PROF parsing extracts registers, shmem, scratch, spill, fill, SIMD width
        sample_log = """
ggml_vulkan: pipeline stats for matmul_quant_f32_f16acc_aligned_1:
  Shader 0:
    Workgroup Memory Size: 25344
    Scratch Memory Size: 2048
    Max live registers: 179
    Spill Count: 75
    Fill Count: 159
    Max dispatch width: 8
  512073.25 us/run - 600800.00 GFLOP/run - 117.30 GFLOPS
"""
        parsed = _parse_perf_and_prof(sample_log)
        self.assertAlmostEqual(parsed["us"], 512073.25, places=2)
        self.assertAlmostEqual(parsed["gflops"], 117.30, places=2)
        self.assertEqual(len(parsed["pipelines"]), 1)
        p0 = parsed["pipelines"][0]
        self.assertEqual(p0["pipeline"], "matmul_quant_f32_f16acc_aligned_1")
        self.assertEqual(p0["reg_count"], 179)
        self.assertEqual(p0["shmem_bytes"], 25344)
        self.assertEqual(p0["stack_bytes"], 2048)
        self.assertEqual(p0["spill_count"], 75)
        self.assertEqual(p0["fill_count"], 159)
        self.assertEqual(p0["dispatch_width"], 8)


if __name__ == "__main__":
    unittest.main()
