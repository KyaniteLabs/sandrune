"""Sandrune-Evolve: GF(2) linear memory-layout & constrained MAP-Elites auto-kernel engine."""

from .device_profiles import (
    DEVICE_PROFILES,
    DeviceProfile,
    OccupancyEstimate,
    compute_occupancy,
    get_device_profile,
)
from .gf2_layout import (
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
from .kernel_space import (
    KernelGenome,
    baseline_genome,
    crossover,
    is_falsified_on_device,
    mutate,
    sample_random_genome,
)

__all__ = [
    "DEVICE_PROFILES",
    "DeviceProfile",
    "OccupancyEstimate",
    "compute_occupancy",
    "get_device_profile",
    "CuTeSwizzle",
    "GeneralShearGF2",
    "GF2Matrix",
    "TileFragSwizzleGF2",
    "WarpLanePermGF2",
    "enumerate_gf2_candidates",
    "simulate_coalesced_uvec4",
    "simulate_shmem_bank_conflicts",
    "verify_layout_bijection_and_bounds",
    "KernelGenome",
    "baseline_genome",
    "crossover",
    "is_falsified_on_device",
    "mutate",
    "sample_random_genome",
]
