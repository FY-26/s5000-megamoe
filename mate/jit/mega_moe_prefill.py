from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Mapping

from . import env as jit_env
from .core import JitSpec, gen_jit_spec
from .mega_moe_common import (
    MEGA_MOE_EXTRA_CFLAGS,
    MEGA_MOE_EXTRA_MUSA_CFLAGS,
    MEGA_MOE_LAYOUT_REVISION,
    _align,
    _extra_include_paths,
    _generated_source_path,
    _render_source,
    _normalize_activation,
)


PREFILL_BLOCK_M = 256
PREFILL_BLOCK_N = 256
PREFILL_BLOCK_K = 128
PREFILL_STAGE1_NUM_STAGES = 2
PREFILL_STAGE1_NUM_THREADS = 5 * 128
PREFILL_STAGE2_NUM_THREADS = 5 * 128
PREFILL_STAGE3_NUM_THREADS = 640


def _build_spec(
    kernel_name: str, template: str, render_config: dict[str, object]
) -> JitSpec:
    # Keep the spec declaration local for static test dependency discovery.
    template_dir = jit_env.MATE_TEMPLATE_DIR / "mega_moe"
    source_file = _generated_source_path(kernel_name)
    source = _render_source(kernel_name, template_dir / template, render_config)
    return gen_jit_spec(
        name=kernel_name,
        sources=[source_file],
        generated_sources={source_file: source},
        extra_cflags=list(MEGA_MOE_EXTRA_CFLAGS),
        extra_cuda_cflags=[
            "-mtgpu-load-cluster-mutation=0"
            if render_config.get("fused") and flag == "-mtgpu-load-cluster-mutation=1"
            else flag
            for flag in MEGA_MOE_EXTRA_MUSA_CFLAGS
        ]
        + (["-DMATE_MEGA_MOE_FUSED_BUILD"] if render_config.get("fused") else []),
        extra_include_paths=_extra_include_paths(),
    )


@dataclass(frozen=True)
class PrefillMegaMoEKernelConfig:
    num_ranks: int
    num_experts: int
    num_max_tokens_per_rank: int
    num_topk: int
    hidden: int
    intermediate_hidden: int
    num_mps: int
    fast_math: bool = True
    num_max_pool_tokens: int = 0
    # Routed L1 activation ring capacity. 0 keeps the worst-case pool.
    num_l1_ring_tokens: int = 0
    cc: int = 31


def _validate_config(config: PrefillMegaMoEKernelConfig) -> None:
    if config.cc != 31:
        raise ValueError(
            f"MegaMoE prefill currently supports MP31 only, got MP{config.cc}"
        )
    if config.num_ranks <= 0 or config.num_ranks > 8:
        raise ValueError("num_ranks must be in [1, 8]")
    if config.num_experts <= 0 or config.num_experts % config.num_ranks != 0:
        raise ValueError("num_experts must be positive and divisible by num_ranks")
    if config.num_experts // config.num_ranks > 1024:
        raise ValueError("prefill route metadata supports at most 1024 local experts")
    if (
        config.num_max_tokens_per_rank <= 0
        or config.num_max_tokens_per_rank % PREFILL_BLOCK_M != 0
        or config.num_max_tokens_per_rank > 65536
    ):
        raise ValueError(
            "num_max_tokens_per_rank must be 256-aligned and no larger than 65536"
        )
    if config.num_topk <= 0 or config.num_topk > 32:
        raise ValueError("production prefill supports num_topk in [1, 32]")
    if config.num_topk > config.num_experts:
        raise ValueError("num_topk must not exceed num_experts")
    if config.hidden <= 0 or config.hidden % PREFILL_BLOCK_N != 0:
        raise ValueError("hidden must be positive and divisible by 256")
    if (
        config.intermediate_hidden <= 0
        or config.intermediate_hidden % PREFILL_BLOCK_N != 0
        or config.intermediate_hidden > 8192
    ):
        raise ValueError(
            "intermediate_hidden must be 256-aligned and no larger than 8192"
        )
    if config.num_mps <= 0:
        raise ValueError("num_mps must be positive")
    worst_case_pool_tokens = _worst_case_num_max_pool_tokens(config)
    if config.num_max_pool_tokens != 0 and (
        config.num_max_pool_tokens <= 0
        or config.num_max_pool_tokens % PREFILL_BLOCK_M != 0
        or config.num_max_pool_tokens > worst_case_pool_tokens
    ):
        raise ValueError(
            "num_max_pool_tokens must be zero or a 256-aligned value no larger "
            "than the worst-case pool"
        )
    if config.num_l1_ring_tokens != 0:
        ring_tokens = config.num_l1_ring_tokens
        pool_tokens = _num_max_pool_tokens(config)
        if ring_tokens % PREFILL_BLOCK_M != 0 or ring_tokens > pool_tokens:
            raise ValueError(
                "num_l1_ring_tokens must be zero or a 256-aligned value no "
                "larger than the prefill pool capacity"
            )
        ring_blocks = ring_tokens // PREFILL_BLOCK_M
        if ring_blocks & (ring_blocks - 1):
            raise ValueError("num_l1_ring_tokens must use a power-of-two block count")


def _normalize_config(
    config: Mapping[str, Any] | PrefillMegaMoEKernelConfig,
) -> PrefillMegaMoEKernelConfig:
    if isinstance(config, PrefillMegaMoEKernelConfig):
        result = config
    else:
        result = PrefillMegaMoEKernelConfig(
            num_ranks=int(config["num_ranks"]),
            num_experts=int(config["num_experts"]),
            num_max_tokens_per_rank=int(config["num_max_tokens_per_rank"]),
            num_topk=int(config["num_topk"]),
            hidden=int(config["hidden"]),
            intermediate_hidden=int(config["intermediate_hidden"]),
            num_mps=int(config["num_mps"]),
            fast_math=bool(config.get("fast_math", True)),
            num_max_pool_tokens=int(config.get("num_max_pool_tokens", 0)),
            num_l1_ring_tokens=int(config.get("num_l1_ring_tokens", 0)),
            cc=int(config.get("cc", 31)),
        )
    _validate_config(result)
    return result


def _worst_case_num_max_pool_tokens(config: PrefillMegaMoEKernelConfig) -> int:
    experts_per_rank = config.num_experts // config.num_ranks
    max_routes = (
        config.num_ranks
        * config.num_max_tokens_per_rank
        * min(config.num_topk, experts_per_rank)
    )
    return _align(
        max_routes + experts_per_rank * (PREFILL_BLOCK_M - 1),
        PREFILL_BLOCK_M,
    )


def _num_max_pool_tokens(config: PrefillMegaMoEKernelConfig) -> int:
    if config.num_max_pool_tokens > 0:
        return config.num_max_pool_tokens
    return _worst_case_num_max_pool_tokens(config)


def _num_l1_ring_tokens(config: PrefillMegaMoEKernelConfig) -> int:
    if config.num_l1_ring_tokens > 0:
        return config.num_l1_ring_tokens
    return _num_max_pool_tokens(config)


def _num_owner_ctas(config: PrefillMegaMoEKernelConfig) -> int:
    # Per-MP-count production shapes from the CTA-group sweeps. Every other
    # launch uses 4 cooperating CTAs; the kernel static_assert still requires
    # num_mps % owner_ctas == 0, so each entry below must divide its own
    # part's MP count (56 % 10 and 56 % 12 do not, hence the 56-MP block).
    # 60-MP, worker35091: direct SiTU activation re-sweep. Optimize E2E for
    # the heavier burst4 epilogue with c20 at 4K and c10 at 8K.
    if config.num_mps == 60 and config.num_max_tokens_per_rank == 4096:
        return 20
    if config.num_mps == 60 and config.num_max_tokens_per_rank == 8192:
        return 10
    # 56-MP,  worker32016: mcu_results/cta56_20260924
    # 4096: c14 wins on every shape swept. 8192: c8 is best on the served
    # DeepSeek-V4-Flash shape and on the repo benchmark shape; c7 only wins on
    # the older wide-H shape, and c14 gives nothing at 8192.
    if config.num_mps == 56 and config.num_max_tokens_per_rank == 4096:
        return 14
    if config.num_mps == 56 and config.num_max_tokens_per_rank == 8192:
        return 8
    return 4


def _kernel_name(prefix: str, config: PrefillMegaMoEKernelConfig) -> str:
    return (
        f"mate_jit_mega_moe_prefill_{prefix}"
        f"_r{config.num_ranks}_e{config.num_experts}"
        f"_mt{config.num_max_tokens_per_rank}_topk{config.num_topk}"
        f"_h{config.hidden}_ih{config.intermediate_hidden}"
        f"_pool{_num_max_pool_tokens(config)}"
        f"_l1ring{_num_l1_ring_tokens(config)}"
        f"_mps{config.num_mps}_fm{int(config.fast_math)}"
        f"_production_v1_layout{MEGA_MOE_LAYOUT_REVISION}"
    )


def _validate_stage1_profile_mode(profile_mode: str, num_l1_ring_tokens: int) -> None:
    if profile_mode not in ("full", "dispatch_only", "compute_only"):
        raise ValueError("invalid Stage 1 profile mode")
    if profile_mode != "full" and num_l1_ring_tokens != 0:
        raise ValueError(
            "Stage 1 dispatch_only/compute_only requires L1 ring mode to be disabled. "
            "Create the symmetric buffer with prefill_l1_ring=False "
            "(num_l1_ring_tokens=0 for direct JIT callers)."
        )


def _stage1_kernel_name(
    config: PrefillMegaMoEKernelConfig,
    activation: str,
    profile_mode: str,
    use_situ_linear: bool,
) -> str:
    return _kernel_name(
        f"mp{config.cc}_stage1_act{activation}_lin{int(use_situ_linear)}_{profile_mode}_v30_"
        f"dual_sync_barrier_c{_num_owner_ctas(config)}w3",
        config,
    )


def _fused_prefill_kernel_name(
    config: PrefillMegaMoEKernelConfig,
    compute_m: int,
    prefetch_next_tile: bool = False,
    preweight_routing: bool = False,
    fixed_num_tokens: int = 0,
    split_gateup_mode: int = 0,
    pipeline_stages: int = 0,
) -> str:
    variant = f"bm{compute_m}" if compute_m < PREFILL_BLOCK_M else "u64"
    if prefetch_next_tile:
        variant += "_prefetch_reuse"
    if preweight_routing:
        variant += "_preweighted"
    if split_gateup_mode:
        variant += {
            1: "_split_epi",
            2: "_split_epi_trace",
            3: "_split_epi_dispatch",
            4: "_split_epi_dispatch_trace",
            5: "_split_epi_dispatch_down",
            6: "_split_epi_dispatch_phases",
            7: "_split_epi_dispatch_down_phases",
            8: "_split_epi_down_short_dispatch",
            9: "_split_epi_down_short_dispatch_phases",
            10: "_split_epi_gateup_first",
            11: "_split_epi_cache_down",
            12: "_split_epi_gateup_first_phases",
            13: "_split_epi_cache_down_phases",
            14: "_split_epi_compact_dispatch",
            15: "_split_epi_compact_dispatch_phases",
            16: "_split_epi_compact_dispatch_ctas7",
            17: "_split_epi_compact_dispatch_ctas14",
            18: "_split_epi_compact_register_swiglu",
            19: "_split_epi_compact_setup_warps4",
            20: "_split_epi_compact_dispatch_ctas7_setup_warps4",
            21: "_compact_c7",
            22: "_compact_c14",
            23: "_split_c7",
            24: "_split_c14",
            25: "_split_early_cleanup",
            26: "_split_vector_down",
            27: "_split_early_cleanup_vector_down",
            28: "_split_octet_scales",
            29: "_split_octet_scales_combine6",
            30: "_split_dispatch_tme",
            31: "_split_async_descriptor",
            32: "_split_burst_scales",
            33: "_split_burst_scales_async",
            34: "_split_tme_burst",
            35: "_split_tme_burst_mask",
            36: "_split_tme_mask",
            37: "_split_tme_one_mailbox",
            38: "_split_tme_ctas7",
            39: "_split_tme_ctas8",
            40: "_split_tme_one_mailbox_ctas8",
            41: "_split_tme_store",
            42: "_split_tme_down_release",
            43: "_split_tme_one_mailbox_store",
            44: "_split_tme_one_mailbox_down_release",
            45: "_split_tme_const_prefix",
            46: "_split_tme_one_mailbox_const_prefix",
            47: "_split_tme_packed_weights",
            48: "_split_tme_packed_weights_cached_a",
            49: "_split_tme_packed_weights_no_prefetch",
            50: "_split_tme_packed_weights_three_stages",
            51: "_split_tme_cached_a",
            52: "_split_tme_stream_weights",
            53: "_split_tme_packed_stream_weights",
            54: "_split_tme_packed_gate_first",
        }[split_gateup_mode]
    if pipeline_stages:
        variant += f"_ab{pipeline_stages}"
    if fixed_num_tokens:
        variant += f"_fixed_m{fixed_num_tokens}"
    return _kernel_name(f"mp{config.cc}_single_kernel_swiglu_gateup_{variant}", config)


def gen_prefill_stage1_spec(
    config: Mapping[str, Any] | PrefillMegaMoEKernelConfig,
    *,
    activation: str = "swiglu",
    profile_mode: str = "full",
    use_situ_linear: bool = False,
    fused: bool = False,
    compute_m: int = PREFILL_BLOCK_M,
    prefetch_next_tile: bool = False,
    preweight_routing: bool = False,
    fixed_num_tokens: int = 0,
    split_gateup_mode: int = 0,
    pipeline_stages: int = 0,
) -> JitSpec:
    kernel_config = _normalize_config(config)
    activation = _normalize_activation(activation)
    use_situ_linear = bool(use_situ_linear and activation == "situ")
    _validate_stage1_profile_mode(profile_mode, kernel_config.num_l1_ring_tokens)
    owner_ctas = {
        16: 7,
        17: 14,
        20: 7,
        21: 7,
        22: 14,
        23: 7,
        24: 14,
        25: 14,
        26: 14,
        27: 14,
        28: 14,
        29: 14,
        30: 14,
        31: 14,
        32: 14,
        33: 14,
        34: 14,
        35: 14,
        36: 14,
        37: 14,
        38: 7,
        39: 8,
        40: 8,
        41: 14,
        42: 14,
        43: 14,
        44: 14,
        45: 14,
        46: 14,
        47: 14,
        48: 14,
        49: 14,
        50: 14,
        51: 14,
        52: 14,
        53: 14,
        54: 14,
    }.get(split_gateup_mode, _num_owner_ctas(kernel_config))
    if kernel_config.num_mps % owner_ctas:
        raise ValueError("the owner CTA group must divide the MP count")
    if compute_m not in (32, 64, PREFILL_BLOCK_M):
        raise ValueError("compute_m must be 32, 64, or 256")
    if not fused and compute_m != PREFILL_BLOCK_M:
        raise ValueError("compute_m below 256 requires the single-kernel prefill path")
    if prefetch_next_tile and (
        not fused
        or compute_m == PREFILL_BLOCK_M
        or min(kernel_config.hidden, kernel_config.intermediate_hidden)
        <= PREFILL_STAGE1_NUM_STAGES * PREFILL_BLOCK_K
    ):
        raise ValueError(
            "cross-tile prefetch requires single-kernel M32 or M64 and at least three K blocks"
        )
    if preweight_routing and not fused:
        raise ValueError("route preweighting requires single-kernel prefill")
    if fixed_num_tokens and (
        not fused
        or activation != "swiglu"
        or not 0 < fixed_num_tokens <= kernel_config.num_max_tokens_per_rank
    ):
        raise ValueError(
            "fixed token count requires single-kernel SwiGLU and must fit the symmetric buffer"
        )
    if not 0 <= split_gateup_mode <= 54:
        raise ValueError("invalid split GateUp mode")
    wide = split_gateup_mode >= 21
    split_epilogue = bool(split_gateup_mode) and split_gateup_mode not in (21, 22)
    if wide and (not fused or compute_m != 64 or activation != "swiglu"):
        raise ValueError("the M64 variants require fused M64 SwiGLU")
    if split_epilogue and (
        not fused
        or compute_m != (64 if wide else 32)
        or prefetch_next_tile
        or activation != "swiglu"
    ):
        raise ValueError(
            "split GateUp requires a fused SwiGLU tile with private epilogue storage"
        )
    pipe_depth = pipeline_stages or PREFILL_STAGE1_NUM_STAGES
    if pipeline_stages:
        allowed_stages = (2, 3) if wide else (2, 3, 4)
        if (split_epilogue and pipe_depth not in allowed_stages) or (
            not split_epilogue and (not wide or pipe_depth != 2)
        ):
            raise ValueError("unsupported A/B pipeline depth")
    dispatch_tme = split_gateup_mode == 30 or split_gateup_mode >= 34
    single_mailbox = split_gateup_mode in (37, 40, 43, 44, 46, 50)
    if dispatch_tme and pipe_depth != 2 and not single_mailbox:
        raise ValueError(
            "dispatch TME scratch requires a two-stage pipeline or a single epilogue mailbox"
        )
    trim_dispatch_scratch = (bool(pipeline_stages) or wide) and not dispatch_tme
    scratch_alignment = 256 if wide else 4096
    if fused:
        kernel_name = _fused_prefill_kernel_name(
            kernel_config,
            compute_m,
            prefetch_next_tile,
            preweight_routing,
            fixed_num_tokens,
            split_gateup_mode,
            pipeline_stages,
        )
    else:
        kernel_name = _stage1_kernel_name(
            kernel_config, activation, profile_mode, use_situ_linear
        )
    pool_tokens = _num_max_pool_tokens(kernel_config)
    l1_ring_tokens = _num_l1_ring_tokens(kernel_config)
    compute_smem_size = _align(
        pipe_depth * (compute_m * PREFILL_BLOCK_K + PREFILL_BLOCK_N * PREFILL_BLOCK_K)
        + (PREFILL_BLOCK_N // 128) * compute_m * 4,
        scratch_alignment,
    )
    dispatch_scratch_size = _align(kernel_config.num_experts * 8, scratch_alignment) + (
        0 if trim_dispatch_scratch else _align(kernel_config.hidden, 4096) * 3
    )
    render_config = {
        **kernel_config.__dict__,
        "func_name": kernel_name,
        "num_experts_per_rank": kernel_config.num_experts // kernel_config.num_ranks,
        "num_max_pool_tokens": pool_tokens,
        "num_padded_sf_pool_tokens": (pool_tokens // PREFILL_BLOCK_M)
        * _align(PREFILL_BLOCK_M, 128),
        "num_l1_ring_tokens": l1_ring_tokens,
        "num_l1_ring_blocks": l1_ring_tokens // PREFILL_BLOCK_M,
        "num_l1_ring_padded_sf_tokens": l1_ring_tokens,
        "num_threads": PREFILL_STAGE1_NUM_THREADS
        if split_epilogue or compute_m == PREFILL_BLOCK_M
        else 384,
        "compute_m": compute_m,
        "prefetch_next_tile": prefetch_next_tile,
        "preweight_routing": preweight_routing,
        "fixed_num_tokens": fixed_num_tokens,
        "split_gateup_mode": split_gateup_mode,
        "pipe_depth": pipe_depth,
        "trim_dispatch_scratch": trim_dispatch_scratch,
        "packed_weights": split_gateup_mode in (47, 48, 49, 50, 53, 54),
        "smem_size": compute_smem_size
        + dispatch_scratch_size
        + (
            (1 if single_mailbox else 2) * compute_m * PREFILL_BLOCK_N * 2
            if split_epilogue
            else 0
        ),
        "fused": fused,
        "use_situ": activation == "situ",
        "use_situ_linear": use_situ_linear,
        "dispatch_only": profile_mode == "dispatch_only",
        "compute_only": profile_mode == "compute_only",
        "num_owner_ctas": owner_ctas,
    }
    return _build_spec(kernel_name, "fp8_fp8_prefill_stage1_kern.j2", render_config)


def gen_prefill_stage2_spec(
    config: Mapping[str, Any] | PrefillMegaMoEKernelConfig,
) -> JitSpec:
    kernel_config = _normalize_config(config)
    kernel_name = _kernel_name(
        f"mp{kernel_config.cc}_stage2_remote_store_v3_dual_sync_barrier",
        kernel_config,
    )
    pool_tokens = _num_max_pool_tokens(kernel_config)
    l1_ring_tokens = _num_l1_ring_tokens(kernel_config)
    smem_size = PREFILL_STAGE1_NUM_STAGES * (
        PREFILL_BLOCK_M * PREFILL_BLOCK_K + PREFILL_BLOCK_N * PREFILL_BLOCK_K
    )
    render_config = {
        **kernel_config.__dict__,
        "func_name": kernel_name,
        "num_experts_per_rank": kernel_config.num_experts // kernel_config.num_ranks,
        "num_max_pool_tokens": pool_tokens,
        "num_padded_sf_pool_tokens": (pool_tokens // PREFILL_BLOCK_M)
        * _align(PREFILL_BLOCK_M, 128),
        "num_l1_ring_tokens": l1_ring_tokens,
        "num_threads": PREFILL_STAGE2_NUM_THREADS,
        "smem_size": smem_size,
    }
    return _build_spec(kernel_name, "fp8_fp8_prefill_stage2_kern.j2", render_config)


def gen_prefill_stage3_spec(
    config: Mapping[str, Any] | PrefillMegaMoEKernelConfig,
) -> JitSpec:
    kernel_config = _normalize_config(config)
    kernel_name = _kernel_name(f"mp{kernel_config.cc}_stage3_reduce", kernel_config)
    pool_tokens = _num_max_pool_tokens(kernel_config)
    l1_ring_tokens = _num_l1_ring_tokens(kernel_config)
    render_config = {
        **kernel_config.__dict__,
        "func_name": kernel_name,
        "num_max_pool_tokens": pool_tokens,
        "num_padded_sf_pool_tokens": (pool_tokens // PREFILL_BLOCK_M)
        * _align(PREFILL_BLOCK_M, 128),
        "num_l1_ring_tokens": l1_ring_tokens,
        "num_threads": PREFILL_STAGE3_NUM_THREADS,
    }
    return _build_spec(kernel_name, "fp8_fp8_prefill_stage3_kern.j2", render_config)


@functools.cache
def _load_prefill_stage1_module(
    config: PrefillMegaMoEKernelConfig,
    activation: str,
    profile_mode: str,
    use_situ_linear: bool,
):
    return gen_prefill_stage1_spec(
        config,
        activation=activation,
        profile_mode=profile_mode,
        use_situ_linear=use_situ_linear,
    ).build_and_load()


@functools.cache
def _load_prefill_stage2_module(
    config: PrefillMegaMoEKernelConfig,
):
    return gen_prefill_stage2_spec(config).build_and_load()


@functools.cache
def _load_prefill_stage3_module(
    config: PrefillMegaMoEKernelConfig,
):
    return gen_prefill_stage3_spec(config).build_and_load()


def get_prefill_stage1_module(
    config: Mapping[str, Any] | PrefillMegaMoEKernelConfig,
    *,
    activation: str = "swiglu",
    profile_mode: str = "full",
    use_situ_linear: bool = False,
):
    kernel_config = _normalize_config(config)
    activation = _normalize_activation(activation)
    use_situ_linear = bool(use_situ_linear and activation == "situ")
    return (
        _stage1_kernel_name(
            kernel_config,
            activation,
            profile_mode,
            use_situ_linear,
        ),
        _load_prefill_stage1_module(
            kernel_config,
            activation,
            profile_mode,
            use_situ_linear,
        ),
    )


@functools.cache
def get_fused_prefill_module(
    config: PrefillMegaMoEKernelConfig,
    compute_m: int = PREFILL_BLOCK_M,
    prefetch_next_tile: bool = False,
    preweight_routing: bool = False,
    fixed_num_tokens: int = 0,
    split_gateup_mode: int = 0,
    pipeline_stages: int = 0,
):
    return _fused_prefill_kernel_name(
        config,
        compute_m,
        prefetch_next_tile,
        preweight_routing,
        fixed_num_tokens,
        split_gateup_mode,
        pipeline_stages,
    ), gen_prefill_stage1_spec(
        config,
        fused=True,
        compute_m=compute_m,
        prefetch_next_tile=prefetch_next_tile,
        preweight_routing=preweight_routing,
        fixed_num_tokens=fixed_num_tokens,
        split_gateup_mode=split_gateup_mode,
        pipeline_stages=pipeline_stages,
    ).build_and_load()


def get_prefill_stage2_module(
    config: Mapping[str, Any] | PrefillMegaMoEKernelConfig,
):
    kernel_config = _normalize_config(config)
    return (
        _kernel_name(
            f"mp{kernel_config.cc}_stage2_remote_store_v3_dual_sync_barrier",
            kernel_config,
        ),
        _load_prefill_stage2_module(kernel_config),
    )


def get_prefill_stage3_module(
    config: Mapping[str, Any] | PrefillMegaMoEKernelConfig,
):
    kernel_config = _normalize_config(config)
    return (
        _kernel_name(f"mp{kernel_config.cc}_stage3_reduce", kernel_config),
        _load_prefill_stage3_module(kernel_config),
    )


__all__ = [
    "PREFILL_BLOCK_M",
    "PREFILL_BLOCK_N",
    "PREFILL_BLOCK_K",
    "PREFILL_STAGE1_NUM_THREADS",
    "PREFILL_STAGE2_NUM_THREADS",
    "PREFILL_STAGE3_NUM_THREADS",
    "PrefillMegaMoEKernelConfig",
    "gen_prefill_stage1_spec",
    "gen_prefill_stage2_spec",
    "gen_prefill_stage3_spec",
    "get_prefill_stage1_module",
    "get_prefill_stage2_module",
    "get_prefill_stage3_module",
]
