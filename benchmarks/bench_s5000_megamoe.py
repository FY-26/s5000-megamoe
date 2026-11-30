"""Compare S5000 single-kernel M32/M64 MegaMoE against two-stage decode."""

import argparse
import json
import statistics
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

from mate import deep_gemm
from mate.testing.utils import per_token_cast_to_fp8

from bench_mega_moe import (
    _get_local_expert_recv_count_ref,
    _init_dist,
    _make_transformed_weights,
)

RANKS = 8
TOKENS = 128
CAPACITY = 256
EXPERTS_PER_RANK = 32
TOPK = 8
HIDDEN = 6144
INTERMEDIATE = 2048
MODES = {
    "decode": None,
    "m64_prefetch": (64, True),
    "m32_prefetch": (32, True),
    "m32": (32, False),
}
DECODE_KERNELS = (
    "mp31_fp8_fp8_mega_moe_stage1_impl",
    "mp31_fp8_fp8_mega_moe_stage2_impl",
)


def gpu_samples(mode, profile, directory, rank, sample_count):
    path = directory / f"rank{rank}.trace.json"
    profile.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    symbols = DECODE_KERNELS if mode == "decode" else ("mp31_prefill_stage1_impl",)
    kernels = sorted(
        (
            event
            for event in events
            if event.get("cat") == "kernel"
            and any(symbol in event["name"] for symbol in symbols)
        ),
        key=lambda event: event["ts"],
    )
    width = len(symbols)
    assert len(kernels) == sample_count * width
    samples = []
    for begin in range(0, len(kernels), width):
        call = kernels[begin : begin + width]
        assert all(symbol in event["name"] for symbol, event in zip(symbols, call))
        samples.append(call[-1]["ts"] + call[-1]["dur"] - call[0]["ts"])
    return samples


def worker(local_rank, args, trace_root):
    rank, world, group = _init_dist(local_rank, RANKS)
    assert world == RANKS
    torch.set_num_threads(1)
    torch.manual_seed(20261201 + rank)
    l1, l2 = _make_transformed_weights(EXPERTS_PER_RANK, HIDDEN, INTERMEDIATE)
    l2_fused = l2[0], l2[1].repeat_interleave(2, dim=1).contiguous()

    torch.manual_seed(20261127 + rank)
    activation = torch.randn((TOKENS, HIDDEN), dtype=torch.bfloat16, device="musa")
    fp8, scale = per_token_cast_to_fp8(activation, torch.float8_e4m3fn)
    tokens = torch.arange(TOKENS, dtype=torch.int64, device="musa")[:, None]
    slots = torch.arange(TOPK, dtype=torch.int64, device="musa")[None, :]
    owner = (slots + rank) % world
    expert = tokens % EXPERTS_PER_RANK
    routes = (owner * EXPERTS_PER_RANK + expert).contiguous()
    weights = (
        torch.arange(1, TOPK + 1, dtype=torch.float32, device="musa") / 36
    ).repeat(TOKENS, 1)
    total_experts = EXPERTS_PER_RANK * world
    counts = _get_local_expert_recv_count_ref(
        routes, TOKENS, CAPACITY, total_experts, world, rank, group
    )
    assert counts.tolist() == [32] * EXPERTS_PER_RANK

    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, total_experts, CAPACITY, TOPK, HIDDEN, INTERMEDIATE
    )
    output = torch.empty((TOKENS, HIDDEN), dtype=torch.bfloat16, device="musa")
    timeline = torch.empty(0, dtype=torch.int32, device="musa")
    cache_flush = torch.empty(128 * 1024 * 1024, dtype=torch.int8, device="musa")

    def sync():
        torch.musa.synchronize()
        dist.barrier(group=group)
        torch.musa.synchronize()

    def launch(mode):
        if mode == "decode":
            deep_gemm.fp8_fp8_mega_moe(output, l1, l2, buffer)
            return
        tile_m, prefetch = MODES[mode]
        deep_gemm.fp8_fp8_mega_moe_single_kernel(
            output,
            l1,
            l2_fused,
            buffer,
            compute_m=tile_m,
            preweight_routing=True,
            prefetch_next_tile=prefetch,
            timeline=timeline,
        )

    def checked(mode):
        output.fill_(float("nan"))
        sync()
        launch(mode)
        torch.musa.synchronize()
        assert torch.isfinite(output).all().item(), (rank, mode)
        return output.clone()

    buffer.x[:TOKENS].copy_(fp8)
    buffer.x_sf[:TOKENS].copy_(scale)
    buffer.topk_idx[:TOKENS].copy_(routes)
    buffer.topk_weights[:TOKENS].copy_(weights)
    reference = checked("m64_prefetch")
    for name in ("m32_prefetch", "m32"):
        assert torch.equal(checked(name), reference), (rank, name)
    checked("decode")

    def replay(mode):
        cache_flush.zero_()
        sync()
        launch(mode)
        torch.musa.synchronize()

    results = {mode: [] for mode in MODES}
    for round_index in range(args.rounds):
        order = list(MODES)
        if round_index % 2:
            order.reverse()
        for index, mode in enumerate(order + order[::-1]):
            directory = Path(trace_root) / f"round-{round_index}-{index}-{mode}"
            directory.mkdir(exist_ok=True)
            for _ in range(args.warmup):
                replay(mode)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.MUSA]
            ) as profile:
                for _ in range(args.samples):
                    replay(mode)
            elapsed = gpu_samples(mode, profile, directory, rank, args.samples)
            times = torch.tensor(elapsed, dtype=torch.float32, device="musa")
            dist.all_reduce(times, op=dist.ReduceOp.MAX, group=group)
            if rank == 0:
                results[mode].extend(times.tolist())

    if rank == 0:
        for mode, samples in results.items():
            p95 = statistics.quantiles(samples, n=100, method="inclusive")[94]
            print(
                f"{mode:14}  P50 {statistics.median(samples) / 1000:.3f} ms"
                f"  P95 {p95 / 1000:.3f} ms  n={len(samples)}"
            )
    buffer.destroy()
    dist.destroy_process_group(group)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples", type=int, default=56, help="samples per mode per sweep"
    )
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument(
        "--rounds", type=int, default=3, help="pairs of forward and reverse sweeps"
    )
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 0 or args.rounds < 1:
        parser.error(
            "samples and rounds must be positive and warmup must be nonnegative"
        )
    with tempfile.TemporaryDirectory(prefix="s5000-megamoe-") as directory:
        torch.multiprocessing.spawn(
            worker, args=(args, directory), nprocs=RANKS, join=True
        )


if __name__ == "__main__":
    main()
