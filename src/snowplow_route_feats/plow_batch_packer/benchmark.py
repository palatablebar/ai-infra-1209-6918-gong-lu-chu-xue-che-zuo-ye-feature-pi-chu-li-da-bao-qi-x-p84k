"""Mixed long/short trajectory packing benchmark.

The acceptance scenario from the blizzard incident: a request mixes a few very
long trajectories with many short ones. The legacy single-batch path pads every
route to the global maximum length and materialises the full B x M tensor /
mask / logit matrices, which makes frame latency and peak memory climb. The
length-bucketed path (``PlowBatchPackerService.pack_length_buckets``) only
pads inside exact-length buckets while keeping per-route masked reduction
numerically identical.

This module measures both strategies with the same deterministic workload and
reports ``*_ratio`` (new / legacy). The release gate requires both ratios to be
at most ``threshold`` (default 0.8) and the invariance delta below ``1e-6``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import math
import random
import time
import tracemalloc
from typing import Any, Sequence

from .contracts import RoutePackInput
from .service import PlowBatchPackerService


DEFAULT_BENCHMARK_SEED = 20261209


@dataclass(frozen=True)
class PackBenchmarkReport:
    scenario: str
    route_count: int
    short_len: int
    long_len: int
    short_fraction: float
    feature_dim: int
    repeats: int
    threshold: float
    seed: int
    legacy_time_ms: float
    bucket_time_ms: float
    time_ratio: float
    legacy_peak_kb: float
    bucket_peak_kb: float
    peak_memory_ratio: float
    memory_ratio: float
    invariance_max_delta: float
    gate_passed: bool
    checks: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "route_count": self.route_count,
            "short_len": self.short_len,
            "long_len": self.long_len,
            "short_fraction": self.short_fraction,
            "feature_dim": self.feature_dim,
            "repeats": self.repeats,
            "threshold": self.threshold,
            "seed": self.seed,
            "legacy_time_ms": round(self.legacy_time_ms, 4),
            "bucket_time_ms": round(self.bucket_time_ms, 4),
            "time_ratio": round(self.time_ratio, 6),
            "legacy_peak_kb": round(self.legacy_peak_kb, 2),
            "bucket_peak_kb": round(self.bucket_peak_kb, 2),
            "peak_memory_ratio": round(self.peak_memory_ratio, 6),
            "memory_ratio": round(self.memory_ratio, 6),
            "invariance_max_delta": f"{self.invariance_max_delta:.3e}",
            "invariance_max_delta_raw": self.invariance_max_delta,
            "gate_passed": self.gate_passed,
            "passed": self.gate_passed,
            "checks": list(self.checks),
        }


def generate_mixed_length_routes(
    route_count: int = 600,
    short_len: int = 2,
    long_len: int = 256,
    short_fraction: float = 0.85,
    feature_dim: int = 6,
    seed: int = DEFAULT_BENCHMARK_SEED,
) -> list[RoutePackInput]:
    """Deterministic mixed long/short route workload."""
    if route_count <= 0:
        raise ValueError("route_count must be positive")
    if not (0.0 <= float(short_fraction) <= 1.0):
        raise ValueError("short_fraction must be in [0, 1]")
    if short_len <= 0 or long_len <= short_len:
        raise ValueError("require 0 < short_len <= long_len")
    rng = random.Random(int(seed))
    routes: list[RoutePackInput] = []
    for i in range(int(route_count)):
        length = int(short_len) if rng.random() < float(short_fraction) else int(long_len)
        vectors = tuple(
            tuple(rng.uniform(-1.0, 1.0) for _ in range(int(feature_dim)))
            for _ in range(length)
        )
        priorities = tuple(rng.uniform(0.0, 4.0) for _ in range(length))
        routes.append(
            RoutePackInput(
                dispatch_id=f"BENCH-R{i:05d}",
                segment_vectors=vectors,
                segment_priorities=priorities,
            )
        )
    return routes


def _median_timed_ms(fn: Any, repeats: int, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(max(1, int(repeats))):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


def _peak_traced_kb(fn: Any) -> float:
    gc.collect()
    tracemalloc.start(25)
    try:
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    gc.collect()
    return peak / 1024.0


def run_mixed_length_benchmark(
    route_count: int = 600,
    short_len: int = 2,
    long_len: int = 256,
    short_fraction: float = 0.85,
    feature_dim: int = 6,
    repeats: int = 11,
    threshold: float = 0.8,
    seed: int = DEFAULT_BENCHMARK_SEED,
    pad_value: float = 0.0,
    temperature: float = 1.35,
    routes: Sequence[RoutePackInput] | None = None,
) -> PackBenchmarkReport:
    """Compare legacy global-padding pack vs length-bucketed pack.

    The legacy side is the unchanged ``PlowBatchPackerService.pack_and_reduce``
    implementation shipped as the original interface. The optimized side is
    ``pack_length_buckets``.
    """
    route_list = list(routes) if routes is not None else generate_mixed_length_routes(
        route_count=route_count,
        short_len=short_len,
        long_len=long_len,
        short_fraction=short_fraction,
        feature_dim=feature_dim,
        seed=seed,
    )
    packer = PlowBatchPackerService(feature_dim=feature_dim)

    def _legacy() -> Any:
        return packer.pack_and_reduce(
            route_list, pad_value=pad_value, temperature=temperature
        )

    def _bucketed() -> Any:
        return packer.pack_length_buckets(
            route_list, pad_value=pad_value, temperature=temperature
        )

    legacy_time_ms = _median_timed_ms(_legacy, repeats=repeats)
    bucket_time_ms = _median_timed_ms(_bucketed, repeats=repeats)
    legacy_peak_kb = _peak_traced_kb(_legacy)
    bucket_peak_kb = _peak_traced_kb(_bucketed)

    invariance_delta = packer.bucket_invariance_max_delta(
        route_list, pad_value=pad_value, temperature=temperature
    )

    time_ratio = bucket_time_ms / legacy_time_ms if legacy_time_ms > 0 else math.inf
    memory_ratio = bucket_peak_kb / legacy_peak_kb if legacy_peak_kb > 0 else math.inf
    checks = (
        f"time_ratio={time_ratio:.4f}<= {threshold}",
        f"memory_ratio={memory_ratio:.4f}<= {threshold}",
        f"invariance_delta={invariance_delta:.2e}<1e-6",
    )
    gate_passed = bool(
        math.isfinite(time_ratio)
        and math.isfinite(memory_ratio)
        and time_ratio <= float(threshold)
        and memory_ratio <= float(threshold)
        and invariance_delta < 1e-6
    )
    return PackBenchmarkReport(
        scenario="mixed_long_short_length_bucketing",
        route_count=len(route_list),
        short_len=int(short_len),
        long_len=int(long_len),
        short_fraction=float(short_fraction),
        feature_dim=int(feature_dim),
        repeats=int(repeats),
        threshold=float(threshold),
        seed=int(seed),
        legacy_time_ms=legacy_time_ms,
        bucket_time_ms=bucket_time_ms,
        time_ratio=time_ratio,
        legacy_peak_kb=legacy_peak_kb,
        bucket_peak_kb=bucket_peak_kb,
        peak_memory_ratio=memory_ratio,
        memory_ratio=memory_ratio,
        invariance_max_delta=invariance_delta,
        gate_passed=gate_passed,
        checks=checks,
    )


# Descriptive alias for callers/tests that prefer the verb-based name.
benchmark_mixed_length_packing = run_mixed_length_benchmark


def format_benchmark_text(report: PackBenchmarkReport) -> str:
    return (
        "mixed-length pack benchmark\n"
        f"  routes={report.route_count} short_len={report.short_len} "
        f"long_len={report.long_len} short_fraction={report.short_fraction}\n"
        f"  time:   legacy={report.legacy_time_ms:.2f}ms "
        f"bucketed={report.bucket_time_ms:.2f}ms ratio={report.time_ratio:.3f} "
        f"(gate <= {report.threshold})\n"
        f"  memory: legacy={report.legacy_peak_kb:.1f}KB "
        f"bucketed={report.bucket_peak_kb:.1f}KB ratio={report.memory_ratio:.3f}\n"
        f"  invariance max delta={report.invariance_max_delta:.3e}\n"
        f"  gate: {'PASS' if report.gate_passed else 'FAIL'}"
    )
