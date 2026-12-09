"""Ordering / batching invariance adversarial replay.

Verifies the two incident invariants end to end:

1. Weather outage resolution for cross-provincial mixed batches is identical
   regardless of query order, station order, shuffled sub-batch partitioning or
   cache reuse -- every segment must equal the per-query (per-vehicle/segment)
   reference computed with the full station feed.
2. Variable-length route packing is identical under shuffled order, random
   partition groups and inserted empty/all-masked filler slots.

Also replays the shipped sample datasets through the full
``SnowplowFeaturePipeline`` under route-order permutation and empty-slot
injection.
"""

from __future__ import annotations

import json
import random
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .batch_release_policy import BatchReleasePolicyService
from .plow_batch_packer import PlowBatchPackerService, RoutePackInput
from .wx_outage_fallback import WxOutageFallbackService, WeatherSegmentQuery


REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_FUZZ_SEED = 20261209

_WX_FLOAT_FIELDS = (
    "air_temp_c",
    "road_temp_c",
    "humidity_pct",
    "wind_mps",
    "precip_mm_h",
    "energy_score",
    "calibrated_confidence",
)
_WX_EXACT_FIELDS = (
    "segment_id",
    "corridor_id",
    "source_tier",
    "source_station_id",
    "ood_rejected_stations",
    "baseline_stale_flag",
    "reason_codes",
    "contract_hash",
)


def _load_repo_json(relative: str) -> Any:
    return json.loads((REPO_ROOT / relative).read_text(encoding="utf-8"))


def build_default_wx_service() -> WxOutageFallbackService:
    baselines = _load_repo_json("configs/corridor_baselines.json")
    policy = _load_repo_json("configs/plow_feat_policy.json")
    return WxOutageFallbackService(
        baselines=baselines.get("corridors", {}),
        max_staleness_sec=float(policy.get("max_staleness_sec", 900)),
        max_neighbor_km=float(policy.get("max_neighbor_km", 18.0)),
        ood_energy_threshold=float(policy.get("ood_energy_threshold", 6.5)),
        temperature_scale=float(policy.get("temperature_scale", 1.35)),
    )


def _wx_reading_key(reading: Any) -> tuple[str, str]:
    return (reading.corridor_id, reading.segment_id)


def compare_wx_readings(reference: Any, actual: Any, tol: float = 1e-9) -> float:
    max_delta = 0.0
    for name in _WX_FLOAT_FIELDS:
        a = getattr(reference, name)
        b = getattr(actual, name)
        max_delta = max(max_delta, abs(float(a) - float(b)))
    for name in _WX_EXACT_FIELDS:
        if getattr(reference, name) != getattr(actual, name):
            raise AssertionError(
                f"weather reading field {name} diverged for {_wx_reading_key(reference)}: "
                f"{getattr(reference, name)!r} != {getattr(actual, name)!r}"
            )
    if max_delta > tol:
        raise AssertionError(
            f"weather numeric delta {max_delta} > {tol} for {_wx_reading_key(reference)}"
        )
    return max_delta


def build_cross_corridor_wx_scenario(seed: int = 20261209) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Cross-provincial scenario with colliding segment ids and outage tiers."""
    rng = random.Random(seed)
    infer_ts = "2026-01-18T06:30:00+08:00"
    corridor_specs = [
        ("G6-JINGZANG", "NORTH_MOUNTAIN", "G6", 100.0, 1400.0),
        ("G11-HEDA", "NORTHEAST_RIDGE", "G11", 300.0, 820.0),
        ("G30-LIANHUO", "NORTHWEST_PASS", "G30", 500.0, 1100.0),
    ]
    queries: list[dict[str, Any]] = []
    stations: list[dict[str, Any]] = []
    for cidx, (corridor, _region, short, base_stake, base_elev) in enumerate(corridor_specs):
        for i in range(4):
            seg_stake = base_stake + i * 2.4
            # Deliberately shared segment id strings across corridors.
            segment_id = f"K{int(base_stake)}+{i * 200:03d}"
            queries.append(
                {
                    "segment_id": segment_id,
                    "corridor_id": corridor,
                    "stake_km": seg_stake,
                    "elevation_m": base_elev + i * 40.0,
                    "season_band": "deep_winter",
                    "primary_station_id": f"WX-{short}-PRI-{i}",
                }
            )
        # Primary feed for the corridor is down (offline / timeout / stale).
        stations.append(
            {
                "station_id": f"WX-{short}-PRI-0",
                "corridor_id": corridor,
                "stake_km": base_stake,
                "elevation_m": base_elev,
                "obs_ts": "2026-01-18T05:00:00+08:00",
                "status": "COMM_TIMEOUT",
                "air_temp_c": -15.0 - cidx,
                "road_temp_c": -17.0 - cidx,
                "humidity_pct": 66.0,
                "wind_mps": 8.0,
                "precip_mm_h": 2.0,
            }
        )
        # Fresh healthy neighbor station within max_neighbor_km.
        stations.append(
            {
                "station_id": f"WX-{short}-NB-0",
                "corridor_id": corridor,
                "stake_km": base_stake + 1.2,
                "elevation_m": base_elev + 60.0,
                "obs_ts": "2026-01-18T06:27:00+08:00",
                "status": "ONLINE",
                "air_temp_c": -13.2 - cidx * 2.0,
                "road_temp_c": -15.4 - cidx * 2.0,
                "humidity_pct": 64.0 + cidx * 4.0,
                "wind_mps": 8.6 + cidx,
                "precip_mm_h": 2.2 + cidx * 0.4,
            }
        )
        if cidx == 2:
            # G30 neighbor is OOD (physical bounds violation) -> tier3 baseline.
            stations[-1].update(
                {
                    "air_temp_c": 88.0,
                    "road_temp_c": 90.0,
                    "humidity_pct": 170.0,
                    "wind_mps": 118.0,
                    "precip_mm_h": 99.0,
                }
            )
    rng.shuffle(stations)
    rng.shuffle(queries)
    return queries, stations, infer_ts


def run_wx_order_invariance(
    service: WxOutageFallbackService | None = None,
    cases: int = 12,
    seed: int = DEFAULT_FUZZ_SEED,
) -> dict[str, Any]:
    svc = service or build_default_wx_service()
    queries, stations, infer_ts = build_cross_corridor_wx_scenario(seed=seed)
    query_objs = [WeatherSegmentQuery(**{k: v for k, v in q.items()}) for q in queries]

    reference: dict[tuple[str, str], Any] = {}
    for q in query_objs:
        reading = svc.resolve_segment(q, stations, infer_ts)
        reference[(q.corridor_id, q.segment_id)] = reading

    rng = random.Random(seed + 1)
    max_delta = 0.0
    checks: list[dict[str, Any]] = []

    def _collect(readings: Any, label: str) -> None:
        nonlocal max_delta
        by_key = {_wx_reading_key(r): r for r in readings}
        if set(by_key) != set(reference):
            raise AssertionError(f"{label}: reading key set mismatch")
        for key, ref in reference.items():
            max_delta = max(max_delta, compare_wx_readings(ref, by_key[key]))

    # Baseline batch in canonical (already shuffled) order.
    _collect(svc.resolve_batch(query_objs, stations, infer_ts).readings, "batch-order")
    checks.append({"check": "batch_vs_per_segment", "cases": 1})

    for case_idx in range(max(1, cases)):
        q_perm = list(query_objs)
        rng.shuffle(q_perm)
        s_perm = list(stations)
        rng.shuffle(s_perm)
        _collect(svc.resolve_batch(q_perm, s_perm, infer_ts).readings, f"perm-{case_idx}")
        checks.append({"check": "permuted_query_and_station_order", "case": case_idx})

        # Shuffled sub-batch partitioning (乱序分批), each with the full feed.
        shuffled = list(query_objs)
        rng.shuffle(shuffled)
        k = rng.randint(2, max(2, len(shuffled) // 2))
        boundaries = sorted(rng.sample(range(1, len(shuffled)), k - 1)) if k > 1 else []
        chunks: list[list[WeatherSegmentQuery]] = []
        start = 0
        for boundary in boundaries + [len(shuffled)]:
            chunks.append(shuffled[start:boundary])
            start = boundary
        merged = []
        for chunk in chunks:
            if chunk:
                merged.extend(svc.resolve_batch(chunk, stations, infer_ts).readings)
        _collect(tuple(merged), f"partition-{case_idx}")
        checks.append({"check": "shuffled_sub_batches", "case": case_idx, "chunks": len(chunks)})

    return {
        "suite": "wx_outage_order_invariance",
        "passed": True,
        "max_abs_delta": max_delta,
        "query_count": len(query_objs),
        "station_count": len(stations),
        "checks": checks,
    }


def build_pack_fuzz_routes(seed: int = DEFAULT_FUZZ_SEED, count: int = 24) -> list[RoutePackInput]:
    rng = random.Random(seed + 7)
    dim = 6
    routes: list[RoutePackInput] = []
    lengths = (0, 1, 2, 3, 5, 8, 13, 32)
    for i in range(count):
        length = rng.choice(lengths)
        vectors = []
        for t in range(length):
            if rng.random() < 0.08:
                vectors.append(tuple(float("nan") if d == 0 else rng.uniform(-1, 1) for d in range(dim)))
            else:
                vectors.append(tuple(rng.uniform(-1, 1) for _ in range(dim)))
        masks = None
        if rng.random() < 0.4 and length > 0:
            masks = tuple(0 if rng.random() < 0.25 else 1 for _ in range(length))
        priorities = tuple(rng.uniform(0, 4) for _ in range(length))
        routes.append(
            RoutePackInput(
                dispatch_id=f"FUZZ-R{i:03d}",
                segment_vectors=tuple(vectors),
                segment_priorities=priorities,
                segment_masks=masks,
            )
        )
    # Explicit all-masked filler candidates.
    for j in range(2):
        routes.append(
            RoutePackInput(
                dispatch_id=f"FUZZ-ALLMASK-{j}",
                segment_vectors=((1.0, 2.0, 3.0, 4.0, 5.0, 6.0), (0.5, 0.5, 0.5, 0.5, 0.5, 0.5)),
                segment_priorities=(5.0, 1.0),
                segment_masks=(0, 0),
            )
        )
    return routes


def _pack_vec_key(result: Any) -> tuple[float, ...]:
    return tuple(result.pooled_vector)


def run_pack_order_invariance(cases: int = 12, seed: int = DEFAULT_FUZZ_SEED) -> dict[str, Any]:
    packer = PlowBatchPackerService(feature_dim=6)
    routes = build_pack_fuzz_routes(seed=seed)
    real_ids = [r.dispatch_id for r in routes if not r.dispatch_id.startswith("FUZZ-ALLMASK")]
    reference: dict[str, Any] = {}
    for route in routes:
        single = packer.pack_and_reduce([route], pad_value=0.0, temperature=1.35)
        reference[route.dispatch_id] = single.route_results[0]

    rng = random.Random(seed + 11)
    max_delta = 0.0
    checks: list[dict[str, Any]] = []

    def _compare(results: Sequence[Any], label: str, ids: Sequence[str] | None = None) -> None:
        nonlocal max_delta
        by_id = {r.dispatch_id: r for r in results}
        wanted = list(ids) if ids is not None else list(reference.keys())
        for dispatch_id in wanted:
            if dispatch_id not in by_id:
                raise AssertionError(f"{label}: missing result for {dispatch_id}")
            ref = reference[dispatch_id]
            got = by_id[dispatch_id]
            for a, b in zip(ref.pooled_vector, got.pooled_vector):
                max_delta = max(max_delta, abs(a - b))
            max_delta = max(max_delta, abs(ref.l2_norm - got.l2_norm))

    _compare(packer.pack_and_reduce(routes, pad_value=0.0, temperature=1.35).route_results, "global-batch")
    checks.append({"check": "global_pack_vs_per_route"})
    _compare(
        packer.pack_length_buckets(routes, pad_value=0.0, temperature=1.35).route_results,
        "length-bucketed",
    )
    checks.append({"check": "length_bucketed_vs_per_route"})

    for case_idx in range(max(1, cases)):
        perm = list(range(len(routes)))
        rng.shuffle(perm)
        shuffled_routes = [routes[i] for i in perm]
        _compare(
            packer.pack_and_reduce(shuffled_routes, pad_value=0.0, temperature=1.35).route_results,
            f"shuffled-global-{case_idx}",
        )
        _compare(
            packer.pack_length_buckets(shuffled_routes, pad_value=0.0, temperature=1.35).route_results,
            f"shuffled-bucket-{case_idx}",
        )
        checks.append({"check": "shuffled_order", "case": case_idx})

        # Random partition groups (乱序分批) expressed as index groups.
        group_count = rng.randint(2, 5)
        shuffled_idx = list(range(len(routes)))
        rng.shuffle(shuffled_idx)
        groups = [[] for _ in range(group_count)]
        for pos, idx in enumerate(shuffled_idx):
            groups[pos % group_count].append(idx)
        groups = [tuple(g) for g in groups if g]
        bucketed = packer.pack_length_buckets(
            routes, pad_value=0.0, temperature=1.35, groups=groups
        )
        _compare(bucketed.route_results, f"partition-groups-{case_idx}")
        checks.append({"check": "random_partition_groups", "case": case_idx, "groups": len(groups)})

        # Insert empty/all-masked filler slots at random positions (补空槽).
        filler = RoutePackInput(
            dispatch_id=f"FILLER-EMPTY-{case_idx}",
            segment_vectors=(),
            segment_priorities=(),
        )
        filled: list[RoutePackInput] = []
        for route in routes:
            filled.append(route)
            if rng.random() < 0.5:
                filled.append(filler)
        filled.append(filler)
        packed_filled = packer.pack_and_reduce(filled, pad_value=0.0, temperature=1.35)
        _compare(packed_filled.route_results, f"empty-slots-global-{case_idx}", ids=real_ids)
        bucket_filled = packer.pack_length_buckets(filled, pad_value=0.0, temperature=1.35)
        _compare(bucket_filled.route_results, f"empty-slots-bucket-{case_idx}", ids=real_ids)
        checks.append({"check": "empty_slot_filler", "case": case_idx, "filled_size": len(filled)})

    return {
        "suite": "pack_order_and_empty_slot_invariance",
        "passed": True,
        "max_abs_delta": max_delta,
        "route_count": len(routes),
        "checks": checks,
    }


@dataclass
class InvarianceFuzzReport:
    passed: bool
    seed: int
    cases: int
    wx: dict[str, Any] = field(default_factory=dict)
    pack: dict[str, Any] = field(default_factory=dict)
    sample_replay: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "invariance_fuzz",
            "passed": self.passed,
            "seed": self.seed,
            "cases": self.cases,
            "max_wx_abs_delta": self.wx.get("max_abs_delta"),
            "max_pack_abs_delta": self.pack.get("max_abs_delta"),
            "wx": self.wx,
            "pack": self.pack,
            "sample_replay": self.sample_replay,
        }


def run_invariance_fuzz(
    cases: int = 12,
    seed: int = DEFAULT_FUZZ_SEED,
    include_sample_replay: bool = True,
) -> InvarianceFuzzReport:
    wx_report = run_wx_order_invariance(cases=cases, seed=seed)
    pack_report = run_pack_order_invariance(cases=cases, seed=seed)
    sample_report = None
    if include_sample_replay:
        sample_report = run_sample_fault_replay(seed=seed)
    passed = bool(
        wx_report["passed"]
        and pack_report["passed"]
        and (sample_report is None or sample_report["passed"])
        and wx_report["max_abs_delta"] < 1e-9
        and pack_report["max_abs_delta"] < 1e-6
    )
    return InvarianceFuzzReport(
        passed=passed,
        seed=seed,
        cases=cases,
        wx=wx_report,
        pack=pack_report,
        sample_replay=sample_report,
    )


def run_sample_fault_replay(seed: int = DEFAULT_FUZZ_SEED) -> dict[str, Any]:
    """Full-pipeline replay on shipped samples with permutation/empty slots."""
    # Imported lazily so the pure service-level fuzz does not require SQLite setup.
    from .feat_pipeline import PipelineSettings, SnowplowFeaturePipeline

    telemetry = _load_repo_json("sample_data/plow_telemetry_dirty.json")
    wx_data = _load_repo_json("sample_data/wx_station_outages.json")
    infer_ts = telemetry.get("infer_ts", "2026-01-18T06:30:00+08:00")
    root = REPO_ROOT
    rng = random.Random(seed + 23)

    with tempfile.TemporaryDirectory(prefix="snowplow-fuzz-") as tmp:
        tmp_path = Path(tmp)
        settings = PipelineSettings(
            db_path=tmp_path / "fuzz.sqlite3",
            policy_path=root / "configs/plow_feat_policy.json",
            baseline_path=root / "configs/corridor_baselines.json",
            audit_export_path=tmp_path / "audit.json",
        )
        pipeline = SnowplowFeaturePipeline(settings=settings)
        stations = list(wx_data["stations"])

        base = pipeline.build_feature_frames(
            route_batches=telemetry["route_batches"],
            stations=stations,
            infer_ts=infer_ts,
        )
        base_vec = {
            r["dispatch_id"]: r["pooled_vector"]
            for r in base["packed_batch"]["route_results"]
        }

        # Shuffle route batch entry order.
        shuffled_batches = list(telemetry["route_batches"])
        rng.shuffle(shuffled_batches)
        perm = pipeline.build_feature_frames(
            route_batches=shuffled_batches,
            stations=list(stations),
            infer_ts=infer_ts,
        )
        perm_vec = {
            r["dispatch_id"]: r["pooled_vector"]
            for r in perm["packed_batch"]["route_results"]
        }

        # Shuffle station feed order.
        shuffled_stations = list(stations)
        rng.shuffle(shuffled_stations)
        station_perm = pipeline.build_feature_frames(
            route_batches=telemetry["route_batches"],
            stations=shuffled_stations,
            infer_ts=infer_ts,
        )
        station_vec = {
            r["dispatch_id"]: r["pooled_vector"]
            for r in station_perm["packed_batch"]["route_results"]
        }

        # Insert empty-slot / fully-quarantined route batches.
        empty_slots = list(telemetry["route_batches"]) + [
            {
                "dispatch_id": "DISP-EMPTY-SLOT",
                "corridor_id": "G6-JINGZANG",
                "season_band": "deep_winter",
                "schema_version": "v2",
                "records": [],
            },
            {
                "dispatch_id": "DISP-QUARANTINED-SLOT",
                "corridor_id": "G11-HEDA",
                "season_band": "deep_winter",
                "schema_version": "v2",
                "records": [
                    {
                        "truck_id": "PLOW-99",
                        "segment_id": "K999+000",
                        "stake_km": 999.0,
                        "obs_ts": "2026-01-18T08:00:00+08:00",
                        "salt_spread_val": 100.0,
                        "salt_unit": "kg/km",
                        "lane_width_m": 3.75,
                        "ice_thickness_val": 1.0,
                        "ice_unit": "cm",
                        "moisture_pct": 50.0,
                        "grade_pct": 2.0,
                        "elevation_m": 1000.0,
                        "station_id": "WX-MISSING",
                    }
                ],
            },
        ]
        filled = pipeline.build_feature_frames(
            route_batches=empty_slots,
            stations=stations,
            infer_ts=infer_ts,
        )
        filled_vec = {
            r["dispatch_id"]: r["pooled_vector"]
            for r in filled["packed_batch"]["route_results"]
            if r["dispatch_id"] in base_vec
        }

        max_delta = 0.0
        for dispatch_id, ref_vec in base_vec.items():
            for variant in (perm_vec, station_vec, filled_vec):
                got = variant.get(dispatch_id)
                if got is None:
                    raise AssertionError(f"sample replay missing {dispatch_id}")
                for a, b in zip(ref_vec, got):
                    max_delta = max(max_delta, abs(a - b))

        decisions = pipeline.feat_audit.find_batch_release_decisions(limit=500)
        chain = pipeline.feat_audit.verify_chain()

    return {
        "suite": "sample_pipeline_fault_replay",
        "passed": bool(max_delta < 1e-9 and chain.valid and len(decisions) >= 1),
        "max_abs_delta": max_delta,
        "base_routes": sorted(base_vec),
        "batch_decision_entries": len(decisions),
        "chain_valid": chain.valid,
    }


def run_batch_policy_order_check(seed: int = DEFAULT_FUZZ_SEED) -> dict[str, Any]:
    """Policy planning must be invariant to descriptor input permutation."""
    policy_doc = _load_repo_json("configs/plow_feat_policy.json").get("co_batch_policy", {})
    baselines = _load_repo_json("configs/corridor_baselines.json")
    regions = {
        cid: cdata.get("region_code", "")
        for cid, cdata in baselines.get("corridors", {}).items()
    }
    svc = BatchReleasePolicyService(policy=policy_doc, corridor_regions=regions)
    rng = random.Random(seed + 31)
    descriptors = []
    corridors = list(regions.keys())
    for i in range(40):
        corridor = rng.choice(corridors)
        descriptors.append(
            {
                "dispatch_id": f"POL-R{i:03d}",
                "corridor_id": corridor,
                "region_code": regions.get(corridor, ""),
                "segment_count": rng.choice([1, 2, 4, 8, 16, 40, 96]),
                "priority": rng.uniform(0, 10),
            }
        )
    plan_a = svc.plan_batches(descriptors)
    perm = descriptors[:]
    rng.shuffle(perm)
    plan_b = svc.plan_batches(perm)

    def _signature(plan: Any) -> tuple[Any, ...]:
        return tuple(
            tuple(sorted(b.dispatch_ids)) + (b.governing_rule,)
            for b in sorted(plan.batches, key=lambda b: sorted(b.dispatch_ids)[0])
        )

    same = _signature(plan_a) == _signature(plan_b)
    return {
        "suite": "batch_policy_order_independence",
        "passed": bool(same),
        "batch_count": len(plan_a.batches),
        "rule_counts": dict(plan_a.rule_counts),
        "denied_pair_count": len(plan_a.denied_pairs),
    }
