from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
from typing import Any

from .batch_release_policy import (
    BatchReleasePolicyService,
    RouteReleaseDescriptor,
)
from .corridor_welford_stat import CorridorWelfordStatService
from .plow_batch_packer import PlowBatchPackerService, RoutePackInput
from .plow_contract_vault import (
    ContractMutationReceipt,
    ContractPublishRequest,
    FeatureContractVersion,
    PlowContractVaultService,
)
from .plow_leak_probe import PlowLeakProbeService
from .plow_stream_guard import PlowStreamGuardService
from .salt_schema_bridge import SaltSchemaBridgeService, SchemaBridgeInput
from .sqlite_wal import WalDatabaseManager
from .winter_feat_audit import WinterFeatAuditService
from .wx_outage_fallback import StationSnapshot, WeatherSegmentQuery, WxOutageFallbackService


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PipelineSettings:
    db_path: Path
    policy_path: Path
    baseline_path: Path
    audit_export_path: Path

    @classmethod
    def from_env(cls, root: Path | None = None) -> PipelineSettings:
        base = root or _default_repo_root()
        return cls(
            db_path=Path(os.environ.get("SNOWPLOW_DB_PATH", "/tmp/snowplow_route_feats.sqlite3")),
            policy_path=Path(os.environ.get("SNOWPLOW_POLICY_PATH", str(base / "configs/plow_feat_policy.json"))),
            baseline_path=Path(
                os.environ.get("SNOWPLOW_BASELINE_PATH", str(base / "configs/corridor_baselines.json"))
            ),
            audit_export_path=Path(
                os.environ.get("SNOWPLOW_AUDIT_EXPORT_PATH", "/tmp/snowplow_audit_snapshot.json")
            ),
        )


class SnowplowFeaturePipeline:
    def __init__(self, settings: PipelineSettings | None = None) -> None:
        self._settings = settings or PipelineSettings.from_env()
        self._policy = self._load_json(self._settings.policy_path)
        self._baselines = self._load_json(self._settings.baseline_path)
        self._wal = WalDatabaseManager(self._settings.db_path)
        self._wal.bootstrap_metadata()

        self.stream_guard = PlowStreamGuardService()
        self.welford_stat = CorridorWelfordStatService(
            eps=float(self._policy.get("welford_eps", 1e-8)),
        )
        self.batch_packer = PlowBatchPackerService(feature_dim=6)
        self.leak_probe = PlowLeakProbeService(
            psi_alert_threshold=float(self._policy.get("psi_alert_threshold", 0.25)),
        )
        self.contract_vault = PlowContractVaultService(self._settings.db_path)
        self.salt_bridge = SaltSchemaBridgeService(
            target_generation=str(self._policy.get("default_schema_generation", "v2")),
            bin_edges=self._policy.get("bin_edges"),
        )
        self.wx_fallback = WxOutageFallbackService(
            baselines=self._baselines.get("corridors", {}),
            max_staleness_sec=float(self._policy.get("max_staleness_sec", 900)),
            max_neighbor_km=float(self._policy.get("max_neighbor_km", 18.0)),
            ood_energy_threshold=float(self._policy.get("ood_energy_threshold", 6.5)),
            temperature_scale=float(self._policy.get("temperature_scale", 1.35)),
            physical_bounds={
                k: (float(v[0]), float(v[1]))
                for k, v in (self._policy.get("physical_bounds") or {}).items()
            }
            or None,
        )
        self.feat_audit = WinterFeatAuditService(self._settings.db_path)

        self._corridor_regions = {
            str(cid): str(cdata.get("region_code", ""))
            for cid, cdata in (self._baselines.get("corridors", {}) or {}).items()
            if isinstance(cdata, dict)
        }
        self.batch_release_policy = BatchReleasePolicyService(
            policy=self._policy.get("co_batch_policy", {}),
            corridor_regions=self._corridor_regions,
        )
        # Serialises feature-frame emission against contract publish/rollback so
        # a frame (and its ledger stamps) can never be produced under a version
        # that a concurrent rollback has just withdrawn.
        self._contract_lock = threading.RLock()

        self.contract_vault.register_invalidation_listener(
            "salt_schema_bridge",
            lambda c: self.salt_bridge.invalidate_cache(
                c.config_hash,
                target_generation=c.schema_generation,
                bin_edges=c.bin_edges,
            ),
        )
        self.contract_vault.register_invalidation_listener(
            "wx_outage_fallback",
            lambda c: self.wx_fallback.invalidate_cache(
                c.config_hash,
                ood_energy_threshold=c.ood_energy_threshold,
                temperature_scale=c.temperature_scale,
            ),
        )
        self.contract_vault.register_invalidation_listener(
            "winter_feat_audit",
            lambda c: self.feat_audit.invalidate_cache(c.config_hash),
        )

        seed_req = ContractPublishRequest(
            expected_version=0,
            schema_generation=str(self._policy.get("default_schema_generation", "v2")),
            ood_energy_threshold=float(self._policy.get("ood_energy_threshold", 6.5)),
            temperature_scale=float(self._policy.get("temperature_scale", 1.35)),
            bin_edges=self._policy.get("bin_edges", {}),
            operator_dag=self._policy.get("default_operator_dag", {}),
            author="bootstrap",
            note="initial policy bootstrap",
        )
        active = self.contract_vault.seed_initial_contract(seed_req)
        self.salt_bridge.invalidate_cache(
            active.config_hash,
            target_generation=active.schema_generation,
            bin_edges=active.bin_edges,
        )
        self.wx_fallback.invalidate_cache(
            active.config_hash,
            ood_energy_threshold=active.ood_energy_threshold,
            temperature_scale=active.temperature_scale,
        )
        self.feat_audit.invalidate_cache(active.config_hash)

    @staticmethod
    def _load_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    @property
    def settings(self) -> PipelineSettings:
        return self._settings

    def get_active_contract(self) -> FeatureContractVersion:
        active = self.contract_vault.get_active_contract()
        assert active is not None
        return active

    def build_feature_frames(
        self,
        route_batches: list[dict[str, Any]],
        stations: list[dict[str, Any]],
        infer_ts: str | float | int,
        pad_value: float = 0.0,
    ) -> dict[str, Any]:
        # Hold the contract lock for the whole frame build so concurrent
        # publish/rollback cannot swap the active contract mid-emission.
        with self._contract_lock:
            return self._build_feature_frames_inner(
                route_batches=route_batches,
                stations=stations,
                infer_ts=infer_ts,
                pad_value=pad_value,
            )

    def _build_feature_frames_inner(
        self,
        route_batches: list[dict[str, Any]],
        stations: list[dict[str, Any]],
        infer_ts: str | float | int,
        pad_value: float = 0.0,
    ) -> dict[str, Any]:
        active = self.get_active_contract()
        station_objs = [StationSnapshot.from_mapping(s) for s in stations]
        route_pack_inputs: list[RoutePackInput] = []
        route_descriptors: list[RouteReleaseDescriptor] = []
        route_details: list[dict[str, Any]] = []

        for batch in route_batches:
            dispatch_id = str(batch.get("dispatch_id", "DISP-UNKNOWN"))
            corridor_id = str(batch.get("corridor_id", "G6-JINGZANG"))
            season_band = str(batch.get("season_band", "deep_winter"))
            source_gen = str(batch.get("schema_version", active.schema_generation))

            guard_res = self.stream_guard.guard_stream(batch.get("records", []), infer_ts)
            welford_res = self.welford_stat.compute_corridor_stats(
                corridor_id=corridor_id,
                observations=[
                    {
                        "segment_id": rec.segment_id,
                        "moisture_pct": rec.moisture_pct,
                        "grade_pct": rec.grade_pct,
                        "elevation_m": rec.elevation_m,
                    }
                    for rec in guard_res.accepted
                ],
            )
            wx_queries = [
                WeatherSegmentQuery(
                    segment_id=rec.segment_id,
                    corridor_id=corridor_id,
                    stake_km=rec.stake_km,
                    elevation_m=rec.elevation_m if rec.elevation_m is not None else 1200.0,
                    season_band=season_band,
                    primary_station_id=rec.station_id,
                )
                for rec in guard_res.accepted
            ]
            wx_res = self.wx_fallback.resolve_batch(wx_queries, station_objs, infer_ts)
            wx_by_seg = {r.segment_id: r for r in wx_res.readings}
            z_by_seg = {row["segment_id"]: row for row in welford_res.standardized_rows}

            bridge_inputs = [
                SchemaBridgeInput(
                    segment_id=rec.segment_id,
                    source_generation=source_gen,
                    salt_spread_val=rec.salt_spread_val,
                    salt_unit=rec.salt_unit,
                    lane_width_m=rec.lane_width_m,
                    ice_thickness_val=rec.ice_thickness_val,
                    ice_unit=rec.ice_unit,
                    brine_prewet_pct=rec.brine_prewet_pct,
                    road_temp_c=wx_by_seg[rec.segment_id].road_temp_c,
                )
                for rec in guard_res.accepted
            ]
            bridge_res = self.salt_bridge.bridge_batch(bridge_inputs)

            seg_vectors: list[tuple[float, ...]] = []
            seg_priorities: list[float] = []
            for b_feat in bridge_res.items:
                wx = wx_by_seg[b_feat.segment_id]
                z_row = z_by_seg.get(b_feat.segment_id, {})
                vec = (
                    b_feat.salt_rate_gm2 / 50.0,
                    b_feat.ice_film_mm / 10.0,
                    float(z_row.get("moisture_pct_z", 0.0)),
                    float(z_row.get("grade_pct_z", 0.0)),
                    wx.road_temp_c / 30.0,
                    wx.calibrated_confidence,
                )
                seg_vectors.append(vec)
                priority_logit = b_feat.ice_film_mm * 0.45 + max(0.0, -wx.road_temp_c) * 0.08
                seg_priorities.append(priority_logit)

            source_index = len(route_pack_inputs)
            route_pack_inputs.append(
                RoutePackInput(
                    dispatch_id=dispatch_id,
                    segment_vectors=tuple(seg_vectors),
                    segment_priorities=tuple(seg_priorities),
                )
            )
            route_descriptors.append(
                RouteReleaseDescriptor(
                    dispatch_id=dispatch_id,
                    corridor_id=corridor_id,
                    region_code=self._corridor_regions.get(corridor_id, ""),
                    segment_count=len(seg_vectors),
                    priority=max(seg_priorities) if seg_priorities else 0.0,
                    source_index=source_index,
                )
            )
            tiers = [r.source_tier for r in wx_res.readings]
            dominant_tier = tiers[0] if tiers else "NONE"
            all_reasons = sorted(
                {q.reason_code for q in guard_res.quarantined}
                | {c for r in guard_res.accepted for c in r.reason_codes}
                | {c for r in wx_res.readings for c in r.reason_codes}
            )
            self.feat_audit.record_event(
                event_type="FEATURE_FRAME_BUILT",
                dispatch_id=dispatch_id,
                corridor_id=corridor_id,
                contract_version=active.version,
                contract_hash=active.config_hash,
                wx_tier=dominant_tier,
                reason_codes=all_reasons,
                payload={
                    "accepted_segments": len(guard_res.accepted),
                    "quarantined_segments": len(guard_res.quarantined),
                    "ood_rejections": wx_res.ood_rejection_count,
                },
            )
            route_details.append(
                {
                    "dispatch_id": dispatch_id,
                    "corridor_id": corridor_id,
                    "guard": guard_res.to_dict(),
                    "welford": welford_res.to_dict(),
                    "weather": wx_res.to_dict(),
                    "salt_bridge": bridge_res.to_dict(),
                    "reason_codes": all_reasons,
                }
            )

        release_plan = self.batch_release_policy.plan_batches(route_descriptors)
        bucketed = self.batch_packer.pack_length_buckets(
            route_pack_inputs,
            pad_value=pad_value,
            temperature=active.temperature_scale,
            groups=release_plan.index_groups(),
        )

        # Every system co-release decision is written to the hash-chained
        # ledger so operators can query which routes were allowed to share a
        # batch and under which policy rule.
        self._record_release_decisions(release_plan, active)

        packed_doc = bucketed.to_dict()
        packed_doc["release_plan"] = release_plan.to_dict()
        return {
            "contract_version": active.version,
            "contract_hash": active.config_hash,
            "schema_generation": active.schema_generation,
            "packing_strategy": bucketed.strategy,
            "packed_batch": packed_doc,
            "batch_release_plan": release_plan.to_dict(),
            "routes": route_details,
        }

    def _record_release_decisions(
        self,
        release_plan: Any,
        active: FeatureContractVersion,
    ) -> None:
        for batch in release_plan.batches:
            self.feat_audit.record_event(
                event_type="BATCH_CO_RELEASE_DECIDED",
                dispatch_id=f"BATCH-{batch.batch_id}",
                corridor_id=batch.corridor_ids[0] if len(batch.corridor_ids) == 1 else "MIXED",
                contract_version=active.version,
                contract_hash=active.config_hash,
                wx_tier="NONE",
                reason_codes=(batch.governing_rule,),
                payload={
                    "batch_index": batch.batch_index,
                    "batch_id": batch.batch_id,
                    "allowed": True,
                    "governing_rule": batch.governing_rule,
                    "reason_code": batch.reason_code,
                    "cross_corridor": batch.cross_corridor,
                    "dispatch_ids": list(batch.dispatch_ids),
                    "corridor_ids": list(batch.corridor_ids),
                    "region_codes": list(batch.region_codes),
                    "source_indices": list(batch.source_indices),
                    "segment_counts": list(batch.segment_counts),
                    "min_segment_len": batch.min_segment_len,
                    "max_segment_len": batch.max_segment_len,
                    "total_segments": batch.total_segments,
                    "policy_hash": release_plan.policy_hash,
                    "denied_pair_count": len(release_plan.denied_pairs),
                },
            )

    def plan_release_batches(
        self,
        route_batches: list[dict[str, Any]],
        record_decisions: bool = False,
    ) -> dict[str, Any]:
        """System co-release planning for raw route batch descriptors."""
        with self._contract_lock:
            descriptors = [
                RouteReleaseDescriptor.from_mapping(
                    {
                        "dispatch_id": str(batch.get("dispatch_id", "DISP-UNKNOWN")),
                        "corridor_id": str(batch.get("corridor_id", "G6-JINGZANG")),
                        "region_code": self._corridor_regions.get(
                            str(batch.get("corridor_id", "")), ""
                        ),
                        "segment_count": len(batch.get("records", []) or []),
                    },
                    source_index=idx,
                )
                for idx, batch in enumerate(route_batches)
            ]
            plan = self.batch_release_policy.plan_batches(descriptors)
            if record_decisions:
                active = self.get_active_contract()
                self._record_release_decisions(plan, active)
            return plan.to_dict()

    def list_batch_release_decisions(self, dispatch_id: str | None = None) -> list[dict[str, Any]]:
        entries = self.feat_audit.find_batch_release_decisions(dispatch_id=dispatch_id, limit=500)
        return [e.to_dict() for e in entries]

    def list_contract_trace(self) -> dict[str, Any]:
        return {
            "active_contract": self.get_active_contract().to_dict(),
            "versions": [c.to_dict() for c in self.contract_vault.list_versions()],
            "withdrawn_versions": list(self.contract_vault.list_withdrawn_versions()),
            "withdrawal_log": list(self.contract_vault.list_withdrawal_records()),
            "audit_contract_events": [e.to_dict() for e in self.feat_audit.find_contract_events(limit=200)],
        }

    def publish_contract(self, request: ContractPublishRequest) -> ContractMutationReceipt:
        with self._contract_lock:
            receipt = self.contract_vault.publish_contract(request)
            self.feat_audit.record_event(
                event_type="CONTRACT_PUBLISHED",
                dispatch_id=f"CONTRACT-V{receipt.active_contract.version}",
                corridor_id="ALL",
                contract_version=receipt.active_contract.version,
                contract_hash=receipt.active_contract.config_hash,
                wx_tier="NONE",
                reason_codes=("CONFIG_HASH_BROADCAST",),
                payload={
                    "previous_version": receipt.previous_version,
                    "invalidated_targets": list(receipt.invalidated_targets),
                },
            )
            return receipt

    def rollback_contract(
        self,
        target_version: int,
        expected_version: int,
        author: str = "station_ops",
        note: str = "",
    ) -> ContractMutationReceipt:
        with self._contract_lock:
            receipt = self.contract_vault.rollback_contract(
                target_version=target_version,
                expected_version=expected_version,
                author=author,
                note=note,
            )
            # The withdrawal notice is stamped with the NEW active contract so
            # no post-rollback ledger row carries the retracted version as its
            # own contract stamp; the withdrawn id is preserved in the payload.
            self.feat_audit.record_event(
                event_type="CONTRACT_VERSION_WITHDRAWN",
                dispatch_id=f"CONTRACT-V{receipt.active_contract.version}",
                corridor_id="ALL",
                contract_version=receipt.active_contract.version,
                contract_hash=receipt.active_contract.config_hash,
                wx_tier="NONE",
                reason_codes=("CONTRACT_VERSION_WITHDRAWN",),
                payload={
                    "withdrawn_version": receipt.withdrawn_version,
                    "withdrawn_config_hash": receipt.withdrawn_config_hash,
                    "target_version": target_version,
                    "replacement_version": receipt.active_contract.version,
                    "expected_version": expected_version,
                    "author": author,
                    "note": note,
                },
            )
            self.feat_audit.record_event(
                event_type="CONTRACT_ROLLED_BACK",
                dispatch_id=f"CONTRACT-V{receipt.active_contract.version}",
                corridor_id="ALL",
                contract_version=receipt.active_contract.version,
                contract_hash=receipt.active_contract.config_hash,
                wx_tier="NONE",
                reason_codes=("CONFIG_HASH_BROADCAST",),
                payload={
                    "target_version": target_version,
                    "withdrawn_version": receipt.withdrawn_version,
                    "invalidated_targets": list(receipt.invalidated_targets),
                },
            )
            return receipt

    def run_demo(self) -> dict[str, Any]:
        root = _default_repo_root()
        telemetry = self._load_json(root / "sample_data/plow_telemetry_dirty.json")
        wx_data = self._load_json(root / "sample_data/wx_station_outages.json")
        slices = self._load_json(root / "sample_data/corridor_eval_slices.json")

        frame_res = self.build_feature_frames(
            route_batches=telemetry.get("route_batches", []),
            stations=wx_data.get("stations", []),
            infer_ts=telemetry.get("infer_ts", "2026-01-18T06:30:00+08:00"),
        )
        probe_res = self.leak_probe.evaluate_slices(slices.get("slices", []))
        audit_receipt = self.feat_audit.export_snapshot(self._settings.audit_export_path)
        return {
            "mode": "demo",
            "wal_health": self._wal.inspect_wal_health().to_dict(),
            "frame_summary": {
                "contract_version": frame_res["contract_version"],
                "contract_hash": frame_res["contract_hash"],
                "batch_size": frame_res["packed_batch"]["batch_size"],
                "max_seq_len": frame_res["packed_batch"]["max_seq_len"],
                "routes_quarantined": sum(
                    r["guard"]["quarantined_count"] for r in frame_res["routes"]
                ),
            },
            "probe_report": probe_res.to_dict(),
            "audit_export": audit_receipt.to_dict(),
        }

    def run_degraded_scenario(self) -> dict[str, Any]:
        root = _default_repo_root()
        telemetry = self._load_json(root / "sample_data/plow_telemetry_dirty.json")
        wx_data = self._load_json(root / "sample_data/wx_station_outages.json")
        slices = self._load_json(root / "sample_data/corridor_eval_slices.json")

        frame_res = self.build_feature_frames(
            route_batches=telemetry.get("route_batches", []),
            stations=wx_data.get("stations", []),
            infer_ts=telemetry.get("infer_ts", "2026-01-18T06:30:00+08:00"),
            pad_value=1e9,
        )
        probe_res = self.leak_probe.evaluate_slices(slices.get("slices", []))

        def _guarded_builder(records: list[dict[str, Any]]) -> tuple[float, ...]:
            guarded = self.stream_guard.guard_stream(
                records,
                telemetry.get("infer_ts", "2026-01-18T06:30:00+08:00"),
            )
            stats = self.welford_stat.compute_corridor_stats(
                "G6-JINGZANG",
                [
                    {
                        "segment_id": r.segment_id,
                        "moisture_pct": r.moisture_pct,
                        "grade_pct": r.grade_pct,
                        "elevation_m": r.elevation_m,
                    }
                    for r in guarded.accepted
                ],
            )
            return (
                float(len(guarded.accepted)),
                stats.summaries["moisture_pct"].mean,
                stats.summaries["elevation_m"].variance,
            )

        hist_recs = telemetry["route_batches"][0]["records"][:2]
        fut_recs = telemetry["route_batches"][0]["records"][2:]
        leak_check = self.leak_probe.verify_temporal_counterfactual(
            _guarded_builder,
            hist_recs,
            fut_recs,
        )
        return {
            "mode": "degraded",
            "quarantined_events": [
                q
                for r in frame_res["routes"]
                for q in r["guard"]["quarantined"]
            ],
            "wx_fallback_tiers": [
                {
                    "segment_id": wx["segment_id"],
                    "source_tier": wx["source_tier"],
                    "ood_rejected_stations": wx["ood_rejected_stations"],
                    "reason_codes": wx["reason_codes"],
                }
                for r in frame_res["routes"]
                for wx in r["weather"]["readings"]
            ],
            "zero_variance_diagnostics": [
                r["welford"]["diagnostics"] for r in frame_res["routes"] if r["welford"]["diagnostics"]
            ],
            "temporal_counterfactual": leak_check.to_dict(),
            "probe_report": probe_res.to_dict(),
        }
