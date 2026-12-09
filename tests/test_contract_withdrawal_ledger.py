import json
import tempfile
import threading
import unittest
from pathlib import Path

from snowplow_route_feats.feat_pipeline import PipelineSettings, SnowplowFeaturePipeline
from snowplow_route_feats.plow_contract_vault import (
    ContractPublishRequest,
    StaleContractVersionError,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _settings(tmp: Path) -> PipelineSettings:
    return PipelineSettings(
        db_path=tmp / "contract-rollback.sqlite3",
        policy_path=REPO_ROOT / "configs/plow_feat_policy.json",
        baseline_path=REPO_ROOT / "configs/corridor_baselines.json",
        audit_export_path=tmp / "audit.json",
    )


def _load_samples() -> tuple[dict, dict, str]:
    telemetry = json.loads(
        (REPO_ROOT / "sample_data/plow_telemetry_dirty.json").read_text(encoding="utf-8")
    )
    stations = json.loads(
        (REPO_ROOT / "sample_data/wx_station_outages.json").read_text(encoding="utf-8")
    )
    return telemetry, stations, telemetry["infer_ts"]


def _publish_bad_v2(pipeline: SnowplowFeaturePipeline):
    v1 = pipeline.get_active_contract()
    receipt = pipeline.publish_contract(
        ContractPublishRequest(
            expected_version=v1.version,
            schema_generation="v3",
            ood_energy_threshold=5.0,
            temperature_scale=1.5,
            bin_edges={g: {k: list(v) for k, v in f.items()} for g, f in v1.bin_edges.items()},
            operator_dag={k: list(v) for k, v in v1.operator_dag.items()},
            author="blizzard_release",
            note="withdrawn v3 contract",
        )
    )
    return v1, receipt


class TestContractRollbackWithdrawal(unittest.TestCase):
    def test_rollback_marks_active_version_withdrawn_and_records_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=_settings(Path(tmp)))
            v1, pub = _publish_bad_v2(pipeline)
            withdrawn_hash = pub.active_contract.config_hash

            receipt = pipeline.rollback_contract(
                target_version=1, expected_version=2,
                author="station_ops", note="blizzard emergency rollback",
            )
            self.assertEqual(receipt.action, "ROLLBACK")
            self.assertEqual(receipt.withdrawn_version, 2)
            self.assertEqual(receipt.withdrawn_config_hash, withdrawn_hash)
            self.assertEqual(receipt.active_contract.version, 3)
            self.assertEqual(receipt.active_contract.config_hash, v1.config_hash)
            self.assertEqual(receipt.active_contract.lifecycle_status, "ACTIVE")

            vault = pipeline.contract_vault
            self.assertEqual(vault.list_withdrawn_versions(), (2,))
            self.assertTrue(vault.is_version_withdrawn(2))
            self.assertFalse(vault.is_version_withdrawn(1))
            v2 = vault.get_contract(2)
            self.assertIsNotNone(v2)
            self.assertEqual(v2.lifecycle_status, "WITHDRAWN")  # type: ignore[union-attr]
            logs = vault.list_withdrawal_records()
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["withdrawn_version"], 2)
            self.assertEqual(logs[0]["target_version"], 1)
            self.assertEqual(logs[0]["replacement_version"], 3)
            self.assertEqual(logs[0]["withdrawn_config_hash"], withdrawn_hash)

            events = pipeline.feat_audit.find_contract_events()
            withdrawal_events = [e for e in events if e.event_type == "CONTRACT_VERSION_WITHDRAWN"]
            self.assertEqual(len(withdrawal_events), 1)
            # The withdrawal notice itself is stamped with the NEW active version.
            self.assertEqual(withdrawal_events[0].contract_version, 3)
            self.assertEqual(withdrawal_events[0].contract_hash, v1.config_hash)
            payload = json.loads(withdrawal_events[0].payload_json)
            self.assertEqual(payload["withdrawn_version"], 2)
            self.assertEqual(payload["withdrawn_config_hash"], withdrawn_hash)
            self.assertTrue(pipeline.feat_audit.verify_chain().valid)

    def test_concurrent_rollback_has_exactly_one_winner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=_settings(Path(tmp)))
            _publish_bad_v2(pipeline)
            seq_before = pipeline.feat_audit.latest_entry_seq()

            winners: list[int] = []
            stale_errors: list[StaleContractVersionError] = []

            def worker() -> None:
                try:
                    receipt = pipeline.rollback_contract(
                        target_version=1, expected_version=2, author="concurrent-ops"
                    )
                    winners.append(receipt.active_contract.version)
                except StaleContractVersionError as exc:
                    stale_errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)

            self.assertEqual(winners, [3])
            self.assertEqual(len(stale_errors), 7)
            self.assertTrue(
                all(exc.reason_code == "STALE_CONTRACT_VERSION" for exc in stale_errors)
            )
            self.assertEqual(pipeline.get_active_contract().version, 3)
            self.assertEqual(pipeline.contract_vault.list_withdrawn_versions(), (2,))

            # Every ledger row written by the rollback storm carries the new stamp.
            new_entries = pipeline.feat_audit.list_entries(since_seq_id=seq_before, limit=1000)
            self.assertGreaterEqual(len(new_entries), 2)
            self.assertTrue(all(e.contract_version == 3 for e in new_entries))
            self.assertTrue(all(e.contract_hash != "deadbeef" for e in new_entries))
            self.assertTrue(pipeline.feat_audit.verify_chain().valid)

    def test_new_feature_frames_after_rollback_never_carry_withdrawn_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=_settings(Path(tmp)))
            telemetry, stations, infer_ts = _load_samples()
            v1, pub = _publish_bad_v2(pipeline)
            withdrawn_hash = pub.active_contract.config_hash

            under_v2 = pipeline.build_feature_frames(
                route_batches=telemetry["route_batches"],
                stations=stations["stations"],
                infer_ts=infer_ts,
            )
            self.assertEqual(under_v2["contract_version"], 2)
            self.assertEqual(under_v2["contract_hash"], withdrawn_hash)

            rollback = pipeline.rollback_contract(target_version=1, expected_version=2)
            replacement_hash = rollback.active_contract.config_hash
            self.assertNotEqual(replacement_hash, withdrawn_hash)

            after = pipeline.build_feature_frames(
                route_batches=telemetry["route_batches"],
                stations=stations["stations"],
                infer_ts=infer_ts,
            )
            self.assertEqual(after["contract_version"], 3)
            self.assertEqual(after["contract_hash"], replacement_hash)
            # Downstream caches were broadcast to the replacement contract hash.
            self.assertEqual(pipeline.wx_fallback.contract_hash, replacement_hash)
            self.assertEqual(pipeline.salt_bridge.contract_hash, replacement_hash)
            self.assertEqual(pipeline.feat_audit.contract_hash, replacement_hash)

            # No post-withdrawal ledger row is stamped with the retracted v2/hash.
            withdrawal_seq = max(
                e.seq_id
                for e in pipeline.feat_audit.list_entries(
                    event_type="CONTRACT_VERSION_WITHDRAWN", limit=10
                )
            )
            post_entries = pipeline.feat_audit.list_entries(
                since_seq_id=withdrawal_seq, limit=1000
            )
            self.assertTrue(post_entries)
            for entry in post_entries:
                self.assertNotEqual(entry.contract_version, 2)
                self.assertNotEqual(entry.contract_hash, withdrawn_hash)
                self.assertEqual(entry.contract_version, 3)

            feature_entries = [
                e for e in pipeline.feat_audit.list_entries(
                    event_type="FEATURE_FRAME_BUILT", limit=100
                )
            ]
            newest_by_dispatch: dict[str, int] = {}
            for entry in feature_entries:
                newest_by_dispatch[entry.dispatch_id] = entry.contract_version
            self.assertTrue(all(version == 3 for version in newest_by_dispatch.values()))

            # Rollback restores the v1 configuration, so frames match a fresh v1
            # pipeline field-for-field at the exported rounding precision.
            with tempfile.TemporaryDirectory() as fresh_tmp:
                fresh = SnowplowFeaturePipeline(settings=_settings(Path(fresh_tmp)))
                fresh_res = fresh.build_feature_frames(
                    route_batches=telemetry["route_batches"],
                    stations=stations["stations"],
                    infer_ts=infer_ts,
                )
            fresh_vec = {
                r["dispatch_id"]: r["pooled_vector"]
                for r in fresh_res["packed_batch"]["route_results"]
            }
            after_vec = {
                r["dispatch_id"]: r["pooled_vector"]
                for r in after["packed_batch"]["route_results"]
            }
            self.assertEqual(set(after_vec), set(fresh_vec))
            for dispatch_id, vec in fresh_vec.items():
                self.assertEqual(after_vec[dispatch_id], vec)

            self.assertTrue(pipeline.feat_audit.verify_chain().valid)

    def test_rollback_stale_expected_is_rejected_without_withdrawal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=_settings(Path(tmp)))
            _publish_bad_v2(pipeline)
            with self.assertRaises(StaleContractVersionError) as ctx:
                pipeline.rollback_contract(target_version=1, expected_version=1)
            self.assertEqual(ctx.exception.reason_code, "STALE_CONTRACT_VERSION")
            self.assertEqual(pipeline.get_active_contract().version, 2)
            self.assertEqual(pipeline.contract_vault.list_withdrawn_versions(), ())


if __name__ == "__main__":
    unittest.main()
