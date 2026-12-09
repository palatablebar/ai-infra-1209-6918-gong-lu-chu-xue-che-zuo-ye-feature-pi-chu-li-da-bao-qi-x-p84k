import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from snowplow_route_feats.api_server import create_http_server
from snowplow_route_feats.batch_release_policy import (
    BatchReleasePolicyService,
    RouteReleaseDescriptor,
)
from snowplow_route_feats.feat_pipeline import PipelineSettings, SnowplowFeaturePipeline


REPO_ROOT = Path(__file__).resolve().parents[1]


def _policy_and_regions() -> tuple[dict, dict[str, str]]:
    policy_doc = json.loads(
        (REPO_ROOT / "configs/plow_feat_policy.json").read_text(encoding="utf-8")
    )["co_batch_policy"]
    baselines = json.loads(
        (REPO_ROOT / "configs/corridor_baselines.json").read_text(encoding="utf-8")
    )["corridors"]
    regions = {cid: str(cdata.get("region_code", "")) for cid, cdata in baselines.items()}
    return policy_doc, regions


def _settings(tmp: Path) -> PipelineSettings:
    return PipelineSettings(
        db_path=tmp / "batch-policy.sqlite3",
        policy_path=REPO_ROOT / "configs/plow_feat_policy.json",
        baseline_path=REPO_ROOT / "configs/corridor_baselines.json",
        audit_export_path=tmp / "audit.json",
    )


class TestCoReleasePolicyRules(unittest.TestCase):
    def setUp(self) -> None:
        policy_doc, regions = _policy_and_regions()
        self.regions = regions
        self.svc = BatchReleasePolicyService(policy=policy_doc, corridor_regions=regions)

    def test_same_corridor_and_region_group_and_cross_open(self) -> None:
        g6_short = RouteReleaseDescriptor("D-G6-1", "G6-JINGZANG", self.regions["G6-JINGZANG"], 2)
        g6_long = RouteReleaseDescriptor("D-G6-2", "G6-JINGZANG", self.regions["G6-JINGZANG"], 6)
        g30 = RouteReleaseDescriptor("D-G30-1", "G30-LIANHUO", self.regions["G30-LIANHUO"], 3)
        g11 = RouteReleaseDescriptor("D-G11-1", "G11-HEDA", self.regions["G11-HEDA"], 2)

        same = self.svc.evaluate_pair(g6_short, g6_long)
        self.assertTrue(same.allowed)
        self.assertEqual(same.rule_code, "SAME_CORRIDOR_ALLOWED")

        # G6 and G30 share a compatible region group and an explicit pair allowlist.
        group_pair = self.svc.evaluate_pair(g6_short, g30)
        self.assertTrue(group_pair.allowed)
        self.assertIn(group_pair.rule_code, {"EXPLICIT_CORRIDOR_PAIR", "COMPATIBLE_REGION_GROUP"})

        # G11 is its own region group but cross-corridor release stays open by config.
        cross = self.svc.evaluate_pair(g6_short, g11)
        self.assertTrue(cross.allowed)
        self.assertEqual(cross.rule_code, "CROSS_CORRIDOR_POLICY_OPEN")

    def test_length_ratio_guard_splits_extreme_trajectories(self) -> None:
        tight = BatchReleasePolicyService(
            policy={"max_length_ratio": 4.0, "allow_cross_corridor": True},
            corridor_regions=self.regions,
        )
        short = RouteReleaseDescriptor("S", "G6-JINGZANG", "NORTH_MOUNTAIN", 1)
        long = RouteReleaseDescriptor("L", "G6-JINGZANG", "NORTH_MOUNTAIN", 100)
        decision = tight.evaluate_pair(short, long)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_code, "LENGTH_RATIO_EXCEEDED")

        plan = tight.plan_batches([short, long])
        self.assertEqual(len(plan.batches), 2)
        self.assertEqual(len(plan.denied_pairs), 1)

    def test_forbidden_corridor_pair_never_merged(self) -> None:
        strict = BatchReleasePolicyService(
            policy={
                "allow_cross_corridor": True,
                "forbidden_corridor_pairs": [["G6-JINGZANG", "G11-HEDA"]],
            },
            corridor_regions=self.regions,
        )
        g6 = RouteReleaseDescriptor("G6", "G6-JINGZANG", "NORTH_MOUNTAIN", 2)
        g11 = RouteReleaseDescriptor("G11", "G11-HEDA", "NORTHEAST_RIDGE", 2)
        decision = strict.evaluate_pair(g6, g11)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.rule_code, "FORBIDDEN_CORRIDOR_PAIR")
        plan = strict.plan_batches([g6, g11])
        self.assertEqual(len(plan.batches), 2)
        self.assertTrue(all(batch.dispatch_ids != ("G6", "G11") for batch in plan.batches))

    def test_plan_is_order_independent_and_covers_all_routes(self) -> None:
        import random

        rng = random.Random(20261209)
        corridor_ids = list(self.regions)
        descriptors = [
            RouteReleaseDescriptor(
                dispatch_id=f"PLAN-{i:03d}",
                corridor_id=rng.choice(corridor_ids),
                region_code=self.regions[rng.choice(corridor_ids)],
                segment_count=rng.choice([1, 2, 4, 8, 16, 40]),
            )
            for i in range(60)
        ]
        plan_a = self.svc.plan_batches(descriptors)
        permuted = descriptors[:]
        rng.shuffle(permuted)
        plan_b = self.svc.plan_batches(permuted)

        def signature(plan):
            return tuple(
                tuple(sorted(batch.dispatch_ids)) + (batch.governing_rule,)
                for batch in sorted(plan.batches, key=lambda b: sorted(b.dispatch_ids)[0])
            )

        self.assertEqual(signature(plan_a), signature(plan_b))
        covered = sorted(idx for batch in plan_a.batches for idx in batch.source_indices)
        self.assertEqual(covered, list(range(len(descriptors))))
        # Every batch respects route-count and segment capacity.
        for batch in plan_a.batches:
            self.assertLessEqual(len(batch.dispatch_ids), self.svc.max_routes_per_batch)
            self.assertLessEqual(batch.total_segments, self.svc.max_segments_per_batch)


class TestBatchDecisionsInLedgerAndApi(unittest.TestCase):
    def test_frame_build_records_queryable_release_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = SnowplowFeaturePipeline(settings=_settings(Path(tmp)))
            telemetry = json.loads(
                (REPO_ROOT / "sample_data/plow_telemetry_dirty.json").read_text(encoding="utf-8")
            )
            stations = json.loads(
                (REPO_ROOT / "sample_data/wx_station_outages.json").read_text(encoding="utf-8")
            )
            result = pipeline.build_feature_frames(
                route_batches=telemetry["route_batches"],
                stations=stations["stations"],
                infer_ts=telemetry["infer_ts"],
            )
            plan = result["batch_release_plan"]
            self.assertGreaterEqual(plan["batch_count"], 1)
            self.assertEqual(result["packed_batch"]["batch_size"], 2)

            decisions = pipeline.list_batch_release_decisions()
            self.assertGreaterEqual(len(decisions), 1)
            decision = decisions[0]
            self.assertEqual(decision["event_type"], "BATCH_CO_RELEASE_DECIDED")
            payload = decision["payload"]
            self.assertTrue(payload["allowed"])
            self.assertIn(payload["governing_rule"], {
                "SAME_CORRIDOR_ALLOWED",
                "EXPLICIT_CORRIDOR_PAIR",
                "COMPATIBLE_REGION_GROUP",
                "SAME_REGION_ALLOWED",
                "CROSS_CORRIDOR_POLICY_OPEN",
                "SINGLE_ROUTE_BATCH",
            })
            self.assertEqual(
                set(payload["dispatch_ids"]), {"DISP-G6-001", "DISP-G11-002"}
            )
            self.assertEqual(decision["contract_version"], result["contract_version"])
            self.assertEqual(decision["contract_hash"], result["contract_hash"])

            # The ledger hash chain stays valid after decision writes.
            self.assertTrue(pipeline.feat_audit.verify_chain().valid)

            # Filtered query by dispatch/batch id works through the ledger API.
            batch_dispatch_id = decision["dispatch_id"]
            filtered = pipeline.feat_audit.find_batch_release_decisions(
                dispatch_id=batch_dispatch_id
            )
            self.assertEqual(len(filtered), 1)

    def test_http_batch_plan_and_decision_query_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            server = create_http_server(host="127.0.0.1", port=0, settings=settings)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                telemetry = json.loads(
                    (REPO_ROOT / "sample_data/plow_telemetry_dirty.json").read_text(encoding="utf-8")
                )
                stations = json.loads(
                    (REPO_ROOT / "sample_data/wx_station_outages.json").read_text(encoding="utf-8")
                )

                def post(path: str, body: dict) -> dict:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}",
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                def get(path: str) -> dict:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}{path}", timeout=10
                    ) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                plan = post("/api/batch/plan", {"route_batches": telemetry["route_batches"]})
                self.assertGreaterEqual(plan["batch_count"], 1)
                self.assertIn("policy_hash", plan)

                frame = post(
                    "/api/features/frame",
                    {
                        "route_batches": telemetry["route_batches"],
                        "stations": stations["stations"],
                        "infer_ts": telemetry["infer_ts"],
                    },
                )
                self.assertEqual(frame["packed_batch"]["batch_size"], 2)

                decisions_doc = get("/api/audit/batch-decisions")
                self.assertGreaterEqual(len(decisions_doc["decisions"]), 1)
                self.assertIn(
                    "dispatch_ids", decisions_doc["decisions"][0]["payload"]
                )

                events_doc = get("/api/audit/events?event_type=BATCH_CO_RELEASE_DECIDED")
                self.assertTrue(events_doc["chain_verification"]["valid"])
                self.assertGreaterEqual(len(events_doc["entries"]), 1)

                trace = get("/api/contracts/withdrawals")
                self.assertEqual(trace["active_contract"]["version"], 1)
                self.assertEqual(trace["withdrawn_versions"], [])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
