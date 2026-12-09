import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from snowplow_route_feats.cli import main as cli_main
from snowplow_route_feats.plow_batch_packer import (
    PlowBatchPackerService,
    RoutePackInput,
)
from snowplow_route_feats.plow_batch_packer.benchmark import run_mixed_length_benchmark


def _mixed_routes(seed: int = 42, count: int = 48) -> list[RoutePackInput]:
    import random

    rng = random.Random(seed)
    routes: list[RoutePackInput] = []
    lengths = (1, 2, 3, 5, 8, 16, 40, 96)
    for i in range(count):
        length = rng.choice(lengths)
        vectors = []
        for _ in range(length):
            roll = rng.random()
            if roll < 0.06:
                vectors.append((math.nan, rng.uniform(-1, 1), rng.uniform(-1, 1),
                                rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
            else:
                vectors.append(tuple(rng.uniform(-1, 1) for _ in range(6)))
        masks = tuple(0 if rng.random() < 0.2 else 1 for _ in range(length)) if rng.random() < 0.5 else None
        priorities = tuple(rng.uniform(0.0, 4.0) for _ in range(length))
        routes.append(
            RoutePackInput(
                dispatch_id=f"MIX-{i:03d}",
                segment_vectors=tuple(vectors),
                segment_priorities=priorities,
                segment_masks=masks,
            )
        )
    routes.append(
        RoutePackInput(
            dispatch_id="MIX-ALLMASK",
            segment_vectors=((1.0, 2.0, 3.0, 4.0, 5.0, 6.0),),
            segment_priorities=(9.0,),
            segment_masks=(0,),
        )
    )
    routes.append(
        RoutePackInput(dispatch_id="MIX-EMPTY", segment_vectors=(), segment_priorities=())
    )
    return routes


class TestLengthBucketedPacking(unittest.TestCase):
    def setUp(self) -> None:
        self.packer = PlowBatchPackerService(feature_dim=6)

    def test_bucketed_results_match_legacy_global_pack(self) -> None:
        routes = _mixed_routes()
        for pad, temp in ((0.0, 1.0), (1e9, 1.35)):
            delta = self.packer.bucket_invariance_max_delta(
                routes, pad_value=pad, temperature=temp
            )
            self.assertLess(delta, 1e-6, msg=f"pad={pad} temp={temp} delta={delta}")

        legacy = self.packer.pack_and_reduce(routes, pad_value=1e9, temperature=1.35)
        bucketed = self.packer.pack_length_buckets(routes, pad_value=1e9, temperature=1.35)
        self.assertEqual(
            [r.dispatch_id for r in bucketed.route_results],
            [r.dispatch_id for r in routes],
        )
        for idx, route in enumerate(routes):
            a = legacy.route_results[idx]
            b = bucketed.route_results[idx]
            self.assertEqual(b.dispatch_id, route.dispatch_id)
            self.assertLess(
                max(abs(x - y) for x, y in zip(a.pooled_vector, b.pooled_vector)),
                1e-6,
            )
            self.assertLess(abs(a.l2_norm - b.l2_norm), 1e-6)

        covered = sorted(i for bucket in bucketed.buckets for i in bucket.route_indices)
        self.assertEqual(covered, list(range(len(routes))))
        self.assertEqual(bucketed.batch_size, len(routes))
        self.assertEqual(bucketed.max_seq_len, max(len(r.segment_vectors) for r in routes))

    def test_policy_groups_are_respected_and_still_invariant(self) -> None:
        routes = _mixed_routes(seed=7, count=12)[:12]
        groups = ((0, 1, 2, 3), (4, 5), (6, 7, 8), (9, 10, 11))
        out = self.packer.pack_length_buckets(routes, groups=groups, temperature=1.35)
        self.assertEqual(
            out.group_assignments,
            (0, 0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 3),
        )
        for bucket in out.buckets:
            self.assertIn(bucket.group_index, {0, 1, 2, 3})
        delta = self.packer.bucket_invariance_max_delta(
            routes, temperature=1.35, groups=groups
        )
        self.assertLess(delta, 1e-6)

    def test_shuffled_order_yields_same_dispatch_vectors(self) -> None:
        import random

        routes = _mixed_routes(seed=11, count=20)
        reference = self.packer.pack_length_buckets(routes, temperature=1.35)
        ref_by_id = {r.dispatch_id: r.pooled_vector for r in reference.route_results}
        rng = random.Random(99)
        for _ in range(5):
            shuffled = routes[:]
            rng.shuffle(shuffled)
            out = self.packer.pack_length_buckets(shuffled, temperature=1.35)
            for result in out.route_results:
                for x, y in zip(ref_by_id[result.dispatch_id], result.pooled_vector):
                    self.assertAlmostEqual(x, y, places=12)

    def test_empty_input(self) -> None:
        out = self.packer.pack_length_buckets([])
        self.assertEqual(out.batch_size, 0)
        self.assertEqual(out.route_results, ())
        self.assertEqual(out.buckets, ())


class TestMixedLengthBenchmarkGate(unittest.TestCase):
    def test_default_benchmark_meets_80_percent_time_and_memory_gate(self) -> None:
        report = run_mixed_length_benchmark()
        self.assertLess(report.invariance_max_delta, 1e-6)
        self.assertLessEqual(
            report.time_ratio,
            report.threshold,
            msg=f"time ratio {report.time_ratio:.3f} > {report.threshold}",
        )
        self.assertLessEqual(
            report.memory_ratio,
            report.threshold,
            msg=f"memory ratio {report.memory_ratio:.3f} > {report.threshold}",
        )
        self.assertTrue(report.gate_passed)

    def test_cli_bench_command_reports_gate_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "bench-cli.sqlite3"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = cli_main(
                    [
                        "--db-path",
                        str(db_path),
                        "bench",
                        "--repeats",
                        "9",
                    ]
                )
            self.assertEqual(rc, 0)
            doc = json.loads(stdout.getvalue())
            self.assertTrue(doc["gate_passed"], msg=json.dumps(doc, ensure_ascii=False))
            self.assertLessEqual(doc["time_ratio"], 0.8)
            self.assertLessEqual(doc["memory_ratio"], 0.8)
            self.assertLess(float(doc["invariance_max_delta_raw"]), 1e-6)


if __name__ == "__main__":
    unittest.main()
