import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from snowplow_route_feats.cli import main as cli_main
from snowplow_route_feats.invariance_replay import (
    run_batch_policy_order_check,
    run_pack_order_invariance,
    run_sample_fault_replay,
    run_wx_order_invariance,
)
from snowplow_route_feats.wx_outage_fallback import (
    WxOutageFallbackService,
    WeatherSegmentQuery,
    station_set_fingerprint,
)


def _cross_corridor_stations() -> list[dict]:
    return [
        {
            "station_id": "WX-G6-NB",
            "corridor_id": "G6-JINGZANG",
            "stake_km": 102.5,
            "elevation_m": 1400.0,
            "obs_ts": "2026-01-18T06:27:00+08:00",
            "status": "ONLINE",
            "air_temp_c": -13.0,
            "road_temp_c": -15.0,
            "humidity_pct": 64.0,
            "wind_mps": 8.6,
            "precip_mm_h": 2.2,
        },
        {
            "station_id": "WX-G11-NB",
            "corridor_id": "G11-HEDA",
            "stake_km": 302.5,
            "elevation_m": 820.0,
            "obs_ts": "2026-01-18T06:27:00+08:00",
            "status": "ONLINE",
            "air_temp_c": -21.0,
            "road_temp_c": -23.0,
            "humidity_pct": 76.0,
            "wind_mps": 11.2,
            "precip_mm_h": 4.1,
        },
    ]


class TestWxCrossCorridorOrderInvariance(unittest.TestCase):
    def setUp(self) -> None:
        self.baselines = {
            "G6-JINGZANG": {
                "seasons": {
                    "deep_winter": {
                        "air_temp_c": -14.5, "air_temp_std": 5.2,
                        "road_temp_c": -16.8, "road_temp_std": 4.8,
                        "humidity_pct": 64.0, "humidity_std": 14.0,
                        "wind_mps": 9.4, "wind_std": 4.1,
                        "precip_mm_h": 2.6, "precip_std": 1.8,
                    }
                }
            },
            "G11-HEDA": {
                "seasons": {
                    "deep_winter": {
                        "air_temp_c": -21.0, "air_temp_std": 5.8,
                        "road_temp_c": -23.4, "road_temp_std": 5.1,
                        "humidity_pct": 76.0, "humidity_std": 11.0,
                        "wind_mps": 11.2, "wind_std": 4.6,
                        "precip_mm_h": 4.1, "precip_std": 2.4,
                    }
                }
            },
        }
        self.infer_ts = "2026-01-18T06:30:00+08:00"

    def _queries(self) -> tuple[WeatherSegmentQuery, WeatherSegmentQuery]:
        # Same segment_id string in two provincial corridors: the old cache key
        # (contract_hash, segment_id, infer_epoch) would cross-contaminate them.
        q_g6 = WeatherSegmentQuery(
            segment_id="K102+000", corridor_id="G6-JINGZANG",
            stake_km=102.0, elevation_m=1400.0, season_band="deep_winter",
            primary_station_id="WX-G6-PRIMARY-DOWN",
        )
        q_g11 = WeatherSegmentQuery(
            segment_id="K102+000", corridor_id="G11-HEDA",
            stake_km=302.0, elevation_m=820.0, season_band="deep_winter",
            primary_station_id="WX-G11-PRIMARY-DOWN",
        )
        return q_g6, q_g11

    def test_shared_segment_id_across_corridors_resolves_per_corridor(self) -> None:
        svc = WxOutageFallbackService(baselines=self.baselines)
        stations = _cross_corridor_stations()
        q_g6, q_g11 = self._queries()

        first = svc.resolve_batch([q_g6, q_g11], stations, self.infer_ts)
        by_key = {(r.corridor_id, r.segment_id): r for r in first.readings}
        r_g6 = by_key[("G6-JINGZANG", "K102+000")]
        r_g11 = by_key[("G11-HEDA", "K102+000")]
        self.assertEqual(r_g6.source_tier, "NEIGHBOR_STAKE")
        self.assertEqual(r_g11.source_tier, "NEIGHBOR_STAKE")
        self.assertAlmostEqual(r_g6.air_temp_c, -13.0, places=6)
        self.assertAlmostEqual(r_g11.air_temp_c, -21.0, places=6)
        self.assertNotAlmostEqual(r_g6.air_temp_c, r_g11.air_temp_c, places=3)
        # Two distinct cache entries despite identical segment_id.
        self.assertEqual(svc.cache_size, 2)

        # Reversed entry order on the same service must return identical reads.
        reversed_batch = svc.resolve_batch([q_g11, q_g6], stations, self.infer_ts)
        rev_by_key = {(r.corridor_id, r.segment_id): r for r in reversed_batch.readings}
        for key, ref in by_key.items():
            got = rev_by_key[key]
            self.assertEqual(got.source_station_id, ref.source_station_id)
            self.assertAlmostEqual(got.air_temp_c, ref.air_temp_c, places=9)
            self.assertAlmostEqual(got.road_temp_c, ref.road_temp_c, places=9)
            self.assertEqual(got.reason_codes, ref.reason_codes)

        # A fresh service with reversed order is also identical (no cache luck).
        fresh = WxOutageFallbackService(baselines=self.baselines)
        fresh_rev = fresh.resolve_batch([q_g11, q_g6], list(reversed(stations)), self.infer_ts)
        fresh_by_key = {(r.corridor_id, r.segment_id): r for r in fresh_rev.readings}
        for key, ref in by_key.items():
            self.assertAlmostEqual(
                fresh_by_key[key].air_temp_c, ref.air_temp_c, places=9
            )

    def test_station_fingerprint_is_order_independent_but_content_sensitive(self) -> None:
        stations = _cross_corridor_stations()
        fp_a = station_set_fingerprint(stations)
        fp_b = station_set_fingerprint(list(reversed(stations)))
        self.assertEqual(fp_a, fp_b)
        mutated = [dict(stations[0], air_temp_c=91.0, humidity_pct=180.0), stations[1]]
        self.assertNotEqual(fp_a, station_set_fingerprint(mutated))
        # Missing/sentinel values normalise consistently.
        sentinel_feed = [dict(stations[0], air_temp_c=-999.0)]
        self.assertEqual(
            station_set_fingerprint(sentinel_feed),
            station_set_fingerprint([dict(stations[0], air_temp_c=-999.0)]),
        )

    def test_different_station_feeds_never_share_cached_reading(self) -> None:
        svc = WxOutageFallbackService(baselines=self.baselines)
        q_g6, _ = self._queries()
        healthy = _cross_corridor_stations()[:1]
        # First feed: healthy neighbor -> tier2 value -13.
        r1 = svc.resolve_batch([q_g6], healthy, self.infer_ts).readings[0]
        self.assertEqual(r1.source_tier, "NEIGHBOR_STAKE")
        self.assertAlmostEqual(r1.air_temp_c, -13.0, places=6)
        # Second feed: no usable stations -> tier3 baseline (-14.5). Same segment
        # and service instance; the content fingerprint must isolate the cache.
        r2 = svc.resolve_batch([q_g6], [], self.infer_ts).readings[0]
        self.assertEqual(r2.source_tier, "CORRIDOR_BASELINE")
        self.assertAlmostEqual(r2.air_temp_c, -14.5, places=6)


class TestAdversarialInvarianceFuzz(unittest.TestCase):
    def test_wx_fuzz_permutations_partitions_match_per_segment(self) -> None:
        report = run_wx_order_invariance(cases=4)
        self.assertTrue(report["passed"], msg=json.dumps(report, ensure_ascii=False)[:2000])
        self.assertLess(report["max_abs_delta"], 1e-9)
        self.assertGreaterEqual(len(report["checks"]), 4)

    def test_pack_fuzz_shuffle_partition_empty_slots_match_per_route(self) -> None:
        report = run_pack_order_invariance(cases=4)
        self.assertTrue(report["passed"])
        self.assertLess(report["max_abs_delta"], 1e-6)

    def test_sample_pipeline_fault_replay_is_identical(self) -> None:
        report = run_sample_fault_replay()
        self.assertTrue(report["passed"], msg=json.dumps(report, ensure_ascii=False))
        self.assertLess(report["max_abs_delta"], 1e-9)
        self.assertTrue(report["chain_valid"])
        self.assertGreaterEqual(report["batch_decision_entries"], 1)

    def test_policy_planning_order_independent(self) -> None:
        report = run_batch_policy_order_check()
        self.assertTrue(report["passed"], msg=report)

    def test_cli_fault_replay_exits_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "fuzz-cli.sqlite3"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = cli_main(
                    ["--db-path", str(db_path), "fault-replay", "--cases", "2",
                     "--no-sample-replay"]
                )
            self.assertEqual(rc, 0)
            doc = json.loads(stdout.getvalue())
            self.assertTrue(doc["passed"])
            self.assertTrue(doc["batch_policy_order"]["passed"])


if __name__ == "__main__":
    unittest.main()
