from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from .api_server import create_http_server
from .feat_pipeline import PipelineSettings, SnowplowFeaturePipeline
from .plow_contract_vault import ContractPublishRequest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="snowplow_route_feats",
        description="Highway snowplow feature pipeline CLI",
    )
    parser.add_argument("--db-path", help="Override SQLite WAL database path")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Run standard library HTTP API server")
    serve_p.add_argument("--host", default=os.environ.get("SNOWPLOW_HOST", "0.0.0.0"))
    serve_p.add_argument("--port", type=int, default=int(os.environ.get("SNOWPLOW_PORT", "8000")))

    sub.add_parser("demo", help="Run sample snowplow feature pipeline demo")
    sub.add_parser("run", help="Alias of demo: run the standard sample pipeline")
    sub.add_parser("degraded", help="Run dirty-telemetry, outage fallback, and counterfactual leak checks")

    frame_p = sub.add_parser("frame", help="Build feature frames from JSON input files")
    frame_p.add_argument("--telemetry", required=True, help="Path to telemetry JSON file")
    frame_p.add_argument("--stations", required=True, help="Path to weather stations JSON file")
    frame_p.add_argument("--infer-ts", help="Override infer_ts ISO timestamp")

    contract_p = sub.add_parser("contract", help="Inspect or publish feature contracts")
    contract_sub = contract_p.add_subparsers(dest="contract_action", required=True)
    contract_sub.add_parser("active", help="Show currently active contract")
    pub_p = contract_sub.add_parser("publish", help="Publish a new contract generation")
    pub_p.add_argument("--expected-version", type=int, required=True)
    pub_p.add_argument("--schema-generation", required=True, choices=["v1", "v2", "v3"])
    pub_p.add_argument("--ood-threshold", type=float, default=6.5)
    pub_p.add_argument("--temperature", type=float, default=1.35)
    pub_p.add_argument("--note", default="cli contract publish")

    probe_p = sub.add_parser("probe", help="Run offline PSI and outage coverage probe")
    probe_p.add_argument("--slices", required=True, help="Path to evaluation slices JSON file")

    export_p = sub.add_parser("audit-export", help="Atomically export audit ledger JSON")
    export_p.add_argument("--output", required=True, help="Target JSON output path")

    audit_q_p = sub.add_parser("audit-query", help="Query hash-chained audit ledger entries")
    audit_q_p.add_argument("--event-type", help="Filter by event type, e.g. BATCH_CO_RELEASE_DECIDED")
    audit_q_p.add_argument("--contract-version", type=int, help="Filter by stamped contract version")
    audit_q_p.add_argument("--dispatch-id", help="Filter by dispatch/batch id")
    audit_q_p.add_argument("--limit", type=int, default=200)

    plan_p = sub.add_parser("batch-plan", help="System co-release policy: plan which routes share a batch")
    plan_p.add_argument("--telemetry", required=True, help="Path to telemetry JSON with route_batches")
    plan_p.add_argument("--record", action="store_true", help="Record each release decision in the audit ledger")

    bench_p = sub.add_parser("bench", help="Benchmark mixed long/short packing time and peak memory vs legacy")
    bench_p.add_argument("--routes", type=int, default=600)
    bench_p.add_argument("--short-len", type=int, default=2)
    bench_p.add_argument("--long-len", type=int, default=256)
    bench_p.add_argument("--short-fraction", type=float, default=0.85)
    bench_p.add_argument("--repeats", type=int, default=11)
    bench_p.add_argument("--threshold", type=float, default=0.8)
    bench_p.add_argument("--seed", type=int, default=20261209)
    bench_p.add_argument("--output", help="Optional path to write the benchmark JSON report")
    bench_p.add_argument("--strict", action="store_true", help="Exit non-zero when the 0.8 gate fails")

    fuzz_p = sub.add_parser("fuzz", help="Ordering/empty-slot invariance fuzz and cross-corridor outage replay")
    fuzz_p.add_argument("--cases", type=int, default=12)
    fuzz_p.add_argument("--seed", type=int, default=20261209)
    fuzz_p.add_argument("--no-sample-replay", action="store_true")

    fault_p = sub.add_parser("fault-replay", help="Alias of fuzz: replay outage/order/empty-slot fault scenarios")
    fault_p.add_argument("--cases", type=int, default=12)
    fault_p.add_argument("--seed", type=int, default=20261209)
    fault_p.add_argument("--no-sample-replay", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    base_settings = PipelineSettings.from_env()
    if args.db_path:
        base_settings = PipelineSettings(
            db_path=Path(args.db_path),
            policy_path=base_settings.policy_path,
            baseline_path=base_settings.baseline_path,
            audit_export_path=base_settings.audit_export_path,
        )

    if args.command == "serve":
        server = create_http_server(host=args.host, port=args.port, settings=base_settings)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    pipeline = SnowplowFeaturePipeline(settings=base_settings)
    if args.command in {"demo", "run"}:
        print(json.dumps(pipeline.run_demo(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        print(json.dumps(pipeline.run_degraded_scenario(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "frame":
        t_data = json.loads(Path(args.telemetry).read_text(encoding="utf-8"))
        w_data = json.loads(Path(args.stations).read_text(encoding="utf-8"))
        infer_ts = args.infer_ts or t_data.get("infer_ts", "2026-01-18T06:30:00+08:00")
        res = pipeline.build_feature_frames(
            route_batches=t_data.get("route_batches", []),
            stations=w_data.get("stations", []),
            infer_ts=infer_ts,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "contract":
        if args.contract_action == "active":
            print(json.dumps(pipeline.get_active_contract().to_dict(), ensure_ascii=False, indent=2))
            return 0
        active = pipeline.get_active_contract()
        req = ContractPublishRequest(
            expected_version=args.expected_version,
            schema_generation=args.schema_generation,
            ood_energy_threshold=args.ood_threshold,
            temperature_scale=args.temperature,
            bin_edges={g: {k: list(v) for k, v in f.items()} for g, f in active.bin_edges.items()},
            operator_dag={k: list(v) for k, v in active.operator_dag.items()},
            author="cli_operator",
            note=args.note,
        )
        receipt = pipeline.publish_contract(req)
        print(json.dumps(receipt.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "probe":
        s_data = json.loads(Path(args.slices).read_text(encoding="utf-8"))
        report = pipeline.leak_probe.evaluate_slices(s_data.get("slices", []))
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "audit-export":
        receipt = pipeline.feat_audit.export_snapshot(args.output)
        print(json.dumps(receipt.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "audit-query":
        entries = pipeline.feat_audit.list_entries(
            limit=args.limit,
            event_type=args.event_type,
            contract_version=args.contract_version,
            dispatch_id=args.dispatch_id,
        )
        chain = pipeline.feat_audit.verify_chain()
        print(
            json.dumps(
                {
                    "chain_verification": chain.to_dict(),
                    "count": len(entries),
                    "entries": [e.to_dict() for e in entries],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "batch-plan":
        t_data = json.loads(Path(args.telemetry).read_text(encoding="utf-8"))
        plan = pipeline.plan_release_batches(
            t_data.get("route_batches", []),
            record_decisions=getattr(args, "record", False),
        )
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        from .plow_batch_packer.benchmark import (
            format_benchmark_text,
            run_mixed_length_benchmark,
        )

        report = run_mixed_length_benchmark(
            route_count=args.routes,
            short_len=args.short_len,
            long_len=args.long_len,
            short_fraction=args.short_fraction,
            repeats=args.repeats,
            threshold=args.threshold,
            seed=args.seed,
        )
        doc = report.to_dict()
        print(json.dumps(doc, ensure_ascii=False, indent=2))
        print(format_benchmark_text(report), file=sys.stderr)
        if args.output:
            Path(args.output).write_text(
                json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        if args.strict and not report.gate_passed:
            return 2
        return 0

    if args.command in {"fuzz", "fault-replay"}:
        from .invariance_replay import run_invariance_fuzz, run_batch_policy_order_check

        report = run_invariance_fuzz(
            cases=args.cases,
            seed=args.seed,
            include_sample_replay=not args.no_sample_replay,
        )
        policy_order = run_batch_policy_order_check(seed=args.seed)
        doc = report.to_dict()
        doc["batch_policy_order"] = policy_order
        print(json.dumps(doc, ensure_ascii=False, indent=2))
        return 0 if report.passed and policy_order["passed"] else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
