from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


POLICY_RULE_SAME_CORRIDOR = "SAME_CORRIDOR_ALLOWED"
POLICY_RULE_SAME_REGION = "SAME_REGION_ALLOWED"
POLICY_RULE_REGION_GROUP = "COMPATIBLE_REGION_GROUP"
POLICY_RULE_EXPLICIT_CORRIDOR_PAIR = "EXPLICIT_CORRIDOR_PAIR"
POLICY_RULE_CROSS_CORRIDOR_OPEN = "CROSS_CORRIDOR_POLICY_OPEN"
POLICY_RULE_CROSS_CORRIDOR_DISABLED = "CROSS_CORRIDOR_DISABLED"
POLICY_RULE_FORBIDDEN_PAIR = "FORBIDDEN_CORRIDOR_PAIR"
POLICY_RULE_LENGTH_RATIO = "LENGTH_RATIO_EXCEEDED"
POLICY_RULE_CAPACITY = "BATCH_CAPACITY"
POLICY_RULE_SINGLETON_EMERGENCY = "EMERGENCY_SINGLETON_RELEASE"
POLICY_RULE_POLICY_DISABLED = "CO_BATCH_POLICY_DISABLED"
POLICY_RULE_SINGLE_ROUTE = "SINGLE_ROUTE_BATCH"


@dataclass(frozen=True)
class RouteReleaseDescriptor:
    """One scheduled route (a plow dispatch) as seen by the release gate."""

    dispatch_id: str
    corridor_id: str
    region_code: str = ""
    segment_count: int = 0
    priority: float = 0.0
    source_index: int = 0

    @classmethod
    def from_mapping(cls, raw: dict[str, Any], source_index: int = 0) -> "RouteReleaseDescriptor":
        return cls(
            dispatch_id=str(raw.get("dispatch_id", "")).strip(),
            corridor_id=str(raw.get("corridor_id", "")).strip(),
            region_code=str(raw.get("region_code", "")).strip(),
            segment_count=max(0, int(raw.get("segment_count", raw.get("segment_len", 0)) or 0)),
            priority=float(raw.get("priority", 0.0) or 0.0),
            source_index=int(raw.get("source_index", source_index)),
        )


@dataclass(frozen=True)
class PairCompatibility:
    left_dispatch_id: str
    right_dispatch_id: str
    left_corridor_id: str
    right_corridor_id: str
    allowed: bool
    rule_code: str
    reason_code: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "left_dispatch_id": self.left_dispatch_id,
            "right_dispatch_id": self.right_dispatch_id,
            "left_corridor_id": self.left_corridor_id,
            "right_corridor_id": self.right_corridor_id,
            "allowed": self.allowed,
            "rule_code": self.rule_code,
            "reason_code": self.reason_code,
            "detail": dict(self.detail),
        }


@dataclass(frozen=True)
class ReleaseBatch:
    batch_index: int
    batch_id: str
    source_indices: tuple[int, ...]
    dispatch_ids: tuple[str, ...]
    corridor_ids: tuple[str, ...]
    region_codes: tuple[str, ...]
    segment_counts: tuple[int, ...]
    min_segment_len: int
    max_segment_len: int
    total_segments: int
    governing_rule: str
    reason_code: str
    cross_corridor: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_index": self.batch_index,
            "batch_id": self.batch_id,
            "source_indices": list(self.source_indices),
            "dispatch_ids": list(self.dispatch_ids),
            "corridor_ids": list(self.corridor_ids),
            "region_codes": list(self.region_codes),
            "segment_counts": list(self.segment_counts),
            "min_segment_len": self.min_segment_len,
            "max_segment_len": self.max_segment_len,
            "total_segments": self.total_segments,
            "governing_rule": self.governing_rule,
            "reason_code": self.reason_code,
            "cross_corridor": self.cross_corridor,
        }


@dataclass(frozen=True)
class BatchReleasePlan:
    enabled: bool
    policy_hash: str
    batches: tuple[ReleaseBatch, ...]
    pair_evaluations: tuple[PairCompatibility, ...]
    denied_pairs: tuple[PairCompatibility, ...]
    rule_counts: dict[str, int]
    order_independent: bool = True

    @property
    def batch_index_by_dispatch(self) -> dict[str, int]:
        mapping: dict[str, int] = {}
        for batch in self.batches:
            for dispatch_id in batch.dispatch_ids:
                mapping[dispatch_id] = batch.batch_index
        return mapping

    def index_groups(self) -> tuple[tuple[int, ...], ...]:
        return tuple(batch.source_indices for batch in self.batches)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "policy_hash": self.policy_hash,
            "batch_count": len(self.batches),
            "order_independent": self.order_independent,
            "batches": [b.to_dict() for b in self.batches],
            "pair_evaluations": [p.to_dict() for p in self.pair_evaluations],
            "denied_pairs": [p.to_dict() for p in self.denied_pairs],
            "rule_counts": dict(self.rule_counts),
        }
