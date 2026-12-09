from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Sequence

from .contracts import (
    POLICY_RULE_CROSS_CORRIDOR_DISABLED,
    POLICY_RULE_CROSS_CORRIDOR_OPEN,
    POLICY_RULE_EXPLICIT_CORRIDOR_PAIR,
    POLICY_RULE_FORBIDDEN_PAIR,
    POLICY_RULE_LENGTH_RATIO,
    POLICY_RULE_POLICY_DISABLED,
    POLICY_RULE_REGION_GROUP,
    POLICY_RULE_SAME_CORRIDOR,
    POLICY_RULE_SAME_REGION,
    POLICY_RULE_SINGLE_ROUTE,
    BatchReleasePlan,
    PairCompatibility,
    ReleaseBatch,
    RouteReleaseDescriptor,
)


# Precedence used to summarise the governing rule of a multi-route batch.
_RULE_PRECEDENCE = {
    POLICY_RULE_EXPLICIT_CORRIDOR_PAIR: 0,
    POLICY_RULE_REGION_GROUP: 1,
    POLICY_RULE_SAME_REGION: 2,
    POLICY_RULE_SAME_CORRIDOR: 3,
    POLICY_RULE_CROSS_CORRIDOR_OPEN: 4,
}


class BatchReleasePolicyService:
    """System-side gate deciding which routes may be released in one batch.

    Rules are configuration driven (``configs/plow_feat_policy.json`` ->
    ``co_batch_policy``). Planning is deterministic and independent of the
    caller's input order: routes are placed by a canonical length/id order and
    every placement is checked against all existing batch members.
    """

    def __init__(
        self,
        policy: dict[str, Any] | None = None,
        corridor_regions: dict[str, str] | None = None,
    ) -> None:
        p = policy or {}
        self.enabled = bool(p.get("enabled", True))
        self.max_routes_per_batch = max(1, int(p.get("max_routes_per_batch", 64)))
        self.max_segments_per_batch = max(1, int(p.get("max_segments_per_batch", 4096)))
        self.max_length_ratio = max(1.0, float(p.get("max_length_ratio", 8.0)))
        self.allow_cross_corridor = bool(p.get("allow_cross_corridor", True))
        self.same_region_required = bool(p.get("same_region_required", False))
        raw_groups = p.get("compatible_region_groups") or []
        self.region_groups: tuple[tuple[str, ...], ...] = tuple(
            tuple(str(r).strip() for r in group if str(r).strip()) for group in raw_groups
        )
        self._region_group_of: dict[str, int] = {
            region: gi for gi, group in enumerate(self.region_groups) for region in group
        }
        self._allowed_corridor_pairs = {
            frozenset((str(a).strip(), str(b).strip()))
            for pair in (p.get("allowed_corridor_pairs") or [])
            for a, b in [tuple(pair)]
            if str(a).strip() and str(b).strip()
        }
        self._forbidden_corridor_pairs = {
            frozenset((str(a).strip(), str(b).strip()))
            for pair in (p.get("forbidden_corridor_pairs") or [])
            for a, b in [tuple(pair)]
            if str(a).strip() and str(b).strip()
        }
        self._corridor_regions = {str(k): str(v) for k, v in (corridor_regions or {}).items()}
        self.policy_hash = self._compute_hash()

    def _compute_hash(self) -> str:
        payload = {
            "enabled": self.enabled,
            "max_routes_per_batch": self.max_routes_per_batch,
            "max_segments_per_batch": self.max_segments_per_batch,
            "max_length_ratio": self.max_length_ratio,
            "allow_cross_corridor": self.allow_cross_corridor,
            "same_region_required": self.same_region_required,
            "compatible_region_groups": [list(g) for g in self.region_groups],
            "allowed_corridor_pairs": [sorted(p) for p in sorted(self._allowed_corridor_pairs, key=lambda x: sorted(x))],
            "forbidden_corridor_pairs": [sorted(p) for p in sorted(self._forbidden_corridor_pairs, key=lambda x: sorted(x))],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    def region_of(self, descriptor: RouteReleaseDescriptor) -> str:
        return descriptor.region_code or self._corridor_regions.get(descriptor.corridor_id, "")

    def evaluate_pair(
        self,
        left: RouteReleaseDescriptor,
        right: RouteReleaseDescriptor,
    ) -> PairCompatibility:
        detail: dict[str, Any] = {
            "left_segment_count": left.segment_count,
            "right_segment_count": right.segment_count,
            "max_length_ratio": self.max_length_ratio,
        }
        left_len = max(int(left.segment_count), 1)
        right_len = max(int(right.segment_count), 1)
        length_ratio = max(left_len, right_len) / float(min(left_len, right_len))
        detail["observed_length_ratio"] = round(length_ratio, 6)
        if length_ratio > self.max_length_ratio + 1e-9:
            return PairCompatibility(
                left.dispatch_id, right.dispatch_id,
                left.corridor_id, right.corridor_id,
                allowed=False,
                rule_code=POLICY_RULE_LENGTH_RATIO,
                reason_code=POLICY_RULE_LENGTH_RATIO,
                detail=detail,
            )

        if left.corridor_id and left.corridor_id == right.corridor_id:
            detail["region_code"] = self.region_of(left)
            return PairCompatibility(
                left.dispatch_id, right.dispatch_id,
                left.corridor_id, right.corridor_id,
                allowed=True,
                rule_code=POLICY_RULE_SAME_CORRIDOR,
                reason_code=POLICY_RULE_SAME_CORRIDOR,
                detail=detail,
            )

        pair_key = frozenset((left.corridor_id, right.corridor_id))
        if pair_key in self._forbidden_corridor_pairs:
            return PairCompatibility(
                left.dispatch_id, right.dispatch_id,
                left.corridor_id, right.corridor_id,
                allowed=False,
                rule_code=POLICY_RULE_FORBIDDEN_PAIR,
                reason_code=POLICY_RULE_FORBIDDEN_PAIR,
                detail=detail,
            )
        if pair_key in self._allowed_corridor_pairs:
            return PairCompatibility(
                left.dispatch_id, right.dispatch_id,
                left.corridor_id, right.corridor_id,
                allowed=True,
                rule_code=POLICY_RULE_EXPLICIT_CORRIDOR_PAIR,
                reason_code=POLICY_RULE_EXPLICIT_CORRIDOR_PAIR,
                detail=detail,
            )

        left_region = self.region_of(left)
        right_region = self.region_of(right)
        detail["left_region_code"] = left_region
        detail["right_region_code"] = right_region

        if self.same_region_required:
            if left_region and right_region and left_region == right_region:
                return PairCompatibility(
                    left.dispatch_id, right.dispatch_id,
                    left.corridor_id, right.corridor_id,
                    allowed=True,
                    rule_code=POLICY_RULE_SAME_REGION,
                    reason_code=POLICY_RULE_SAME_REGION,
                    detail=detail,
                )
            return PairCompatibility(
                left.dispatch_id, right.dispatch_id,
                left.corridor_id, right.corridor_id,
                allowed=False,
                rule_code=POLICY_RULE_CROSS_CORRIDOR_DISABLED,
                reason_code=POLICY_RULE_CROSS_CORRIDOR_DISABLED,
                detail=detail,
            )

        if not self.allow_cross_corridor:
            return PairCompatibility(
                left.dispatch_id, right.dispatch_id,
                left.corridor_id, right.corridor_id,
                allowed=False,
                rule_code=POLICY_RULE_CROSS_CORRIDOR_DISABLED,
                reason_code=POLICY_RULE_CROSS_CORRIDOR_DISABLED,
                detail=detail,
            )

        if left_region and right_region:
            left_group = self._region_group_of.get(left_region)
            right_group = self._region_group_of.get(right_region)
            if left_group is not None and left_group == right_group:
                return PairCompatibility(
                    left.dispatch_id, right.dispatch_id,
                    left.corridor_id, right.corridor_id,
                    allowed=True,
                    rule_code=POLICY_RULE_REGION_GROUP,
                    reason_code=POLICY_RULE_REGION_GROUP,
                    detail=detail,
                )
            if left_region == right_region:
                return PairCompatibility(
                    left.dispatch_id, right.dispatch_id,
                    left.corridor_id, right.corridor_id,
                    allowed=True,
                    rule_code=POLICY_RULE_SAME_REGION,
                    reason_code=POLICY_RULE_SAME_REGION,
                    detail=detail,
                )

        return PairCompatibility(
            left.dispatch_id, right.dispatch_id,
            left.corridor_id, right.corridor_id,
            allowed=True,
            rule_code=POLICY_RULE_CROSS_CORRIDOR_OPEN,
            reason_code=POLICY_RULE_CROSS_CORRIDOR_OPEN,
            detail=detail,
        )

    @staticmethod
    def _canonical_order(descriptors: Sequence[RouteReleaseDescriptor]) -> list[int]:
        return sorted(
            range(len(descriptors)),
            key=lambda i: (
                -max(int(descriptors[i].segment_count), 0),
                descriptors[i].dispatch_id or f"__idx_{i}",
                i,
            ),
        )

    def plan_batches(
        self,
        routes: Iterable[RouteReleaseDescriptor | dict[str, Any]],
    ) -> BatchReleasePlan:
        descriptors = [
            r if isinstance(r, RouteReleaseDescriptor) else RouteReleaseDescriptor.from_mapping(r, idx)
            for idx, r in enumerate(routes)
        ]
        if not descriptors:
            return BatchReleasePlan(
                enabled=self.enabled,
                policy_hash=self.policy_hash,
                batches=(),
                pair_evaluations=(),
                denied_pairs=(),
                rule_counts={},
            )

        if not self.enabled:
            batches = tuple(
                self._build_batch(
                    batch_index=i,
                    positions=(i,),
                    descriptors=descriptors,
                    governing_rule=POLICY_RULE_POLICY_DISABLED,
                    reason_code=POLICY_RULE_POLICY_DISABLED,
                )
                for i in range(len(descriptors))
            )
            return BatchReleasePlan(
                enabled=False,
                policy_hash=self.policy_hash,
                batches=batches,
                pair_evaluations=(),
                denied_pairs=(),
                rule_counts={POLICY_RULE_POLICY_DISABLED: len(batches)},
            )

        pair_cache: dict[tuple[int, int], PairCompatibility] = {}
        consulted: list[PairCompatibility] = []
        denied_unique: dict[tuple[str, str], PairCompatibility] = {}

        def pair(i: int, j: int) -> PairCompatibility:
            key = (min(i, j), max(i, j))
            cached = pair_cache.get(key)
            if cached is None:
                cached = self.evaluate_pair(descriptors[key[0]], descriptors[key[1]])
                pair_cache[key] = cached
                consulted.append(cached)
                if not cached.allowed:
                    denied_unique[key] = cached
            return cached

        member_batches: list[list[int]] = []
        for pos in self._canonical_order(descriptors):
            candidate = descriptors[pos]
            placed = False
            for batch_positions in member_batches:
                if len(batch_positions) >= self.max_routes_per_batch:
                    continue
                batch_segments = sum(max(descriptors[m].segment_count, 0) for m in batch_positions)
                if batch_segments + max(candidate.segment_count, 0) > self.max_segments_per_batch:
                    continue
                compatible = True
                for member_pos in batch_positions:
                    decision = pair(pos, member_pos)
                    if not decision.allowed:
                        compatible = False
                        break
                if compatible:
                    batch_positions.append(pos)
                    placed = True
                    break
            if not placed:
                member_batches.append([pos])

        batches: list[ReleaseBatch] = []
        rule_counts: dict[str, int] = {}
        for batch_index, positions in enumerate(member_batches):
            ordered_positions = tuple(sorted(positions))
            governing_rule, reason_code = self._governing_rule(ordered_positions, descriptors, pair)
            batch = self._build_batch(
                batch_index=batch_index,
                positions=ordered_positions,
                descriptors=descriptors,
                governing_rule=governing_rule,
                reason_code=reason_code,
            )
            batches.append(batch)
            rule_counts[governing_rule] = rule_counts.get(governing_rule, 0) + 1

        return BatchReleasePlan(
            enabled=True,
            policy_hash=self.policy_hash,
            batches=tuple(batches),
            pair_evaluations=tuple(consulted),
            denied_pairs=tuple(denied_unique.values()),
            rule_counts=rule_counts,
            order_independent=True,
        )

    def _governing_rule(
        self,
        positions: Sequence[int],
        descriptors: Sequence[RouteReleaseDescriptor],
        pair: Any,
    ) -> tuple[str, str]:
        if len(positions) == 1:
            return POLICY_RULE_SINGLE_ROUTE, POLICY_RULE_SINGLE_ROUTE
        rules: list[str] = []
        for a_idx in range(len(positions)):
            for b_idx in range(a_idx + 1, len(positions)):
                decision = pair(positions[a_idx], positions[b_idx])
                if decision.allowed:
                    rules.append(decision.rule_code)
        if not rules:
            return POLICY_RULE_SINGLE_ROUTE, POLICY_RULE_SINGLE_ROUTE
        governing = min(rules, key=lambda rule: _RULE_PRECEDENCE.get(rule, 99))
        return governing, governing

    @staticmethod
    def _build_batch(
        batch_index: int,
        positions: tuple[int, ...],
        descriptors: Sequence[RouteReleaseDescriptor],
        governing_rule: str,
        reason_code: str,
    ) -> ReleaseBatch:
        members = [descriptors[i] for i in positions]
        counts = tuple(max(int(m.segment_count), 0) for m in members)
        corridors = tuple(m.corridor_id for m in members)
        regions = tuple(m.region_code for m in members)
        return ReleaseBatch(
            batch_index=batch_index,
            batch_id=f"RB-{batch_index:04d}",
            source_indices=tuple(int(i) for i in positions),
            dispatch_ids=tuple(m.dispatch_id for m in members),
            corridor_ids=corridors,
            region_codes=regions,
            segment_counts=counts,
            min_segment_len=min(counts, default=0),
            max_segment_len=max(counts, default=0),
            total_segments=sum(counts),
            governing_rule=governing_rule,
            reason_code=reason_code,
            cross_corridor=len(set(corridors)) > 1,
        )
