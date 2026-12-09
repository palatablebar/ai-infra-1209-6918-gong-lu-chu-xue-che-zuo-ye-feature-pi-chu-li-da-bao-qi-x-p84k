from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from .contracts import (
    FEATURE_VECTOR_DIMS,
    BucketedPackOutput,
    LengthBucketInfo,
    PackedBatchOutput,
    PackedRouteResult,
    RoutePackInput,
)


def coerce_route_inputs(
    routes: Iterable[RoutePackInput | dict[str, Any]],
) -> list[RoutePackInput]:
    return [
        r if isinstance(r, RoutePackInput) else RoutePackInput.from_mapping(r)
        for r in routes
    ]


def masked_shifted_softmax(
    logits: tuple[float, ...] | list[float],
    mask: tuple[int, ...] | list[int],
    temperature: float = 1.0,
) -> tuple[float, ...]:
    if len(logits) != len(mask):
        raise ValueError("logits and mask length mismatch")
    active_indices = [idx for idx, m in enumerate(mask) if m == 1 and math.isfinite(logits[idx])]
    if not active_indices:
        return tuple(0.0 for _ in logits)
    temp = max(float(temperature), 1e-6)
    max_val = max(logits[idx] / temp for idx in active_indices)
    exps = {idx: math.exp((logits[idx] / temp) - max_val) for idx in active_indices}
    denom = sum(exps.values())
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(active_indices))
        return tuple(uniform if idx in exps else 0.0 for idx in range(len(logits)))
    return tuple((exps[idx] / denom) if idx in exps else 0.0 for idx in range(len(logits)))


class PlowBatchPackerService:
    def __init__(self, feature_dim: int = FEATURE_VECTOR_DIMS, pad_value: float = 0.0) -> None:
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self._feature_dim = int(feature_dim)
        self._pad_value = float(pad_value)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def _normalize_row_vector(self, vec: tuple[float, ...]) -> tuple[float, ...]:
        padded = list(vec[: self._feature_dim])
        while len(padded) < self._feature_dim:
            padded.append(0.0)
        return tuple(float(x) for x in padded)

    def pack_and_reduce(
        self,
        routes: Iterable[RoutePackInput | dict[str, Any]],
        pad_value: float | None = None,
        temperature: float = 1.0,
    ) -> PackedBatchOutput:
        route_list = coerce_route_inputs(routes)
        if not route_list:
            return PackedBatchOutput(
                batch_size=0,
                max_seq_len=0,
                feature_dim=self._feature_dim,
                padded_tensor=(),
                mask_matrix=(),
                route_results=(),
            )

        effective_pad = self._pad_value if pad_value is None else float(pad_value)
        max_len = max((len(r.segment_vectors) for r in route_list), default=0)
        pad_vec = tuple(effective_pad for _ in range(self._feature_dim))

        padded_tensor: list[tuple[tuple[float, ...], ...]] = []
        mask_matrix: list[tuple[int, ...]] = []
        padded_logits_list: list[list[float]] = []

        for route in route_list:
            seq_vecs: list[tuple[float, ...]] = []
            seq_mask: list[int] = []
            seq_logits: list[float] = []
            raw_masks = route.segment_masks
            for idx, vec in enumerate(route.segment_vectors):
                norm_vec = self._normalize_row_vector(vec)
                m = 1 if (raw_masks is None or idx >= len(raw_masks) or raw_masks[idx] == 1) else 0
                if m == 1 and any(not math.isfinite(v) for v in norm_vec):
                    m = 0
                seq_vecs.append(norm_vec if m == 1 else pad_vec)
                seq_mask.append(m)
                prio = route.segment_priorities[idx] if idx < len(route.segment_priorities) else 0.0
                seq_logits.append(float(prio) if (m == 1 and math.isfinite(prio)) else effective_pad)
            while len(seq_vecs) < max_len:
                seq_vecs.append(pad_vec)
                seq_mask.append(0)
                seq_logits.append(effective_pad)
            padded_tensor.append(tuple(seq_vecs))
            mask_matrix.append(tuple(seq_mask))
            padded_logits_list.append(seq_logits)

        route_results: list[PackedRouteResult] = []
        for b_idx, route in enumerate(route_list):
            row_vecs = padded_tensor[b_idx]
            row_mask = mask_matrix[b_idx]
            row_logits = padded_logits_list[b_idx]
            valid_count = sum(row_mask)
            if valid_count == 0:
                zero_vec = tuple(0.0 for _ in range(self._feature_dim))
                route_results.append(
                    PackedRouteResult(
                        dispatch_id=route.dispatch_id,
                        valid_segments=0,
                        padded_length=max_len,
                        pooled_vector=zero_vec,
                        l2_norm=0.0,
                        attention_weights=tuple(0.0 for _ in range(max_len)),
                        all_masked=True,
                        reason_codes=("ALL_MASKED_ROUTE",),
                    )
                )
                continue

            weights = masked_shifted_softmax(row_logits, row_mask, temperature=temperature)
            pooled = [0.0 for _ in range(self._feature_dim)]
            for t_idx in range(max_len):
                if row_mask[t_idx] == 0:
                    continue
                w = weights[t_idx]
                vec = row_vecs[t_idx]
                for d_idx in range(self._feature_dim):
                    pooled[d_idx] += w * vec[d_idx]

            l2_norm = math.sqrt(sum(v * v for v in pooled))
            route_results.append(
                PackedRouteResult(
                    dispatch_id=route.dispatch_id,
                    valid_segments=valid_count,
                    padded_length=max_len,
                    pooled_vector=tuple(pooled),
                    l2_norm=l2_norm,
                    attention_weights=weights,
                    all_masked=False,
                    reason_codes=(),
                )
            )

        return PackedBatchOutput(
            batch_size=len(route_list),
            max_seq_len=max_len,
            feature_dim=self._feature_dim,
            padded_tensor=tuple(padded_tensor),
            mask_matrix=tuple(mask_matrix),
            route_results=tuple(route_results),
        )

    def max_batch_invariance_delta(
        self,
        routes: list[RoutePackInput],
        pad_value: float = 1e9,
        temperature: float = 1.0,
    ) -> float:
        if not routes:
            return 0.0
        batched = self.pack_and_reduce(routes, pad_value=pad_value, temperature=temperature)
        max_delta = 0.0
        for idx, route in enumerate(routes):
            single = self.pack_and_reduce([route], pad_value=pad_value, temperature=temperature)
            s_vec = single.route_results[0].pooled_vector
            b_vec = batched.route_results[idx].pooled_vector
            for x, y in zip(s_vec, b_vec):
                max_delta = max(max_delta, abs(x - y))
            max_delta = max(max_delta, abs(single.route_results[0].l2_norm - batched.route_results[idx].l2_norm))
        return max_delta

    def _reduce_route_in_bucket(
        self,
        route: RoutePackInput,
        effective_pad: float,
        bucket_len: int,
        temperature: float,
    ) -> tuple[PackedRouteResult, tuple[int, ...]]:
        """Reduce one route using only its own (bucket-length) positions.

        No global padding matrix is allocated: vectors/masks/logits are built
        and reduced per route, so peak memory scales with the route's own
        length plus the length-homogeneous bucket rather than B * global_max.
        """
        seq_vecs: list[tuple[float, ...]] = []
        seq_mask: list[int] = []
        seq_logits: list[float] = []
        raw_masks = route.segment_masks
        for idx, vec in enumerate(route.segment_vectors):
            norm_vec = self._normalize_row_vector(vec)
            m = 1 if (raw_masks is None or idx >= len(raw_masks) or raw_masks[idx] == 1) else 0
            if m == 1 and any(not math.isfinite(v) for v in norm_vec):
                m = 0
            seq_vecs.append(norm_vec)
            seq_mask.append(m)
            prio = route.segment_priorities[idx] if idx < len(route.segment_priorities) else 0.0
            seq_logits.append(float(prio) if (m == 1 and math.isfinite(prio)) else effective_pad)

        mask_row = tuple(seq_mask)
        valid_count = sum(seq_mask)
        if valid_count == 0:
            zero_vec = tuple(0.0 for _ in range(self._feature_dim))
            return (
                PackedRouteResult(
                    dispatch_id=route.dispatch_id,
                    valid_segments=0,
                    padded_length=bucket_len,
                    pooled_vector=zero_vec,
                    l2_norm=0.0,
                    attention_weights=tuple(0.0 for _ in range(bucket_len)),
                    all_masked=True,
                    reason_codes=("ALL_MASKED_ROUTE",),
                ),
                mask_row,
            )

        weights = masked_shifted_softmax(tuple(seq_logits), mask_row, temperature=temperature)
        pooled = [0.0 for _ in range(self._feature_dim)]
        for t_idx in range(len(seq_vecs)):
            if seq_mask[t_idx] == 0:
                continue
            w = weights[t_idx]
            vec = seq_vecs[t_idx]
            for d_idx in range(self._feature_dim):
                pooled[d_idx] += w * vec[d_idx]

        l2_norm = math.sqrt(sum(v * v for v in pooled))
        result = PackedRouteResult(
            dispatch_id=route.dispatch_id,
            valid_segments=valid_count,
            padded_length=bucket_len,
            pooled_vector=tuple(pooled),
            l2_norm=l2_norm,
            attention_weights=tuple(weights),
            all_masked=False,
            reason_codes=(),
        )
        return result, mask_row

    def pack_length_buckets(
        self,
        routes: Iterable[RoutePackInput | dict[str, Any]],
        pad_value: float | None = None,
        temperature: float = 1.0,
        groups: Sequence[Sequence[int]] | None = None,
    ) -> BucketedPackOutput:
        """Pack routes in length-homogeneous buckets.

        Unlike :meth:`pack_and_reduce`, short routes are never padded to the
        longest trajectory in the whole request: routes are split into exact
        sequence-length buckets (optionally inside caller-provided release
        groups) and each route is reduced over its own positions. Reduction is
        strictly per-row mask-aware, so every returned pooled vector / l2 norm
        is numerically identical to the global-padding path and route results
        stay in original input order. ``mask_matrix`` rows are ragged at each
        route's own length; ``max_seq_len`` reports the global maximum.
        """
        route_list = coerce_route_inputs(routes)
        if not route_list:
            return BucketedPackOutput(
                batch_size=0,
                max_seq_len=0,
                feature_dim=self._feature_dim,
                strategy="length_bucketed",
                mask_matrix=(),
                route_results=(),
                buckets=(),
                group_assignments=(),
            )

        effective_pad = self._pad_value if pad_value is None else float(pad_value)
        raw_lengths = [len(route.segment_vectors) for route in route_list]
        global_max = max(raw_lengths)

        group_of = [-1] * len(route_list)
        group_members: list[list[int]] = []
        if groups is None:
            group_members = [list(range(len(route_list)))]
        else:
            seen: set[int] = set()
            for gi, idxs in enumerate(groups):
                members = [int(i) for i in idxs]
                for i in members:
                    if i < 0 or i >= len(route_list):
                        raise ValueError(f"pack group index out of range: {i}")
                    if i in seen:
                        raise ValueError(f"pack group index {i} appears in multiple groups")
                    seen.add(i)
                    group_of[i] = gi
                group_members.append(members)
            for i in range(len(route_list)):
                if i not in seen:
                    group_of[i] = len(group_members)
                    group_members.append([i])
        for gi, members in enumerate(group_members):
            for i in members:
                if group_of[i] < 0:
                    group_of[i] = gi

        buckets: list[LengthBucketInfo] = []
        results_by_index: list[PackedRouteResult | None] = [None] * len(route_list)
        mask_rows_by_index: list[tuple[int, ...] | None] = [None] * len(route_list)
        bucket_id = 0
        for gi, members in enumerate(group_members):
            length_to_indices: dict[int, list[int]] = {}
            for i in sorted(members):
                length_to_indices.setdefault(raw_lengths[i], []).append(i)
            for seq_len in sorted(length_to_indices):
                indices = tuple(length_to_indices[seq_len])
                buckets.append(
                    LengthBucketInfo(
                        bucket_id=bucket_id,
                        group_index=gi,
                        seq_len=seq_len,
                        route_indices=indices,
                        dispatch_ids=tuple(route_list[i].dispatch_id for i in indices),
                    )
                )
                bucket_id += 1
                # Every route in an exact-length bucket shares seq_len, which is
                # also the padding length of this bucket (no cross-length padding).
                for i in indices:
                    result, mask_row = self._reduce_route_in_bucket(
                        route=route_list[i],
                        effective_pad=effective_pad,
                        bucket_len=seq_len,
                        temperature=temperature,
                    )
                    results_by_index[i] = result
                    mask_rows_by_index[i] = mask_row

        route_results = tuple(r for r in results_by_index if r is not None)
        mask_matrix = tuple(row for row in mask_rows_by_index if row is not None)
        strategy = "policy_grouped_length_bucketed" if groups is not None else "length_bucketed"
        return BucketedPackOutput(
            batch_size=len(route_list),
            max_seq_len=global_max,
            feature_dim=self._feature_dim,
            strategy=strategy,
            mask_matrix=mask_matrix,
            route_results=route_results,
            buckets=tuple(buckets),
            group_assignments=tuple(group_of),
        )

    def bucket_invariance_max_delta(
        self,
        routes: list[RoutePackInput],
        pad_value: float = 0.0,
        temperature: float = 1.0,
        groups: Sequence[Sequence[int]] | None = None,
    ) -> float:
        """Max |pooled/l2| delta between legacy global pack and bucketed pack."""
        if not routes:
            return 0.0
        legacy = self.pack_and_reduce(routes, pad_value=pad_value, temperature=temperature)
        bucketed = self.pack_length_buckets(
            routes, pad_value=pad_value, temperature=temperature, groups=groups
        )
        max_delta = 0.0
        for idx in range(len(routes)):
            a = legacy.route_results[idx]
            b = bucketed.route_results[idx]
            for x, y in zip(a.pooled_vector, b.pooled_vector):
                max_delta = max(max_delta, abs(x - y))
            max_delta = max(max_delta, abs(a.l2_norm - b.l2_norm))
        return max_delta
