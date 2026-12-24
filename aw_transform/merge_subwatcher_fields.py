import heapq
import logging
from copy import deepcopy
from datetime import datetime, timedelta
from typing import List, Tuple

from aw_core.models import Event

logger = logging.getLogger(__name__)

_IMMUTABLE_TYPES = frozenset((str, int, float, bool, bytes, type(None)))
_ZERO = timedelta(0)

# (start, end, sub_index, event) — sub_index preserves sub_sorted tie-breaking
_SubSpan = Tuple[datetime, datetime, int, Event]


def _copy_event(event: Event) -> Event:
    """Copy an event one level deep: new Event and new ``data`` dict.

    Only top-level ``data`` keys are assigned below, so nested values can be
    shared; mutable values injected from subwatcher events are still
    deep-copied.
    """
    return Event(
        id=event.id,
        timestamp=event.timestamp,
        duration=event.duration,
        data=dict(event.data),
    )


def _pick_best_sub(spans: List[_SubSpan]) -> Event:
    """Pick the sub that should win on a shared slice.

    Later subwatcher events supersede older overlapping pulses; ties on
    timestamp are broken by the later end (longer coverage wins), and ties on
    both keep the earlier event in input order.
    """
    best_start, best_end, best_idx, best_sub = spans[0]
    for start, end, idx, sub in spans[1:]:
        if start > best_start or (
            start == best_start
            and (end > best_end or (end == best_end and idx < best_idx))
        ):
            best_start, best_end, best_idx, best_sub = start, end, idx, sub
    return best_sub


def _inject_keys(
    target_data: dict,
    sub_data: dict,
    keys: List[str],
    conflict: str,
) -> None:
    base_wins = conflict == "base_wins"
    for key in keys:
        if key in sub_data:
            if base_wins and key in target_data:
                continue
            val = sub_data[key]
            target_data[key] = val if type(val) in _IMMUTABLE_TYPES else deepcopy(val)


def merge_subwatcher_fields(
    base_events: List[Event],
    subwatcher_events: List[Event],
    keys: List[str],
    conflict: str = "base_wins",
) -> List[Event]:
    """
    Split each event in *base_events* on overlapping subwatcher boundaries and
    copy the named *keys* from the matching subwatcher event into each segment's
    ``data`` dict.

    Unlike the ``concat`` workaround, this does not fabricate extra duration.
    App/title/duration aggregations stay correct because the output still covers
    exactly the same total time as *base_events*; only the segmentation changes
    where subwatcher fields actually change.

    This is the backend primitive that lets every client (webui, native UIs,
    exporters) categorize by subwatcher fields (browser ``url``/``$domain``;
    editor ``project``/``file``/``language``) without bespoke per-watcher
    client-side code.

    Args:
        base_events: The canonical window/afk-filtered stream to enrich.
        subwatcher_events: Events from a subwatcher bucket (e.g. aw-watcher-vim,
            aw-watcher-web).  Should already be clipped via
            ``filter_period_intersect`` before passing here.
        keys: Which keys to copy from the subwatcher event into the base event.
            Keys already present in the base event are left untouched when
            ``conflict="base_wins"`` (default).
        conflict: ``"base_wins"`` (default) — base event's existing keys are
            never overwritten; subwatcher fields are purely additive.
            ``"sub_wins"`` — subwatcher fields overwrite base fields.

    Returns:
        A new list of base event segments with subwatcher fields injected.
        Events in *base_events* that have no overlapping subwatcher event are
        returned with their original data unchanged.

    Example::

        window_events = query_bucket(bid_window)
        editor_events = flood(query_bucket(bid_editor))
        editor_events = filter_period_intersect(editor_events, window_events)
        window_events = merge_subwatcher_fields(
            window_events, editor_events, ["project", "file", "language"]
        )
        # Now categorize(window_events, ...) can match on "project"/"file"

    Note on overlap:
        Base events are split at the clipped subwatcher boundaries so each
        output segment only carries the subwatcher fields that were actually
        present during that slice of time. If multiple subwatcher events cover
        the same slice, the most recent one wins so a later transition does not
        get smeared backward by an older, longer pulse.
    """
    if conflict not in ("base_wins", "sub_wins"):
        raise ValueError(
            f"conflict must be 'base_wins' or 'sub_wins', got {conflict!r}"
        )
    if not base_events:
        return []
    if not subwatcher_events or not keys:
        return [_copy_event(e) for e in base_events]

    # Only positive-duration subwatcher events can cover an instant or a
    # positive-duration slice of a base event. Sort once by start time;
    # Timsort stability plus original index keeps deterministic tie-breaking.
    subs: List[_SubSpan] = [
        (sub.timestamp, sub.timestamp + sub.duration, idx, sub)
        for idx, sub in enumerate(subwatcher_events)
        if sub.duration > _ZERO
    ]
    if not subs:
        return [_copy_event(e) for e in base_events]
    subs.sort(key=lambda item: item[0])
    n_subs = len(subs)

    # Sweep base events in ascending start order so each subwatcher event
    # enters and leaves the active set once, then emit segments in the original
    # order of base_events.
    n_base = len(base_events)
    base_order = sorted(range(n_base), key=lambda i: base_events[i].timestamp)
    segments_by_base: List[List[Event]] = [[] for _ in range(n_base)]

    # Min-heap of (end, sub_idx, start, sub) for subs with start <= b0 < end
    active: List[Tuple[datetime, int, datetime, Event]] = []
    sub_i = 0

    for base_idx in base_order:
        base = base_events[base_idx]
        b0 = base.timestamp
        b_dur = base.duration
        if b_dur < _ZERO:
            segments_by_base[base_idx] = [_copy_event(base)]
            continue
        b1 = b0 + b_dur

        while sub_i < n_subs and subs[sub_i][0] <= b0:
            s0, s1, s_idx, sub = subs[sub_i]
            sub_i += 1
            if s1 > b0:
                heapq.heappush(active, (s1, s_idx, s0, sub))

        while active and active[0][0] <= b0:
            heapq.heappop(active)

        if b_dur == _ZERO:
            # A zero-duration base event has no slice for boundaries to split;
            # preserve it enriched with the winning active sub covering b0.
            if not active:
                segments_by_base[base_idx] = [_copy_event(base)]
            else:
                best_sub = _pick_best_sub(
                    [(s0, s1, s_idx, sub) for s1, s_idx, s0, sub in active]
                )
                enriched = _copy_event(base)
                _inject_keys(enriched.data, best_sub.data, keys, conflict)
                segments_by_base[base_idx] = [enriched]
            continue

        has_future = sub_i < n_subs and subs[sub_i][0] < b1
        if not active and not has_future:
            segments_by_base[base_idx] = [_copy_event(base)]
            continue

        # Common fast path: one active sub covers the whole base event and no
        # other sub starts inside it.
        if not has_future and len(active) == 1 and active[0][0] >= b1:
            enriched = _copy_event(base)
            _inject_keys(enriched.data, active[0][3].data, keys, conflict)
            segments_by_base[base_idx] = [enriched]
            continue

        overlapping: List[_SubSpan] = [
            (s0, s1, s_idx, sub) for s1, s_idx, s0, sub in active
        ]
        if len(overlapping) > 1:
            overlapping.sort(key=lambda item: item[0])

        j = sub_i
        while j < n_subs and subs[j][0] < b1:
            overlapping.append(subs[j])
            j += 1

        boundaries = {b0, b1}
        for s0, s1, _, _ in overlapping:
            if s0 > b0:
                boundaries.add(s0)
            if s1 < b1:
                boundaries.add(s1)
        boundary_points = sorted(boundaries)

        base_segments: List[Event] = []
        seg_active: List[_SubSpan] = []
        ov_i = 0
        n_ov = len(overlapping)
        base_id = base.id
        base_data = base.data

        for seg_idx in range(len(boundary_points) - 1):
            start = boundary_points[seg_idx]
            end = boundary_points[seg_idx + 1]

            if seg_active:
                seg_active = [span for span in seg_active if span[1] >= end]
            while ov_i < n_ov and overlapping[ov_i][0] <= start:
                if overlapping[ov_i][1] >= end:
                    seg_active.append(overlapping[ov_i])
                ov_i += 1

            data = dict(base_data)
            if seg_active:
                best_sub = (
                    seg_active[0][3]
                    if len(seg_active) == 1
                    else _pick_best_sub(seg_active)
                )
                _inject_keys(data, best_sub.data, keys, conflict)

            enriched = Event(
                id=base_id,
                timestamp=start,
                duration=end - start,
                data=data,
            )
            if (
                base_segments
                and base_segments[-1].timestamp + base_segments[-1].duration
                == enriched.timestamp
                and base_segments[-1].data == enriched.data
            ):
                base_segments[-1].duration += enriched.duration
            else:
                base_segments.append(enriched)

        segments_by_base[base_idx] = base_segments

    result: List[Event] = []
    for segs in segments_by_base:
        result.extend(segs)
    return result
