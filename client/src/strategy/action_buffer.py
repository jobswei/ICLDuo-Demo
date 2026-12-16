"""Action buffers for async inference strategies.

- StreamActionBuffer: linear overlap smoothing (from agilex_inference_openpi_rtc.py)
- NaiveActionBuffer: latency-aligned whole-chunk replacement, no blending
- EnsembleActionBuffer: ACT-style temporal ensembling over overlapping chunks
- StitchActionBuffer: SmoothRL-style step-anchored stitching, newest chunk wins
"""

from __future__ import annotations

import threading
from collections import deque

import numpy as np


class SyncBaselineTrace:
    """Per-step offset of executed actions vs the naive-sync baseline.

    Baseline semantics: every fetched chunk executed verbatim ("naive sync").
    Whatever the active strategy does instead — SYNC-EMA post-processing, linear
    overlap blending, ACT ensembling — shows up as the offset between the action
    actually published and the raw chunk that was current for that step. Plain
    sync execution measures ~0, so the curve doubles as a sanity check.

    Compared at the publish boundary (after robot-level gripper snap, before
    human gripper overrides), keyed by executed step so it lines up 1:1 with the
    open-loop pred series.

    The timeline segments by chunk tenure: a chunk recorded without an anchor
    takes over from the next executed step (blend buffers); a chunk recorded
    with an anchor owns the window from that step on (sync path, step-anchored
    buffers), letting earlier chunks keep serving steps before the anchor.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._raw: np.ndarray | None = None  # active baseline chunk [T, D]
        self._anchor: int | None = None  # step index _raw[0] aligns to
        self._pending: tuple[int | None, np.ndarray] | None = None  # (anchor|None, raw)
        self._rows: dict[int, list[float]] = {}  # step -> |executed - baseline|
        self._boundaries: list[int] = []  # anchor steps, for per-chunk markers

    def record_raw(self, chunk: np.ndarray, anchor: int | None = None) -> None:
        """Adopt ``chunk`` as the naive-sync baseline.

        anchor=None anchors it at the next executed step (blending buffers whose
        chunks are integrated mid-execution); an explicit anchor parks it until
        execution reaches that step.
        """
        if chunk is None or len(chunk) == 0:
            return
        raw = np.asarray(chunk, dtype=np.float32).copy()
        with self._lock:
            self._pending = (None if anchor is None else int(anchor), raw)

    def on_exec(self, step: int, action: np.ndarray) -> None:
        """Record the offset for the action published at ``step``."""
        with self._lock:
            pending = self._pending
            if pending is not None:
                pending_anchor, raw = pending
                if pending_anchor is None or step >= pending_anchor:
                    self._anchor = step if pending_anchor is None else pending_anchor
                    self._raw = raw
                    self._pending = None
                    if not self._boundaries or self._boundaries[-1] != self._anchor:
                        self._boundaries.append(self._anchor)
            if self._raw is None or self._anchor is None:
                return
            index = int(step) - self._anchor
            if not 0 <= index < len(self._raw):
                return
            row = np.asarray(action, dtype=np.float32).reshape(-1)
            base = self._raw[index]
            width = min(len(row), len(base))
            self._rows[int(step)] = np.abs(row[:width] - base[:width]).tolist()

    def snapshot_since(self, start: int) -> tuple[int, list, list]:
        """Rows (gaps=None) from ``start``, plus chunk boundaries >= start.

        History is retained (not trimmed) so a client that rewinds and re-polls
        from 0 still gets the full series; state is bounded by the run, which
        clear() empties.
        """
        with self._lock:
            keys = [k for k in self._rows if k >= start]
            if not keys:
                return start, [], [b for b in self._boundaries if b >= start]
            last = max(keys)
            rows = [self._rows.get(step) for step in range(start, last + 1)]
            boundaries = [b for b in self._boundaries if b >= start]
            return start, rows, boundaries

    def clear(self) -> None:
        """Drop the baseline and every recorded offset (run reset / rewind)."""
        with self._lock:
            self._raw = None
            self._anchor = None
            self._pending = None
            self._rows.clear()
            self._boundaries.clear()


class StreamActionBuffer:
    """Chunk buffer with latency trim and linear overlap smoothing.

    New chunks are integrated via integrate_new_chunk():
    1. Trim front by min(k, max_k) steps for latency compensation.
    2. Smooth overlap region: linearly blend old (100%->0%) with new (0%->100%).
    3. Append non-overlapping tail from the new chunk.
    4. Reset k counter to 0.

    Each pop_next_action() increments k (steps consumed since last chunk).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cur_chunk: deque[np.ndarray] = deque()
        self._k: int = 0
        self._last_action: np.ndarray | None = None
        self._revision: int = 0
        # Optional naive-sync baseline recorder (offset of blended execution
        # vs this chunk executed verbatim); attached by the runtime.
        self.baseline_trace: SyncBaselineTrace | None = None

    def integrate_new_chunk(
        self,
        actions_chunk: np.ndarray,
        max_k: int = 0,
        min_m: int = 8,
    ) -> None:
        """Integrate a new inference chunk with latency trim and linear overlap smoothing."""
        actions = np.asarray(actions_chunk, dtype=np.float32)
        if len(actions) == 0:
            return
        max_k = max(0, int(max_k))
        min_m = max(1, int(min_m))

        while True:
            with self._lock:
                revision = self._revision
                consumed = self._k
                old_list = list(self._cur_chunk)
                last_action = self._last_action

            drop_n = min(consumed, max_k)
            if drop_n >= len(actions):
                with self._lock:
                    if revision != self._revision:
                        continue
                    return
            new = actions[drop_n:].copy()
            consumed_seed = not old_list and last_action is not None
            if consumed_seed:
                assert last_action is not None
                old = np.repeat(last_action[np.newaxis, :], min_m, axis=0)
            elif old_list:
                old = np.stack(old_list)
                if len(old) < min_m:
                    padding = np.repeat(old[-1][np.newaxis, :], min_m - len(old), axis=0)
                    old = np.concatenate((old, padding), axis=0)
            else:
                combined = new
                prepared_chunk = deque(row.copy() for row in combined)
                with self._lock:
                    if revision != self._revision:
                        continue
                    self._cur_chunk = prepared_chunk
                    self._k = 0
                    self._revision += 1
                if self.baseline_trace is not None:
                    self.baseline_trace.record_raw(new)
                return

            overlap_len = min(len(old), len(new))
            old = old[: len(new)]
            if overlap_len == 1:
                old_weights = np.ones((1, 1), dtype=np.float32)
            else:
                old_weights = np.linspace(1.0, 0.0, overlap_len, dtype=np.float32)[:, np.newaxis]
            smoothed = old[:overlap_len] * old_weights + new[:overlap_len] * (1.0 - old_weights)
            combined = np.concatenate((smoothed, new[overlap_len:]), axis=0)
            prepared_chunk = deque(row.copy() for row in combined)
            with self._lock:
                if revision != self._revision:
                    continue
                self._cur_chunk = prepared_chunk
                self._k = 0
                if consumed_seed:
                    self._last_action = None
                self._revision += 1
            if self.baseline_trace is not None:
                self.baseline_trace.record_raw(new)
            return

    def pop_next_action(self) -> np.ndarray | None:
        """Pop and return next action; increment k. Returns None if empty."""
        with self._lock:
            if len(self._cur_chunk) == 0:
                return None
            if len(self._cur_chunk) == 1:
                self._last_action = np.asarray(self._cur_chunk[0], dtype=np.float32).copy()
            act = np.asarray(self._cur_chunk.popleft(), dtype=np.float32)
            self._k += 1
            self._revision += 1
            return act

    def has_actions(self) -> bool:
        """Return True if the current chunk still has actions to pop."""
        with self._lock:
            return len(self._cur_chunk) > 0

    def seed(self, action: np.ndarray) -> None:
        """Anchor the buffer to a known position, clearing all stale state."""
        with self._lock:
            self._cur_chunk.clear()
            self._k = 0
            self._last_action = np.asarray(action, dtype=np.float32).copy()
            self._revision += 1

    def reset(self) -> None:
        """Clear the buffer and all latency/smoothing state."""
        with self._lock:
            self._cur_chunk.clear()
            self._k = 0
            self._last_action = None
            self._revision += 1


class StitchActionBuffer:
    """Step-anchored chunk buffer with SmoothRL-style stitching, no blending.

    Chunks share the min(k, max_k) latency-trim convention of StreamActionBuffer
    (k = steps consumed since the last chunk, max_k = latency budget): the
    trimmed front is the committed region that elapsed during the chunk's own
    inference. The retained actions are anchored at absolute execution steps
    and each pop returns the action for the current step taken verbatim from
    the newest chunk covering it — predictions are never averaged. An on-time
    or late chunk (k >= max_k) takes over at the next step; an early chunk
    (k < max_k) is anchored at the budget point so the previous chunk keeps
    executing until then, the SmoothRL fixed-handover schedule — but only
    while an older chunk still covers the present; when nothing covers the
    current step the new chunk hands over immediately (a future-anchored
    chunk with nothing to bridge the gap would starve the control loop
    forever, e.g. at run start where k=0 and failed pops never advance it).
    When a new chunk is anchored, older chunks are truncated at its anchor
    (their remaining tail is the discarded region — superseded, never
    executed). A step no chunk covers pops None (hold position) rather than
    a blended or stale action.

    Reference: Gao et al., "SmoothRL: Online Reinforcement Learning During
    Asynchronous Execution", arXiv:2608.29768.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # (start_step, chunk) in arrival order; later chunks override earlier
        # ones wherever their [start, start + len) windows overlap.
        self._chunks: deque[tuple[int, np.ndarray]] = deque()
        self._step: int = 0  # absolute index of the next step to execute
        self._k: int = 0  # steps popped since the last integrated chunk
        self._last_action: np.ndarray | None = None
        # Optional naive-sync baseline recorder; the explicit anchor matches
        # the newest-covering-wins pop rule below.
        self.baseline_trace: SyncBaselineTrace | None = None

    def integrate_new_chunk(self, actions_chunk: np.ndarray, max_k: int = 0) -> None:
        """Anchor a new chunk at its latency-aligned step and supersede older tails."""
        if actions_chunk is None or len(actions_chunk) == 0:
            return
        actions = np.asarray(actions_chunk, dtype=np.float32)
        with self._lock:
            budget = max(0, int(max_k))
            drop_n = min(self._k, budget)
            if drop_n >= len(actions):
                return
            arrival = self._step
            # Latency budget schedule: chunks that arrive early (fewer than
            # max_k steps consumed) wait until the budget elapses; late chunks
            # hand over immediately at the current step.
            start = arrival + max(0, budget - self._k)
            if self._covering_locked(arrival) is None:
                # Nothing serves the current step — hand over now instead of
                # waiting out the budget, or the loop starves (start of run).
                start = min(start, arrival)
            retained = actions[drop_n:].copy()
            self._chunks.append((start, retained))
            self._k = 0
            self._truncate_locked()
        if self.baseline_trace is not None:
            # Baseline tenure = naive whole-chunk replacement: the new chunk
            # owns the stream from its ARRIVAL step, not from Stitch's deferred
            # handover — so the offset curve exposes how the fixed-handover
            # schedule deviates from immediate replacement.
            self.baseline_trace.record_raw(retained, anchor=arrival)

    def pop_next_action(self) -> np.ndarray | None:
        """Return the current step's action from the newest covering chunk; None to hold."""
        with self._lock:
            action = self._covering_locked(self._step)
            if action is None:
                return None
            action = np.asarray(action, dtype=np.float32).copy()
            self._step += 1
            self._k += 1
            self._last_action = action.copy()
            self._prune_locked()
            return action

    def has_actions(self) -> bool:
        """Return True if any stored chunk covers the current execution step."""
        with self._lock:
            return self._covering_locked(self._step) is not None

    def seed(self, action: np.ndarray) -> None:
        """Anchor the buffer to a known position, clearing all stale state."""
        with self._lock:
            self._chunks.clear()
            self._step = 0
            self._k = 0
            self._last_action = np.asarray(action, dtype=np.float32).copy()

    def reset(self) -> None:
        """Clear all stored chunks and latency state."""
        with self._lock:
            self._chunks.clear()
            self._step = 0
            self._k = 0
            self._last_action = None

    def _covering_locked(self, step: int) -> np.ndarray | None:
        """Return the action for ``step`` from the newest chunk covering it."""
        action: np.ndarray | None = None
        for start, chunk in self._chunks:
            if start <= step < start + len(chunk):
                action = chunk[step - start]
        return action

    def _truncate_locked(self) -> None:
        """Clip older chunks at the newest chunk's anchor (SmoothRL discarded region)."""
        newest_start = self._chunks[-1][0]
        stitched: deque[tuple[int, np.ndarray]] = deque()
        for start, chunk in list(self._chunks)[:-1]:
            end = min(start + len(chunk), newest_start)
            if start < end:
                stitched.append((start, chunk[: end - start]))
        stitched.append(self._chunks[-1])
        self._chunks = stitched

    def _prune_locked(self) -> None:
        """Drop chunks whose horizon no longer reaches the current step."""
        self._chunks = deque(
            chunk for chunk in self._chunks if chunk[0] + len(chunk[1]) > self._step
        )


class NaiveActionBuffer:
    """Chunk buffer with latency-aligned whole-chunk replacement, no blending.

    On each new chunk, the front is trimmed by min(k, max_k) steps to drop
    actions already consumed since the previous chunk arrived, then the trimmed
    chunk wholly replaces whatever remained in the buffer. There is no overlap
    smoothing — the executed trajectory jumps directly onto the newest chunk.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cur_chunk: deque[np.ndarray] = deque()
        self._k: int = 0
        self._last_action: np.ndarray | None = None
        # Optional naive-sync baseline recorder; whole-chunk replacement
        # corresponds to the naive baseline itself, so the offset isolates
        # strategy post-processing only.
        self.baseline_trace: SyncBaselineTrace | None = None

    def integrate_new_chunk(self, actions_chunk: np.ndarray, max_k: int = 0) -> None:
        """Replace the buffer with the new chunk after trimming min(k, max_k) stale front steps."""
        with self._lock:
            if actions_chunk is None or len(actions_chunk) == 0:
                return
            drop_n = min(self._k, max(0, int(max_k)))
            if drop_n >= len(actions_chunk):
                return
            retained = actions_chunk[drop_n:]
            self._cur_chunk = deque(
                np.asarray(a, dtype=np.float32).copy() for a in retained
            )
            self._k = 0
        if self.baseline_trace is not None:
            self.baseline_trace.record_raw(retained)

    def pop_next_action(self) -> np.ndarray | None:
        """Pop and return next action; increment k. Returns None if empty."""
        with self._lock:
            if len(self._cur_chunk) == 0:
                return None
            if len(self._cur_chunk) == 1:
                self._last_action = np.asarray(self._cur_chunk[0], dtype=np.float32).copy()
            act = np.asarray(self._cur_chunk.popleft(), dtype=np.float32)
            self._k += 1
            return act

    def has_actions(self) -> bool:
        """Return True if the current chunk still has actions to pop."""
        with self._lock:
            return len(self._cur_chunk) > 0

    def seed(self, action: np.ndarray) -> None:
        """Anchor the buffer to a known position, clearing all stale state."""
        with self._lock:
            self._cur_chunk.clear()
            self._k = 0
            self._last_action = np.asarray(action, dtype=np.float32).copy()

    def reset(self) -> None:
        """Clear the buffer and all latency state."""
        with self._lock:
            self._cur_chunk.clear()
            self._k = 0
            self._last_action = None


class EnsembleActionBuffer:
    """ACT-style temporal ensembling over overlapping predicted chunks.

    Reproduces the ACT inference-time aggregation: every chunk produced by the
    background loop is stored keyed by the global step its first action targets.
    To emit the action for the current execution step, all stored chunks whose
    horizon covers that step are gathered and combined with an exponentially
    decaying normalized weighted average, weighting the oldest surviving
    prediction most (weight exp(-m*i), i = age-rank among survivors).
    """

    def __init__(self, exp_weight_m: float = 0.01) -> None:
        self._lock = threading.Lock()
        self._m = max(0.0, float(exp_weight_m))
        # chunks pending integration this step, oldest-first by arrival
        self._chunks: deque[tuple[int, np.ndarray]] = deque()
        self._step: int = 0
        self._last_action: np.ndarray | None = None
        # Optional naive-sync baseline recorder; chunks are step-anchored like
        # Stitch, so the explicit anchor keeps newest-covering-wins semantics.
        self.baseline_trace: SyncBaselineTrace | None = None

    def integrate_new_chunk(self, actions_chunk: np.ndarray, max_k: int = 0) -> None:
        """Store a new chunk anchored at the current execution step for later ensembling.

        Args:
            actions_chunk: Fresh prediction, shape [T, action_dim].
            max_k: Unused; kept for a uniform buffer interface (latency is handled
                implicitly by the step-anchored overlap).
        """
        _ = max_k
        with self._lock:
            if actions_chunk is None or len(actions_chunk) == 0:
                return
            chunk = np.asarray(actions_chunk, dtype=np.float32).copy()
            anchor = self._step
            self._chunks.append((anchor, chunk))
            self._prune_locked()
        if self.baseline_trace is not None:
            self.baseline_trace.record_raw(chunk, anchor=anchor)

    def pop_next_action(self) -> np.ndarray | None:
        """Aggregate all chunks covering the current step, advance, and return the action."""
        with self._lock:
            preds = self._gather_locked(self._step)
            if not preds:
                return None
            n = len(preds)
            if n == 1:
                action = preds[0]
            else:
                w = np.exp(-self._m * np.arange(n, dtype=np.float32))
                w /= w.sum()
                action = np.tensordot(w, np.stack(preds, axis=0), axes=(0, 0)).astype(np.float32)
            self._step += 1
            self._last_action = action.copy()
            self._prune_locked()
            return action

    def has_actions(self) -> bool:
        """Return True if any stored chunk still covers the current step."""
        with self._lock:
            return bool(self._gather_locked(self._step))

    def seed(self, action: np.ndarray) -> None:
        """Anchor the buffer to a known position, clearing all stored chunks."""
        with self._lock:
            self._chunks.clear()
            self._step = 0
            self._last_action = np.asarray(action, dtype=np.float32).copy()

    def reset(self) -> None:
        """Clear all stored chunks and step state."""
        with self._lock:
            self._chunks.clear()
            self._step = 0
            self._last_action = None

    def _gather_locked(self, step: int) -> list[np.ndarray]:
        """Return predictions for ``step`` from every covering chunk, oldest chunk first."""
        preds: list[np.ndarray] = []
        for anchor, chunk in self._chunks:
            offset = step - anchor
            if 0 <= offset < len(chunk):
                preds.append(chunk[offset])
        return preds

    def _prune_locked(self) -> None:
        """Drop chunks whose horizon no longer reaches the current step."""
        while self._chunks:
            anchor, chunk = self._chunks[0]
            if anchor + len(chunk) <= self._step:
                self._chunks.popleft()
            else:
                break
