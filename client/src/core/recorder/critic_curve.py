"""Recorded critic scores, kept on their source clock until replay alignment."""

from __future__ import annotations

import copy
import json
import threading
import uuid
from pathlib import Path

import numpy as np

FORMAT = "eva_recorded_action_value_v2"


class CriticCurve:
    """Small scalar-only trace; never retains images or action tensors."""

    def __init__(self):
        self._lock = threading.Lock()
        self._recording = False
        self._samples = []
        self._indices = {}
        self._series_id = uuid.uuid4().hex

    def begin(self):
        with self._lock:
            self._samples = []
            self._indices = {}
            self._series_id = uuid.uuid4().hex
            self._recording = True

    @property
    def recording(self):
        with self._lock:
            return self._recording

    def append(self, timestamp, value, *, key, source="policy", **details):
        with self._lock:
            if not self._recording:
                return
            if not np.isfinite([timestamp, value]).all():
                raise ValueError("critic curve contains a nonfinite score/source time")
            sample = dict(
                timestamp=float(timestamp), value=float(value), source=source, details=details
            )
            if key in self._indices:
                self._samples[self._indices[key]] = sample
            else:
                self._indices[key] = len(self._samples)
                self._samples.append(sample)

    def series(self, since=0):
        with self._lock:
            samples = copy.deepcopy(self._samples[max(0, int(since)) :])
            return dict(
                format=FORMAT,
                series_id=self._series_id,
                n=len(self._samples),
                **{
                    key: [s[key] for s in samples]
                    for key in ("timestamp", "value", "source", "details")
                },
            )


def curve_path(dataset_dir, episode):
    return Path(dataset_dir) / "critic" / "chunk-000" / f"episode_{episode:06d}.json"


def write_curve(dataset_dir, episode, curve):
    """Called by the episode save worker before publishing saved metadata."""
    path = curve_path(dataset_dir, episode)
    if curve is None:
        # Replacing an episode must not expose the previous recording's scores.
        path.unlink(missing_ok=True)
        return
    if curve["format"] != FORMAT:
        raise ValueError("unknown critic curve format")
    raw = json.dumps(curve, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".json.tmp")
    pending.write_text(raw)
    pending.replace(path)


def read_curve(dataset_dir, episode, capture_time, timestamp, control_source):
    """Map source times onto retained video frames without crossing removed gaps.

    Raw samples stay intact in the sidecar. Scores outside the retained episode
    or inside a capture gap are omitted from playback, never snapped across it.
    """
    path = curve_path(dataset_dir, episode)
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    if raw["format"] != FORMAT:
        raise ValueError("unknown critic curve format")
    capture = np.asarray(capture_time, np.float64)
    times = np.asarray(timestamp, np.float64)
    if not len(capture) or len(capture) != len(times):
        raise ValueError("recorded critic requires the episode capture clock")
    if not np.isfinite(capture).all() or np.any(np.diff(capture) <= 0):
        raise ValueError("recorded critic requires increasing finite capture times")
    missing_reason = [None] * len(capture)
    for sample in raw.get("missing", []):
        missing_reason[int(sample["frame_index"])] = sample["reason"]
    segments = np.cumsum(
        [0]
        + [
            int(
                capture[i] - capture[i - 1] > 0.25
                or control_source[i] != control_source[i - 1]
                or (missing_reason[i] is None) != (missing_reason[i - 1] is None)
            )
            for i in range(1, len(capture))
        ]
    )
    out = dict(
        format=FORMAT,
        timestamp=[],
        value=[],
        source=[],
        capture_time=[],
        details=[],
        segment=[],
        frame_segment=segments.tolist(),
        versions=raw.get("versions", {}),
        semantics=raw.get("semantics", ""),
        missing=raw.get("missing", []),
        missing_reason=missing_reason,
    )
    order = np.argsort(raw["timestamp"], kind="stable")
    for i in order:
        t = float(raw["timestamp"][i])
        right = int(np.searchsorted(capture, t))
        if right < len(capture) and t == capture[right]:
            left = right
        else:
            left = right - 1
            if left < 0 or right >= len(capture) or segments[left] != segments[right]:
                continue
        playback = float(np.interp(t, capture[left : right + 1], times[left : right + 1]))
        out["timestamp"].append(playback)
        out["capture_time"].append(t)
        out["segment"].append(int(segments[left]))
        out["value"].append(raw["value"][i])
        out["source"].append(raw["source"][i])
        out["details"].append(raw["details"][i])
    out["n"] = len(out["value"])
    return out
