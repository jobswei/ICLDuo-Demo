"""Post-recording Q evaluation under each source instant's installed critic.

Only the source-time version timeline is captured during control. Real H8
windows (including human/mixed controls) are evaluated by the save worker.
"""

from __future__ import annotations

import copy
import hashlib
import threading

import numpy as np
import websockets.sync.client
from openpi_client import msgpack_numpy

from core.recorder.critic_curve import CriticCurve

PROTOCOL = "expo_recorded_action_value_v2"


class RecordedCriticCurve:
    def __init__(self, host, port, metadata):
        if metadata["protocol"] != PROTOCOL or metadata["horizon"] != 8:
            raise ValueError("EXPO client requires versioned recorded-action critic support")
        self.host, self.port, self.metadata = host, port, copy.deepcopy(metadata)
        self.lock = threading.Lock()
        self.current = dict(metadata["version"])
        self.recording = False
        self.empty = CriticCurve()

    def begin(self):
        self.discard()
        started = self._control("begin")
        with self.lock:
            self.initial = dict(started["version"])
            self.token = started["token"]
            self.timeline = []
            self.recording = True
            self.empty.begin()

    def _control(self, operation):
        with websockets.sync.client.connect(
            f"ws://{self.host}:{self.port}/critic-curve", compression=None, max_size=None
        ) as ws:
            metadata = msgpack_numpy.unpackb(ws.recv())
            if metadata["protocol"] != PROTOCOL:
                raise ValueError("recorded critic endpoint protocol changed")
            request = dict(operation=operation)
            if operation != "begin":
                request["token"] = self.token
            ws.send(msgpack_numpy.Packer().pack(request))
            result = msgpack_numpy.unpackb(ws.recv())
            if "error" in result:
                raise RuntimeError(result["error"])
            return result

    def bind(self, timestamp, version):
        with self.lock:
            self.current = dict(version)
            if self.recording:
                self.timeline.append(dict(capture_time=float(timestamp), version=dict(version)))

    def series(self, since=0):
        # Candidate scores are never presented as recorded action values.
        return self.empty.series(since)

    def evaluator(self, config, robot, barrier, *, action_key, state_key):
        with self.lock:
            if not self.recording:
                raise ValueError("no active recorded critic timeline")
            initial = dict(self.initial)
        # An ordered fence on the primary request socket also covers a late
        # inference reply. The server's source ledger is authoritative.
        frozen = barrier(self.token)
        if not frozen["frozen"] or frozen["initial"] != initial:
            raise ValueError("recorded critic source timeline fence differs from this recording")
        timeline = copy.deepcopy(dict(initial=frozen["initial"], timeline=frozen["timeline"]))
        self.recording = False
        return RecordedCurveJob(
            self.host, self.port, self.metadata, timeline, self.token, config, robot,
            action_key=action_key, state_key=state_key,
        )

    def discard(self):
        if self.recording:
            self._control("freeze")
            self._control("finish")
            self.recording = False


class RecordedCurveJob:
    def __init__(self, host, port, metadata, timeline, token, config, robot, *, action_key, state_key):
        self.endpoint = f"ws://{host}:{port}/critic-curve"
        self.metadata, self.timeline = copy.deepcopy(metadata), timeline
        self.token = token
        self.config, self.robot = copy.deepcopy(config), robot
        self.action_key, self.state_key = action_key, state_key

    def __call__(self, columns, videos, task):
        from core.app.handlers.imaging import prepare_compressed_image, prepare_image
        from core.config import resolve_video_key
        from core.types import CollectionRawImage

        meta, cfg = self.metadata, self.config
        times = np.asarray(columns["capture_time"], np.float64)
        n, h = len(times), meta["horizon"]
        if not n or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("recorded action values require the actual increasing capture clock")
        # The recorder writes action.qpos/action.eef independently of the
        # deployment dataset reader's action alias. Use its explicit schema.
        actions = np.asarray(columns[self.action_key], np.float32)
        raw_states = np.asarray(columns[self.state_key], np.float32)
        sources = columns["control_source"]
        cameras = meta["camera_keys"]
        camera_videos = {
            k: videos[resolve_video_key(cfg.transport.dataset_keys, k)] for k in cameras
        }
        if any(len(values) != n for values in camera_videos.values()):
            raise ValueError("recorded critic camera/frame count mismatch")
        events = sorted(self.timeline["timeline"], key=lambda x: x["capture_time"])
        event_times = np.asarray([event["capture_time"] for event in events])
        frame_versions = []
        for timestamp in times:
            i = int(np.searchsorted(event_times, timestamp, side="right")) - 1
            frame_versions.append(events[i]["version"] if i >= 0 else self.timeline["initial"])
        segments = np.asarray(columns.get('source_segment_id', np.zeros(n, np.int64)))
        valid = np.asarray(columns.get('observation.images_valid', np.ones(n, bool)), bool)
        breaks = (np.diff(times) > meta['max_interval_s']) | (np.diff(segments) != 0) | ~valid[:-1] | ~valid[1:]
        starts = np.maximum.accumulate(np.r_[0, np.where(breaks, np.arange(1, n), 0)])
        features, states = [], []
        packer = msgpack_numpy.Packer()

        def exchange(ws, request):
            ws.send(packer.pack(request))
            result = msgpack_numpy.unpackb(ws.recv())
            if "error" in result:
                raise RuntimeError("recorded action value evaluation failed: " + result["error"])
            return result

        curve = CriticCurve()
        curve.begin()
        versions, missing = {}, []
        with websockets.sync.client.connect(self.endpoint, compression=None, max_size=None) as ws:
            handshake = msgpack_numpy.unpackb(ws.recv())
            # Every saved window requires the frozen input contract declared
            # by the execution connection that captured its version timeline.
            for key in (
                "protocol",
                "horizon",
                "history_stride",
                "max_interval_s",
                "camera_keys",
                "frame_batch",
            ):
                if handshake[key] != meta[key]:
                    raise ValueError("recorded critic endpoint contract changed: " + key)
            for lo in range(0, n, meta["frame_batch"]):
                observations = []
                for frame in range(lo, min(lo + meta["frame_batch"], n)):
                    images = {}
                    for key in cameras:
                        value = camera_videos[key][frame].value
                        if isinstance(value, CollectionRawImage) and value.encoded is not None:
                            images[key] = prepare_compressed_image(
                                value.encoded,
                                cfg.transport.convert_bgr_to_rgb,
                                cfg.transport.image_height,
                                cfg.transport.image_width,
                                resize_pad=cfg.transport.resize_pad,
                                image_layout=cfg.transport.image_layout,
                            )
                        else:
                            image = (
                                value.decode() if isinstance(value, CollectionRawImage) else value
                            )
                            images[key] = prepare_image(
                                image,
                                cfg.transport.convert_bgr_to_rgb,
                                cfg.transport.image_height,
                                cfg.transport.image_width,
                                resize_pad=cfg.transport.resize_pad,
                                image_layout=cfg.transport.image_layout,
                            )
                        if isinstance(value, CollectionRawImage):
                            value.release_decoded()
                    observations.append(
                        self.robot.build_observation(
                            images=images, state=raw_states[frame], prompt=task
                        )
                    )
                encoded = exchange(
                    ws, dict(operation="encode", token=self.token, observations=observations)
                )
                features.extend(encoded["features"])
                states.extend(encoded["states"])
            features, states = np.asarray(features, np.float32), np.asarray(states, np.float32)
            pools = {}
            for frame in range(n):
                if frame + h >= n:
                    missing.append(dict(frame_index=frame, reason="incomplete_observed_H8"))
                elif (not valid[frame:frame+h+1].all() or breaks[frame:frame+h].any()
                      or (starts[frame] > 0 and frame-meta['history_stride'] < starts[frame])):
                    missing.append(dict(frame_index=frame, reason="capture_time_gap"))
                else:
                    pools.setdefault(frame_versions[frame]["version_id"], []).append(frame)
            for version_id, frames in pools.items():
                for lo in range(0, len(frames), meta["frame_batch"]):
                    indices = np.asarray(frames[lo : lo + meta["frame_batch"]])
                    history = np.maximum(indices - meta["history_stride"], starts[indices])
                    result = exchange(
                        ws,
                        dict(
                            operation="score",
                            token=self.token,
                            version_id=version_id,
                            features=np.stack([features[history], features[indices]], axis=1),
                            states=states[indices],
                            actions=np.stack([actions[i : i + h] for i in indices]),
                        ),
                    )
                    version = result["version"]
                    if version["version_id"] != version_id:
                        raise ValueError("recorded critic returned the wrong temporal version")
                    versions[version_id] = version
                    for frame, sample in zip(indices, result["samples"], strict=True):
                        frame = int(frame)
                        if not sample["valid"]:
                            missing.append(dict(frame_index=frame, reason=sample["reason"]))
                            continue
                        window = np.ascontiguousarray(actions[frame : frame + h])
                        curve.append(
                            times[frame],
                            sample["value"],
                            key=str(frame),
                            source=sources[frame],
                            frame_index=frame,
                            critic_version_id=version_id,
                            q_step=version["step"],
                            q_sha256=version["q_sha256"],
                            executed_steps=h,
                            actions_sha256=hashlib.sha256(window.tobytes()).hexdigest(),
                            window_control_source=list(sources[frame : frame + h]),
                            score_kind="online_twin_q_min",
                            meaning="recorded_action_value",
                        )
        result = curve.series()
        order = np.argsort(result["timestamp"], kind="stable")
        for key in ("timestamp", "value", "source", "details"):
            result[key] = [result[key][i] for i in order]
        result.update(
            versions=versions,
            version_timeline=self.timeline,
            missing=missing,
            total_frames=n,
            semantics="Q_at_source_time_of_real_recorded_H8",
            critic_network="online_q",
            aggregation="min_Q1_Q2",
            pixel_source="aligned_raw_recording_before_video_encoding",
            feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
        )
        return result

    def complete(self):
        """Release temporary versions only after the curve file is durably saved."""
        with websockets.sync.client.connect(self.endpoint, compression=None, max_size=None) as ws:
            metadata = msgpack_numpy.unpackb(ws.recv())
            if metadata["protocol"] != PROTOCOL:
                raise ValueError("recorded critic endpoint protocol changed")
            ws.send(msgpack_numpy.Packer().pack(dict(operation="finish", token=self.token)))
            result = msgpack_numpy.unpackb(ws.recv())
            if "error" in result:
                raise RuntimeError(result["error"])
