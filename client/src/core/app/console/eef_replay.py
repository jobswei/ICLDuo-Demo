"""Read-only EEF replay of measured joints and acknowledged EXPO joint plans.

No model inference, GPU work or synthetic counterfactual execution. Base/edit
curves use the same recorded decision and physical source clock. Legacy episode
association by capture-time overlap is reported explicitly in the response.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from core.app.console.c8_eef_source import C8Sources, _metadata
from core.app.console.dense_h8_replay import DenseH8ReplaySource
from core.utils.lerobot import LeRobotDatasetIO
from robots.utils import UrdfScene


class EefReplay:
    def __init__(self, robot, config):
        self.robot = robot
        self.config = config
        self.scene = UrdfScene(robot)
        self.lock = threading.RLock()
        self.cache = OrderedDict()
        self.event_key = None
        self.events = []
        self.c8_sources = C8Sources()

    def _xyz(self, joints):
        values = np.asarray(joints, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 14 or not np.isfinite(values).all():
            raise ValueError("EEF replay requires finite R1 Lite 14-D joint positions")
        if self.robot.name != "r1_lite":
            raise ValueError("EEF replay currently supports the R1 Lite URDF joint contract")
        links = tuple(self.robot.EEF_LINKS.values())
        result = dict(left=[], right=[])
        for q in values:
            poses = self.scene.link_transforms(q, {"body": links})
            for side, link in zip(("left", "right"), links, strict=True):
                result[side].append(np.asarray(poses[link])[:3, 3].tolist())
        return result

    def _events(self, spool):
        root = spool / "episode_events"
        directories = sorted(root.iterdir()) if root.exists() else []
        signature = (str(root), tuple((p.name, p.stat().st_mtime_ns) for p in directories))
        if signature != self.event_key:
            rows = []
            for directory in directories:
                for path in directory.glob("*.json"):
                    row = json.loads(path.read_text())
                    rows.append((path.stem, row))
            self.events = rows
            self.event_key = signature
        return self.events

    def load(self, dataset_dir, episode_index):
        dataset = LeRobotDatasetIO(dataset_dir)
        path = dataset.episode_parquet(episode_index)
        stat = path.stat()
        run_path = self.config.console.get("expo_replay_config", "")
        with self.lock:
            metadata = _metadata(dataset.root, episode_index)
            dense_links = [
                r
                for r in metadata.get("expo_replay_links", [])
                if r.get("policy_format", "").startswith("dense_h8_assistance_wire_")
            ]
            if dense_links:
                dense = DenseH8ReplaySource(dense_links)
                key = (
                    "dense_h8",
                    str(path.resolve()),
                    stat.st_mtime_ns,
                    stat.st_size,
                    json.dumps(dense_links, sort_keys=True),
                    dense.signature(),
                )
                if key not in self.cache:
                    self.cache[key] = dense.build(
                        dataset,
                        path,
                        int(episode_index),
                        self.robot,
                        self.config,
                        self.scene,
                        self._xyz,
                    )
                    while len(self.cache) > 4:
                        self.cache.popitem(last=False)
                self.cache.move_to_end(key)
                return self.cache[key]
            source = self.c8_sources.resolve(dataset.root, episode_index, run_path)
            if source is not None:
                meta_path = dataset.root / "meta/episodes.jsonl"
                norm_stat = source.norm_path.stat()
                key = (
                    "C8",
                    str(path.resolve()),
                    stat.st_mtime_ns,
                    stat.st_size,
                    meta_path.stat().st_mtime_ns,
                    source.config_sha256,
                    norm_stat.st_mtime_ns,
                    norm_stat.st_size,
                    source.signature(),
                )
                if key in self.cache:
                    self.cache.move_to_end(key)
                    return self.cache[key]
                result = self._build_c8(dataset, path, int(episode_index), source)
                self.cache[key] = result
                while len(self.cache) > 4:
                    self.cache.popitem(last=False)
                return result
        run_file = Path(run_path).expanduser().resolve() if run_path else None
        cfg = json.loads(run_file.read_text()) if run_file else None
        with self.lock:
            events = self._events(Path(cfg["spool_dir"])) if cfg else []
            identity_files = [dataset.root / "meta/episodes.jsonl"]
            if cfg:
                identity_files += [
                    run_file.parent / "online_contract.json",
                    Path(cfg["assets_dir"]) / "norm_stats.json",
                ]
            fingerprints = tuple(
                (str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in identity_files
            )
            key = (
                str(path.resolve()),
                stat.st_mtime_ns,
                stat.st_size,
                str(run_file),
                run_file.stat().st_mtime_ns if run_file else None,
                self.event_key,
                fingerprints,
            )
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            result = self._build(dataset, path, int(episode_index), cfg, run_file, events)
            self.cache[key] = result
            while len(self.cache) > 4:
                self.cache.popitem(last=False)
            return result

    def _build(self, dataset, path, episode_index, cfg, run_file, events):
        keys = dataset.infer_keys()
        table = pq.read_table(path)
        state = np.asarray(table[keys["state"]["default"]].to_pylist(), np.float64)
        time = np.asarray(table["timestamp"].to_pylist(), np.float64)
        capture = (
            np.asarray(table["capture_time"].to_pylist(), np.float64)
            if "capture_time" in table.column_names
            else None
        )
        if len(time) != len(state) or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
            raise ValueError("EEF replay requires strictly increasing recorded frame timestamps")
        if capture is not None and (
            not np.isfinite(capture).all() or np.any(np.diff(capture) <= 0)
        ):
            raise ValueError("EEF replay capture_time is nonfinite or not strictly increasing")
        frame_time = time - time[0] if capture is None else capture - capture[0]
        max_gap = cfg["max_interval_s"] if cfg else None
        measured_segments = np.zeros(len(time), dtype=int)
        if max_gap is not None:
            measured_segments[1:] = np.cumsum(np.diff(frame_time) > max_gap)
        layers = dict(
            measured=dict(
                time=frame_time.tolist(), xyz=self._xyz(state), segment=measured_segments.tolist()
            )
        )
        result = dict(
            available=True,
            frame="base_link",
            units="m",
            episode_index=episode_index,
            frame_time=frame_time.tolist(),
            layers=layers,
            comparison_available=False,
            association="none",
            reason="",
            decisions=0,
            versions=[],
        )
        if cfg is None:
            result["reason"] = "未配置 EXPO 回放日志；当前显示实测关节 FK"
            return result
        if capture is None:
            result["reason"] = "该轨迹没有 capture_time，无法与 EXPO 动作对齐"
            return result
        contract = json.loads((run_file.parent / "online_contract.json").read_text())["contract"]
        norm_path = Path(cfg["assets_dir"]) / "norm_stats.json"
        if hashlib.sha256(norm_path.read_bytes()).hexdigest() != contract["norm_sha256"]:
            raise ValueError("EXPO replay normalization fingerprint mismatch")
        stats = json.loads(norm_path.read_text())["norm_stats"]["actions"]
        q01 = np.asarray(stats["q01"], np.float64)[:14]
        q99 = np.asarray(stats["q99"], np.float64)[:14]

        def physical(actions):
            # OpenPI quantile Unnormalize; never clip or re-label recorded joints.
            actions = np.asarray(actions, np.float32)
            return np.asarray((actions + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, np.float32)

        metadata = next(
            (
                json.loads(line)
                for line in (dataset.root / "meta/episodes.jsonl").read_text().splitlines()
                if int(json.loads(line)["episode_index"]) == episode_index
            ),
            {},
        )
        links = metadata.get("expo_replay_links")
        linked = {(r["episode_id"], r["clock_id"]) for r in links} if links else None
        result["association"] = "recorded_episode_ids" if linked else "source_capture_time_overlap"
        chosen = [
            (identity, row)
            for identity, row in events
            if row["end"] > capture[0]
            and row["start"] <= capture[-1]
            and (linked is None or (row["episode_id"], row["clock_id"]) in linked)
        ]
        if not chosen:
            result["reason"] = "该时间段没有已确认执行的 EXPO 动作；当前显示实测关节 FK"
            return result
        spool = Path(cfg["spool_dir"])
        records = []
        for identity, event in chosen:
            paths = [
                spool / split / (identity + ".npz")
                for split in ("train", "val")
                if (spool / split / (identity + ".npz")).exists()
            ]
            if len(paths) != 1:
                raise ValueError(
                    f"acknowledged decision {identity} needs exactly one durable transition"
                )
            with np.load(paths[0], allow_pickle=False) as archive:
                r = {
                    k: archive[k]
                    for k in (
                        "base_actions",
                        "proposed_actions",
                        "execution_scale",
                        "execution_offset",
                        "observed_action_mask",
                        "capture_time",
                        "episode_id",
                        "clock_id",
                        "decision_id",
                        "contract_hash",
                    )
                }
            expected_hash = hashlib.sha256(
                json.dumps(contract, sort_keys=True).encode()
            ).hexdigest()
            if str(r["contract_hash"]) != expected_hash:
                raise ValueError("EXPO replay transition source contract mismatch")
            if (
                str(r["episode_id"]) != event["episode_id"]
                or str(r["clock_id"]) != event["clock_id"]
                or str(r["decision_id"]) != event["decision_id"]
                or hashlib.sha256(str(r["decision_id"]).encode()).hexdigest() != identity
            ):
                raise ValueError("EXPO replay event/transition identity mismatch")
            t = np.asarray(r["capture_time"], np.float64)
            observed = np.asarray(r["observed_action_mask"], bool)
            n = len(t) - 1
            if (
                n < 1
                or not np.isfinite(t).all()
                or not observed[:n].all()
                or observed[n:].any()
                or np.any(np.diff(t) <= 0)
            ):
                raise ValueError("EXPO replay cannot infer unobserved action tails or source times")
            if t[0] != event["start"] or t[-1] != event["end"]:
                raise ValueError("EXPO replay event/transition source time mismatch")
            base = physical(r["execution_offset"] + r["execution_scale"] * r["base_actions"])
            edited = physical(r["execution_offset"] + r["execution_scale"] * r["proposed_actions"])
            records.append(
                dict(t=t, base=base[:n], edited=edited[:n], event=event, identity=identity)
            )
        return self._finish_records(
            result,
            capture,
            records,
            cfg["max_interval_s"],
            "按记录的回合 ID 与源 capture_time 对齐"
            if linked
            else "旧轨迹按源 capture_time 时间段关联，未保存回合 ID 绑定",
        )

    def _build_c8(self, dataset, path, episode_index, source):
        table = pq.read_table(path)
        keys = dataset.infer_keys()
        state = np.asarray(table[keys["state"]["default"]].to_pylist(), np.float64)
        times = np.asarray(table["timestamp"].to_pylist(), np.float64)
        capture = (
            np.asarray(table["capture_time"].to_pylist(), np.float64)
            if "capture_time" in table.column_names
            else None
        )
        if (
            not len(times)
            or len(times) != len(state)
            or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError("C8 EEF replay requires increasing recorded frame times")
        if capture is not None and (
            not np.isfinite(capture).all() or np.any(np.diff(capture) <= 0)
        ):
            raise ValueError("C8 EEF replay requires increasing source capture times")
        frame_time = times - times[0] if capture is None else capture - capture[0]
        segments = np.r_[0, np.cumsum(np.diff(frame_time) > source.maximum)]
        result = dict(
            available=True,
            frame="base_link",
            units="m",
            episode_index=episode_index,
            frame_time=frame_time.tolist(),
            layers=dict(
                measured=dict(
                    time=frame_time.tolist(), xyz=self._xyz(state), segment=segments.tolist()
                )
            ),
            comparison_available=False,
            association="recorded_episode_ids",
            reason="",
            decisions=0,
            versions=[],
            source_config=str(source.config_file),
        )
        if capture is None:
            result["reason"] = "该 C8 轨迹没有 capture_time，无法对齐执行记录"
            return result
        metadata = _metadata(dataset.root, episode_index)
        links = {
            (r["episode_id"], r["clock_id"])
            for r in metadata.get("expo_replay_links", [])
            if r.get("policy_format") == "realtime_C8_recorded_task_v1"
        }
        if not links:
            result["reason"] = "C8 轨迹缺少回合 ID 绑定，不能按时间猜测 base/edit 计划"
            return result
        records = [
            r for r in source.records(links) if r["t"][-1] > capture[0] and r["t"][0] <= capture[-1]
        ]
        return self._finish_records(
            result,
            capture,
            records,
            source.maximum,
            "按 C8 已确认执行记录的回合 ID 与源 capture_time 对齐",
        )

    def _finish_records(self, result, capture, records, maximum, reason):
        layers = result["layers"]
        records.sort(key=lambda r: r["t"][0])
        base_rows, edit_rows, timestamps, ends, segments = [], [], [], [], []
        previous_end = None
        previous_clock = None
        segment = -1
        for r in records:
            t = r["t"]
            if previous_end is not None and t[0] < previous_end - 1e-6:
                raise ValueError("EXPO replay has overlapping acknowledged action windows")
            for i in range(len(t) - 1):
                if t[i + 1] - t[i] > maximum:
                    raise ValueError("acknowledged EXPO replay crosses a physical-time gap")
                if t[i] < capture[0] or t[i] > capture[-1]:
                    continue
                if (
                    previous_end is None
                    or abs(t[i] - previous_end) > 1e-6
                    or r["event"]["clock_id"] != previous_clock
                ):
                    segment += 1
                timestamps.append(float(t[i] - capture[0]))
                ends.append(float(t[i + 1] - capture[0]))
                segments.append(segment)
                base_rows.append(r["base"][i])
                edit_rows.append(r["edited"][i])
                previous_end = float(t[i + 1])
                previous_clock = r["event"]["clock_id"]
        if not timestamps:
            result["reason"] = "轨迹范围内没有已确认的动作采样点"
            return result
        layers["base"] = dict(time=timestamps, end=ends, xyz=self._xyz(base_rows), segment=segments)
        layers["edited"] = dict(
            time=timestamps, end=ends, xyz=self._xyz(edit_rows), segment=segments
        )
        result.update(
            comparison_available=True,
            decisions=len(records),
            versions=sorted({r["event"]["policy_version"] for r in records}),
            episode_ids=sorted({r["event"]["episode_id"] for r in records}),
            reason=reason,
        )
        return result
