"""Read acknowledged C8 base/selected plans by recorded episode and clock IDs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

POLICY_FORMAT = "realtime_C8_recorded_task_v1"
REGISTRY_FORMAT = "expo_eef_replay_sources_v1"


def _metadata(dataset, episode):
    for line in (Path(dataset) / "meta/episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        if int(row["episode_index"]) == int(episode):
            return row
    raise ValueError(f"recorded episode {episode} has no metadata")


class C8Source:
    def __init__(self, config_file):
        self.config_file = Path(config_file).resolve()
        raw = self.config_file.read_bytes()
        self.config_sha256 = hashlib.sha256(raw).hexdigest()
        cfg = json.loads(raw)
        if "serving_spool" in cfg:
            self.spool = Path(cfg["serving_spool"])
        elif "frozen_input_config" in cfg:
            self.spool = Path(cfg["run_dir"]) / "data/realtime_c8_serving"
        else:
            raise ValueError("C8 EEF source needs an explicit C8 serving run config")
        self.contract = cfg["data_contract"]
        self.norm_path = Path(cfg["assets_dir"]) / "norm_stats.json"
        self.maximum = float(self.contract["max_interval_s"])
        self.index_signature = None
        self.index = []

    def signature(self):
        paths = [self.spool / key for key in ("selections", "feedback", "censored")]
        return tuple((str(p), p.stat().st_mtime_ns if p.exists() else None) for p in paths)

    def selections(self):
        signature = self.signature()
        if signature != self.index_signature:
            rows = []
            for path in sorted((self.spool / "selections").glob("*.npz")):
                with np.load(path, allow_pickle=False) as z:
                    if str(z["policy_format"]) != POLICY_FORMAT:
                        raise ValueError("C8 EEF selection policy format mismatch")
                    rows.append((path, (str(z["episode_id"]), str(z["clock_id"]))))
            self.index, self.index_signature = rows, signature
        return self.index

    def matches(self, links):
        return any(identity in links for _, identity in self.selections())

    def records(self, links):
        raw = self.norm_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.contract["norm_sha256"]:
            raise ValueError("C8 EEF normalization fingerprint mismatch")
        stats = json.loads(raw)["norm_stats"]["actions"]
        q01, q99 = (np.asarray(stats[k], np.float64)[:14] for k in ("q01", "q99"))

        def physical(actions):
            return np.asarray(
                (np.asarray(actions, np.float32) + 1) / 2 * (q99 - q01 + 1e-6) + q01, np.float32
            )

        records = []
        for path, identity in self.selections():
            if identity not in links:
                continue
            proposal = path.stem
            acknowledgements = [
                p
                for p in (
                    self.spool / "feedback" / (proposal + ".npz"),
                    self.spool / "feedback" / (proposal + "_partial.npz"),
                    self.spool / "censored" / (proposal + ".npz"),
                )
                if p.exists()
            ]
            if not acknowledgements:
                continue  # A proposal alone is never an executed comparison.
            if len(acknowledgements) != 1:
                raise ValueError("C8 EEF proposal has conflicting execution acknowledgements")
            with np.load(path, allow_pickle=False) as z:
                r = {
                    k: z[k]
                    for k in (
                        "proposal_id",
                        "capture_time",
                        "base_candidates",
                        "base_index",
                        "selected_actions",
                        "policy_Q_step",
                    )
                }
            with np.load(acknowledgements[0], allow_pickle=False) as z:
                ack = {k: z[k] for k in z.files}
            if str(r["proposal_id"]) != proposal or str(ack["proposal_id"]) != proposal:
                raise ValueError("C8 EEF selection/feedback proposal identity mismatch")
            if str(ack["format"]) != POLICY_FORMAT:
                raise ValueError("C8 EEF acknowledgement policy format mismatch")
            for key, expected in zip(("episode_id", "clock_id"), identity, strict=True):
                if key in ack and str(ack[key]) != expected:
                    raise ValueError("C8 EEF selection/feedback episode identity mismatch")
            t = np.asarray(ack["capture_time"], np.float64)
            actual = np.asarray(ack["executed_actions"], np.float32)
            bases, selected = np.asarray(r["base_candidates"]), np.asarray(r["selected_actions"])
            index = int(r["base_index"])
            if (
                bases.ndim != 3
                or bases.shape[1:] != (8, 14)
                or not 0 <= index < len(bases)
                or selected.shape != (8, 14)
                or actual.ndim != 2
                or actual.shape[1] != 14
                or len(actual) > 8
                or t.ndim != 1
                or not len(t)
                or len(t) not in (len(actual), len(actual) + 1)
                or not all(np.isfinite(x).all() for x in (t, actual, bases, selected))
                or t[0] != float(r["capture_time"])
                or np.any((np.diff(t) <= 0) | (np.diff(t) > self.maximum))
            ):
                raise ValueError("C8 EEF acknowledgement has invalid H8 commands/source times")
            if acknowledgements[0].parent.name != "censored" and len(t) != len(actual) + 1:
                raise ValueError("C8 EEF acknowledged actions need observed endpoints")
            edited = physical(selected)
            if not np.allclose(actual, edited[: len(actual)], atol=0.005, rtol=0):
                raise ValueError("C8 EEF recorded execution differs from the selected plan")
            n = min(len(actual), len(t) - 1)
            if not n:
                continue
            records.append(
                dict(
                    t=t[: n + 1],
                    base=physical(bases[index])[:n],
                    edited=edited[:n],
                    event=dict(
                        episode_id=identity[0],
                        clock_id=identity[1],
                        policy_version=int(r["policy_Q_step"]),
                    ),
                    identity=proposal,
                )
            )
        return records


class C8Sources:
    def __init__(self):
        self.sources = {}

    def source(self, path):
        path = Path(path).resolve()
        signature = (path, path.stat().st_mtime_ns, path.stat().st_size)
        if signature not in self.sources:
            self.sources[signature] = C8Source(path)
        return self.sources[signature]

    def resolve(self, dataset, episode, configured):
        if configured:
            cfg = json.loads(Path(configured).read_text())
            if "spool_dir" in cfg:
                return None  # Explicit residual configuration uses its own reader.
            return self.source(configured)
        registry = Path(dataset) / "meta/expo_replay_sources.json"
        if not registry.exists():
            return None
        metadata = _metadata(dataset, episode)
        links = {
            (r["episode_id"], r["clock_id"])
            for r in metadata.get("expo_replay_links", [])
            if r.get("policy_format") == POLICY_FORMAT
        }
        if not links:
            return None
        manifest = json.loads(registry.read_text())
        if manifest["format"] != REGISTRY_FORMAT:
            raise ValueError("unknown EEF source registry format")
        matches = []
        for entry in manifest["sources"]:
            source = self.source(entry["config_file"])
            if source.config_sha256 != entry["config_sha256"]:
                raise ValueError("registered EEF run config fingerprint mismatch")
            if source.matches(links):
                matches.append(source)
        if len(matches) > 1:
            raise ValueError("recorded C8 episode IDs match more than one EEF source run")
        return matches[0] if matches else None


def register_source(dataset, config_file):
    """Explicitly register a run after verifying a real recorded episode-ID join."""
    source = C8Source(config_file)
    links = set()
    for line in (Path(dataset) / "meta/episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        links.update(
            (r["episode_id"], r["clock_id"])
            for r in row.get("expo_replay_links", [])
            if r.get("policy_format") == POLICY_FORMAT
        )
    if not source.matches(links):
        raise ValueError("EEF source has no matching recorded C8 episode IDs")
    # Validate the actual normalization before persisting the source registration.
    if hashlib.sha256(source.norm_path.read_bytes()).hexdigest() != source.contract["norm_sha256"]:
        raise ValueError("C8 EEF normalization fingerprint mismatch")
    path = Path(dataset) / "meta/expo_replay_sources.json"
    manifest = (
        json.loads(path.read_text()) if path.exists() else dict(format=REGISTRY_FORMAT, sources=[])
    )
    if manifest["format"] != REGISTRY_FORMAT:
        raise ValueError("unknown EEF source registry format")
    entry = dict(config_file=str(source.config_file), config_sha256=source.config_sha256)
    prior = [r for r in manifest["sources"] if r["config_file"] == entry["config_file"]]
    if prior and prior != [entry]:
        raise ValueError("registered EEF run config fingerprint mismatch")
    if not prior:
        manifest["sources"].append(entry)
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(manifest, indent=2) + "\n")
    pending.replace(path)
    return entry


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Register an exact C8 EEF replay source")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(register_source(args.dataset, args.config), ensure_ascii=False))
