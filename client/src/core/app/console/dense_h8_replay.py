"""Recorded Dense H8 position envelopes and acknowledged command FK, CPU only."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import ConvexHull

from policy_client._dense_h8_protocol import (
    CENSORED_FORMAT,
    PROPOSAL_FORMAT,
    WIRE_PROTOCOL,
    load_npz,
    validate_feedback,
)

SIDES = ("left", "right")
CORNERS = np.asarray(list(itertools.product((-1.0, 1.0), repeat=6)))
POSITION_TOLERANCE_M = 1e-7


def position_envelope(generators, alpha, delta):
    """Boundary of the actual 3-D zonotope, including rank-deficient poses.

    Faces index the 64 joint-box corners. The comparison is with nonlinear FK of
    the issued command, not the raw VR target or independent axis-box extents.
    """
    g = np.asarray(generators, np.float64)
    delta = np.asarray(delta, np.float64)
    points = CORNERS @ g.T
    _, _, basis = np.linalg.svd(points, full_matrices=False)
    rank = int(np.linalg.matrix_rank(g))
    if rank == 3:
        hull = ConvexHull(points)
        faces = hull.simplices.copy()
        for i, face in enumerate(faces):
            a, b, c = points[face]
            if np.dot(np.cross(b - a, c - a), hull.equations[i, :3]) < 0:
                faces[i] = face[[0, 2, 1]]
        gap = float(np.max(hull.equations[:, :3] @ delta + alpha * hull.equations[:, 3]))
    elif rank == 2:
        plane = basis[:2].T
        hull = ConvexHull(points @ plane)
        polygon = hull.vertices
        faces = np.asarray(
            [[polygon[0], polygon[i], polygon[i + 1]] for i in range(1, len(polygon) - 1)]
        )
        off_plane = np.linalg.norm(delta - plane @ (plane.T @ delta))
        planar_gap = np.max(
            hull.equations[:, :2] @ (plane.T @ delta) + alpha * hull.equations[:, 2]
        )
        gap = float(max(off_plane, planar_gap))
    elif rank == 1:
        direction = basis[0]
        projection = points @ direction
        faces = np.asarray([[int(projection.argmin()), int(projection.argmax())]])
        off_line = np.linalg.norm(delta - direction * np.dot(direction, delta))
        gap = float(max(off_line, abs(np.dot(direction, delta)) - alpha * projection.max()))
    else:
        faces = np.empty((0, 3), int)
        gap = float(np.linalg.norm(delta))
    if alpha == 0:
        gap = float(np.linalg.norm(delta))
    region = (
        "outside"
        if gap > POSITION_TOLERANCE_M
        else ("inside" if gap < -POSITION_TOLERANCE_M else "surface")
    )
    radius = max(float(np.linalg.norm(points * alpha, axis=1).max()), float(np.linalg.norm(delta)))
    return dict(
        generators=g.tolist(),
        faces=faces.tolist(),
        rank=rank,
        region=region,
        alpha=float(alpha),
        radius=radius,
    )


class DenseH8ReplaySource:
    def __init__(self, links):
        self.links = links
        self.files = []
        for link in links:
            if link["policy_format"] != WIRE_PROTOCOL:
                raise ValueError("Dense H8 replay requires the v7 recording contract")
            if not link.get("recording_dir"):
                raise ValueError("Dense H8 replay link is missing its explicit recording_dir")
            directory = Path(link["recording_dir"]).expanduser().resolve()
            if not directory.is_dir():
                raise FileNotFoundError(f"Dense H8 recording directory is unavailable: {directory}")
            for kind in ("proposals", "feedback", "censored"):
                self.files.extend((directory / kind).glob("*.npz"))
        self.files = sorted(set(self.files))

    def signature(self):
        return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in self.files)

    def build(self, dataset, path, episode, robot, config, scene, xyz):
        table = pq.read_table(path)
        capture = np.asarray(table["capture_time"].to_pylist(), np.float64)
        if not len(capture) or not np.isfinite(capture).all() or np.any(np.diff(capture) <= 0):
            raise ValueError("Dense H8 replay requires increasing actual source capture times")
        state = np.asarray(table[dataset.infer_keys()["state"]["default"]].to_pylist(), np.float64)
        reference = config.robot.eef_reference_frame
        expected_hash = hashlib.sha256(
            robot.URDF.read_bytes()
            + json.dumps(
                dict(reference_frame=reference, fixed_joints=robot.FIXED_JOINTS),
                sort_keys=True,
            ).encode()
        ).hexdigest()
        identities = {(r["original_uuid"], r["episode_id"], r["clock_id"]) for r in self.links}
        tolerances = {
            (r["original_uuid"], r["episode_id"], r["clock_id"]): r["physical_action_tolerance"]
            for r in self.links
        }
        records = []
        for path in self.files:
            if path.parent.name not in ("feedback", "censored"):
                continue
            feedback = load_npz(path)
            identity = tuple(feedback[k] for k in ("original_uuid", "episode_id", "clock_id"))
            if identity not in identities:
                continue
            proposal = load_npz(path.parent.parent / "proposals" / path.name)
            if proposal["format"] != PROPOSAL_FORMAT:
                raise ValueError("Dense H8 replay requires a versioned immutable proposal")
            feedback = validate_feedback(
                feedback,
                proposal,
                physical_action_tolerance=tolerances[identity],
                allow_partial=feedback["format"] == CENSORED_FORMAT,
            )
            if (
                feedback["eef_reference_frame"] != reference
                or feedback["kinematics_sha256"] != expected_hash
            ):
                raise ValueError("Dense H8 replay kinematics fingerprint/reference frame mismatch")
            records.append((proposal, feedback))
        records.sort(key=lambda r: float(r[1]["capture_time"][0]))
        rows, times, ends, segments, bases, policies = [], [], [], [], [], []
        versions = set()
        previous_end, previous_clock, segment = None, None, -1
        claimed = set()
        eef_links = tuple(robot.EEF_LINKS.values())
        for proposal, feedback in records:
            versions.add(proposal["policy_version"])
            for i, actual in enumerate(feedback["executed_actions"]):
                source_time, end = feedback["capture_time"][i : i + 2]
                identity = (
                    feedback["original_uuid"],
                    feedback["clock_id"],
                    int(feedback["source_steps"][i]),
                )
                if identity in claimed:
                    raise ValueError("Dense H8 replay has duplicate acknowledged source steps")
                claimed.add(identity)
                if end <= capture[0] or source_time > capture[-1]:
                    continue
                if previous_end is not None and source_time < previous_end:
                    raise ValueError("Dense H8 replay has overlapping source intervals")
                if previous_end != source_time or previous_clock != feedback["clock_id"]:
                    segment += 1
                actor = proposal["policy_actions"][i]
                actor_poses = scene.link_transforms(actor, {"body": (*eef_links, reference)})
                actual_poses = scene.link_transforms(actual, {"body": eef_links})
                rotation = np.asarray(actor_poses[reference])[:3, :3]
                arms = {}
                for arm, (side, link) in enumerate(zip(SIDES, eef_links, strict=True)):
                    origin = np.asarray(actor_poses[link])[:3, 3]
                    executed = np.asarray(actual_poses[link])[:3, 3]
                    jacobian = feedback["eef_jacobians"][i, arm, :3]
                    limits = proposal["human_delta_limits"][arm * 7 : arm * 7 + 6]
                    generators = rotation @ jacobian * limits[None]
                    arms[side] = dict(
                        position_envelope(generators, proposal["alpha"], executed - origin),
                        origin=origin.tolist(),
                        executed=executed.tolist(),
                    )
                rows.append(dict(arms=arms, source_step=identity[-1], clock_id=identity[1]))
                times.append(float(source_time - capture[0]))
                ends.append(float(end - capture[0]))
                segments.append(segment)
                bases.append(proposal["base_actions"][i])
                policies.append(actor)
                previous_end, previous_clock = end, feedback["clock_id"]
        if not rows:
            raise ValueError("Dense H8 replay has no acknowledged execution in this trajectory")
        frame_time = (capture - capture[0]).tolist()
        return dict(
            available=True,
            frame="base_link",
            units="m",
            episode_index=episode,
            frame_time=frame_time,
            comparison_available=True,
            association="recorded_episode_ids",
            layers=dict(
                measured=dict(time=frame_time, xyz=xyz(state), segment=[0] * len(state)),
                base=dict(time=times, end=ends, xyz=xyz(bases), segment=segments),
                edited=dict(time=times, end=ends, xyz=xyz(policies), segment=segments),
            ),
            decisions=len(records),
            versions=sorted(versions),
            reason="Dense H8 · 原始 source clock 与已确认执行 FK",
            assistance=dict(
                time=times,
                end=ends,
                rows=rows,
                geometry="alpha_scaled_position_zonotope_v1",
                execution="acknowledged_joint_command_fk",
                boundary_tolerance_m=POSITION_TOLERANCE_M,
            ),
        )
