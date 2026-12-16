"""EXPO physical joint plans -> R1 Lite URDF end-effector correction geometry.

Runs only on console polling threads; never on the RTC/control thread. Arrow
origins are base *target* EEF positions, not measured current EEF positions.
"""

from __future__ import annotations

import numpy as np


def edit_overlay(ctx):
    policy = ctx.runtime.policy
    if getattr(policy, "is_residual_client", False) is not True:
        return dict(available=False, reason="当前策略不是 EXPO residual")
    snapshot = policy.edit_visualization()
    if not snapshot["available"]:
        return dict(snapshot, enabled=True)
    if ctx.runtime.robot.name != "r1_lite":
        raise ValueError("EXPO edit overlay requires the R1 Lite 14-D joint contract")
    info = snapshot["info"]
    plans = info["visualization"]
    if plans["format"] != "expo_edit_joint_plans_v1":
        raise ValueError("unknown EXPO edit visualization format")
    row = snapshot["row"]
    key = (snapshot["decision_id"], row)
    # Serialize FK+cache together across concurrent HTTP poll threads.
    with ctx.edit_overlay_lock:
        if ctx.edit_overlay_key != key:
            links = tuple(ctx.runtime.robot.EEF_LINKS.values())
            poses = {}
            for kind in ("base", "candidate", "selected"):
                actions = np.asarray(plans[kind], dtype=np.float64)
                if actions.shape != (policy.execution.h, 14) or not np.isfinite(actions).all():
                    raise ValueError("EXPO overlay requires complete finite physical joint plans")
                poses[kind] = ctx.scene.link_transforms(actions[row], {"body": links})
            arms = {}
            for side, link in zip(("left", "right"), links, strict=True):
                base = np.asarray(poses["base"][link])
                values = dict(origin=base[:3, 3].tolist())
                for kind in ("candidate", "selected"):
                    target = np.asarray(poses[kind][link])
                    delta = target[:3, 3] - base[:3, 3]
                    rotation = target[:3, :3] @ base[:3, :3].T
                    angle = np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1.0, 1.0))
                    values[kind] = dict(
                        delta_m=delta.tolist(),
                        magnitude_mm=float(np.linalg.norm(delta) * 1000),
                        rotation_deg=float(np.degrees(angle)),
                        pose=target.tolist(),
                    )
                arms[side] = values
            ctx.edit_overlay_key = key
            ctx.edit_overlay_cache = arms
        return dict(
            available=True,
            enabled=True,
            frame="base_link",
            anchor="base_target",
            decision_id=snapshot["decision_id"],
            row=row,
            planned_step=snapshot["planned_step"],
            current_step=snapshot["current_step"],
            accepted=snapshot["accepted"],
            used_edit=bool(info["used_edit"]),
            exploring=bool(info["exploring"]),
            version=int(info["version"]),
            base_q=float(info["base_q"]),
            edit_q=float(info["edit_q"]),
            arms=ctx.edit_overlay_cache,
        )
