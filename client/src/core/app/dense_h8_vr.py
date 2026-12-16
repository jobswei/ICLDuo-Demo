"""VR correction relative to each hand's latest side-grip press pose."""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
from scipy.spatial.transform import Rotation

from core.app.handlers.teleop import forward_canonical_eef, solve_canonical_eef
from policy_client._dense_h8_protocol import (
    apply_human_correction,
    eef_axis_limits,
    eef_requirement,
    joint_requirement,
)


class DenseH8Vr:
    def __init__(self, config, runtime):
        settings = config.collection.teleop
        if settings.control_source != "client" or settings.client.type != "vr_webxr":
            raise ValueError("Dense H8 assistance requires DEVICE Operation VR")
        if runtime.robot.total_action_dim != 14:
            raise ValueError("Dense H8 requires the physical dual-arm 14D command layout")
        feedback = settings.client.get("dense_h8", {})
        if "applied_gain" in feedback:
            raise ValueError(
                "Remove Dense H8 applied_gain: v7 always applies the full human correction"
            )
        if any(key in feedback for key in ("preference_probability", "preference_weight")):
            raise ValueError("Live VR cannot use a constant whole-H8 preference annotation")
        self.config, self.runtime = config, runtime
        self.rotation = np.asarray(settings.client.base_from_xr_rotation, np.float64)
        self.scale = float(settings.client.position_scale)
        self.anchor_generation = None
        self.enabled = False
        self.token = None
        self.active_hands = []
        self.row_active = False
        self.conversion_audit = {}
        self._grip_recording_key = None
        self.kinematics_sha256 = hashlib.sha256(
            runtime.robot.URDF.read_bytes()
            + json.dumps(
                dict(
                    reference_frame=config.robot.eef_reference_frame,
                    fixed_joints=runtime.robot.FIXED_JOINTS,
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def mix(self, policy, delta_limits):
        self._phase_ms = {}
        def measured(name, function, *args, **kwargs):
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                self._phase_ms[name] = self._phase_ms.get(name,0.)+(time.perf_counter()-started)*1000
        runtime, config = self.runtime, self.config
        enabled = bool(runtime.rollout_intervention_enabled)
        if enabled != self.enabled:
            self.anchor_generation = None
        self.enabled = enabled
        policy = np.asarray(policy, np.float32)
        preferred = policy.copy()
        self.token = None
        self.active_hands = []
        self.row_active = False
        self.conversion_audit = {}
        eef_delta = np.zeros((2, 6), np.float32)
        from core.app.handlers.io import ensure_ik_solver

        jacobians = measured("jacobian", ensure_ik_solver(config, runtime).jacobian_chunk, policy)
        active = False
        if enabled:
            policy_eef = measured("policy_fk", lambda: np.stack(
                [forward_canonical_eef(config, runtime, q) for q in policy]))
            frame, self.token = measured("VR_snapshot", runtime.teleop_client.pose_snapshot)
            if (
                self.anchor_generation is not None
                and self.token.generation != self.anchor_generation
            ):
                raise ValueError("Dense H8 VR session changed; reset HIL before re-anchoring")
            self.anchor_generation = self.token.generation
            targets = policy_eef.copy()
            solved_eef = policy_eef.copy()
            arm_motion = []
            for arm, group in enumerate(runtime.robot.arm_groups):
                hand = config.collection.teleop.client.arms[group.name]["controller"]
                controller = frame.controllers[hand]
                if not controller.grip_engaged:
                    arm_motion.append(False)
                    continue
                if not controller.valid or controller.pose is None:
                    raise ValueError(f"VR {hand} controller is not tracked")
                active = True
                self.active_hands.append(hand)
                position = np.asarray(controller.pose.position, np.float64)
                rotation = Rotation.from_quat(controller.pose.orientation_xyzw).as_matrix()
                pressed = frame.grip_origins[hand]
                if not pressed.valid or pressed.pose is None:
                    raise ValueError(f"VR {hand} controller was not tracked at grip press")
                origin = np.asarray(pressed.pose.position, np.float64)
                origin_rotation = Rotation.from_quat(pressed.pose.orientation_xyzw).as_matrix()
                trigger = pressed.trigger
                delta = self.scale * (self.rotation @ (position - origin))
                rotation_changed = not np.array_equal(rotation, origin_rotation)
                delta_rotation = (
                    self.rotation @ (rotation @ origin_rotation.T) @ self.rotation.T
                    if rotation_changed
                    else np.eye(3)
                )
                eef_delta[arm, :3] = delta
                eef_delta[arm, 3:] = Rotation.from_matrix(delta_rotation).as_rotvec()
                offset = arm * 8
                targets[:, offset : offset + 3] += delta
                for target in targets:
                    q = target[offset + 3 : offset + 7]
                    base_rotation = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
                    xyzw = Rotation.from_matrix(delta_rotation @ base_rotation).as_quat()
                    target[offset + 3 : offset + 7] = xyzw[[3, 0, 1, 2]]
                arm_motion.append(bool(np.any(delta != 0) or rotation_changed))
                mapping = config.collection.teleop.client.gripper
                delta_gripper = (controller.trigger - trigger) * (
                    mapping.close_value - mapping.open_value
                )
                preferred[:, runtime.robot.gripper_indices[arm]] += delta_gripper
            # Compare the original controller EEF request with the projected
            # joint-limit set before solving or measuring any IK joint delta.
            self.conversion_audit = dict(
                vr_generation=self.token.generation,
                vr_session_id=frame.session_id,
                vr_sequence=frame.seq,
                vr_frame_received_at=(
                    np.nan if self.token.frame_received_at is None else self.token.frame_received_at
                ),
                policy_eef=policy_eef,
                human_target_eef=targets,
                human_eef_delta=eef_delta,
                eef_jacobians=jacobians,
                eef_reference_frame=config.robot.eef_reference_frame,
                kinematics_sha256=self.kinematics_sha256,
            )
            required = measured("geometry", eef_requirement, eef_delta, jacobians, delta_limits)
            if any(arm_motion):
                for index, target in enumerate(targets):
                    # The operator modifies this actor row's EEF pose. Seed
                    # its inverse from the same row, not the previous IK row.
                    seed = np.asarray(policy[index], np.float32).copy()
                    solved = measured(
                        "IK", solve_canonical_eef, config, runtime, target,
                        seed_qpos=seed, rest_qpos=seed,
                    )
                    tracked = measured("solved_fk", forward_canonical_eef, config, runtime, solved)
                    for arm in range(len(runtime.robot.arm_groups)):
                        if not arm_motion[arm]:
                            solved[arm * 7 : arm * 7 + 6] = policy[index, arm * 7 : arm * 7 + 6]
                            tracked[arm * 8 : arm * 8 + 7] = policy_eef[
                                index, arm * 8 : arm * 8 + 7
                            ]
                    for gripper in runtime.robot.gripper_indices:
                        solved[gripper] = preferred[index, gripper]
                    preferred[index] = solved
                    solved_eef[index] = tracked
            solved_eef[:, [7, 15]] = preferred[:, list(runtime.robot.gripper_indices)]
            self.conversion_audit.update(
                policy_eef=policy_eef,
                human_target_eef=targets,
                human_solved_eef=solved_eef,
                eef_reference_frame=config.robot.eef_reference_frame,
                eef_position_unit="metre",
                eef_orientation_order="wxyz",
                arm_joint_unit="radian",
                ik_seed_reference="corresponding_actor_row",
                ik_rest_reference="corresponding_actor_row",
                eef_axis_limits=eef_axis_limits(jacobians, delta_limits),
            )
        raw = preferred - policy
        required = eef_requirement(eef_delta, jacobians, delta_limits) if not enabled else required
        joint_ratio = joint_requirement(raw, delta_limits)
        applied = apply_human_correction(policy, raw)
        self.conversion_audit['human_active_hands']=np.asarray(
            [hand in self.active_hands for hand in ('left','right')],bool)
        self.conversion_audit['human_hand_order']=np.asarray(['left','right'])
        self.conversion_audit['mix_phase_ms_json'] = json.dumps(self._phase_ms,sort_keys=True)
        self.validate()
        return dict(
            human_delta_raw=raw,
            preferred_actions=preferred,
            applied_gain=1.0,
            applied_actions=applied,
            alpha_required=required,
            trust_valid=bool(active and 0 < required <= 1 and joint_ratio <= 1),
            human_eef_delta=eef_delta,
            eef_jacobians=jacobians,
            eef_reference_frame=config.robot.eef_reference_frame,
            kinematics_sha256=self.kinematics_sha256,
            human_active=np.full(len(policy), active, bool),
            human_active_arms=np.broadcast_to(np.asarray([
                config.collection.teleop.client.arms[g.name]['controller'] in self.active_hands
                for g in runtime.robot.arm_groups],bool),(len(policy),2)).copy(),
            preference_probability=0.5,
            preference_weight=0.0,
            preference_valid=False,
        )

    def feedback_vr_correction(self, requested, stage_max_rad):
        """Warn on raw VR joint request above the frozen current-stage baseline.

        The caller uses the same offline calibration as C. Execution budgets
        remain independent and do not decide this warning threshold.
        """
        correction = np.abs(np.asarray(requested))
        limits = np.broadcast_to(np.asarray(stage_max_rad), correction.shape)
        for arm, group in enumerate(self.runtime.robot.arm_groups):
            # R1 Lite's six revolute joints are in radians; its gripper is not.
            joints = slice(arm * 7, arm * 7 + 6)
            if np.any(correction[joints] > limits[joints]):
                hand = self.config.collection.teleop.client.arms[group.name]["controller"]
                self.runtime.teleop_client.send_haptic(hand)

    def start_grip_recording(self,recording,identity,source_step):
        key=identity()['original_uuid']
        if self._grip_recording_key is not None:raise ValueError('grip recording already started')
        def edge(value):
            recording.submit('grip_edges',f"{value['vr_session_id']}-{value['vr_sequence']}-{value['hand']}",
                dict(format='dense_h8_grip_edge_v1',**identity(),source_step=source_step(),
                     hil_enabled=bool(self.runtime.rollout_intervention_enabled),**value))
        snapshot=self.runtime.teleop_client.subscribe_grip_edges(key,edge)
        self._grip_recording_key=key
        recording.submit('grip_metrics','start',dict(format='dense_h8_grip_boundary_v1',**identity(),**snapshot))

    def stop_grip_recording(self,recording,identity):
        snapshot=self.runtime.teleop_client.unsubscribe_grip_edges(self._grip_recording_key)
        self._grip_recording_key=None
        recording.submit('grip_metrics','end',dict(format='dense_h8_grip_boundary_v1',**identity(),**snapshot))

    def validate(self):
        if self.token is not None:
            from teleop_client.base import TeleopResult

            frame, token = self.runtime.teleop_client.pose_snapshot()
            if token.generation != self.token.generation:
                raise ValueError("Dense H8 VR session changed before publication")
            if any(not frame.controllers[hand].valid for hand in self.active_hands):
                raise ValueError("Dense H8 VR controller tracking was lost before publication")
            self.row_active = any(
                frame.controllers[hand].grip_engaged for hand in self.active_hands
            )
            if not self.runtime.teleop_client.validate_result(
                TeleopResult.idle(source_token=self.token)
            ):
                age = None if self.token.frame_received_at is None else (time.monotonic()-self.token.frame_received_at)*1000
                raise ValueError("Dense H8 VR input became stale before publication; "
                                 f"source_age_ms={age}; phases_ms={self._phase_ms}")

    def prewarm(self):
        """Initialize Jacobian, FK, IK and the LP while publishing is stopped.

        These mathematical initialization inputs are never published or recorded
        as operator requests, proposals, or supervision.
        """
        from core.app.handlers.io import ensure_ik_solver

        solver = ensure_ik_solver(self.config, self.runtime)
        reference = np.asarray(self.runtime.robot.initial_qpos, np.float32)
        jacobians = solver.jacobian_chunk(reference[None])
        poses = solver.fk_chunk(reference[None])
        solver.solve_chunk(poses, seed_qpos=reference, rest_qpos=reference)
        # The matching FK can return the pose cached by jacobian_chunk. A zero
        # IK request can return the same pose too, leaving standalone solved-FK
        # compilation until the first real hand motion. Warm a distinct joint
        # pose for both arms, without publishing or recording that pose.
        fk_probe = reference.copy()
        fk_probe[[0, 7]] += 0.001
        solver.fk_chunk(fk_probe[None])
        # A nonzero reachable initialization direction also initializes HiGHS;
        # a zero request would return before constructing the linear program.
        direction = jacobians[0, :, :, 0] * 0.001
        unit_joint_box = np.array([1.0] * 6 + [0.0] + [1.0] * 6 + [0.0], np.float32)
        eef_requirement(direction, jacobians, unit_joint_box)
