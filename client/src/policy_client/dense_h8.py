"""Independent /dense-h8 physical-command assistance, acknowledgements and source data."""

from __future__ import annotations

import copy
import json
import logging
import threading
import time
import uuid

import numpy as np
from websockets.exceptions import ConnectionClosed

from core.registry import POLICY_REGISTRY
from policy_client._dense_h8_protocol import (
    ACTOR_FILTER,
    HANDBACK,
    ChunkHandback,
    CENSORED_FORMAT,
    COST_SEMANTICS,
    END_FORMAT,
    FEEDBACK_FORMAT,
    HUMAN_EXECUTION,
    PATH,
    PROPOSAL_FORMAT,
    TRUST_SEMANTICS,
    WIRE_PROTOCOL,
    array,
    joint_requirement,
    number,
    source_step,
    text_field,
    validate_actor_ema,
    validate_feedback,
)
from policy_client._realtime_c8_execution import RealtimeC8Execution
from policy_client.dense_h8_correction_budget import limit_correction
from policy_client._ws import WebSocketPolicyClient
from policy_client._realtime_c8_transport import RealtimeC8Transport
from policy_client.base import PolicyConnectionError, PolicyRequestError
from teleop_client.base import TeleopClientError

logger = logging.getLogger(__name__)


@POLICY_REGISTRY.register_client("dense_h8")
class DenseH8PolicyClient(RealtimeC8Transport, WebSocketPolicyClient):
    is_dense_h8_client = True
    needs_source_time = True

    def __init__(self, host, port, *, retry_until_connected=False, max_retries=0):
        super().__init__(
            host,
            port,
            retry_until_connected,
            max_retries,
            "Dense H8",
            (OSError, ConnectionClosed),
            path=PATH,
        )
        expected = dict(
            protocol=WIRE_PROTOCOL,
            feedback_format=FEEDBACK_FORMAT,
            trust_semantics=TRUST_SEMANTICS,
            action_horizon=8,
            delay=5,
            action_coordinates="physical_commands",
            preference_granularity="whole_H8",
            assistance="live_per_source_step",
            human_execution=HUMAN_EXECUTION,
            alpha_role="advisory_only",
            human_delta_reference_role="normalization_and_display_not_execution_limit",
            cost_supervision=COST_SEMANTICS,
            prefix_coordinates="actor_physical_commands",
            alpha_update_granularity="whole_H8",
            actor_delta_filter=ACTOR_FILTER,
            handback_smoothing=HANDBACK,
            raw_feedback_before_execution=True,
            actor_correction_limit_rad=.02,
            correction_limit_coordinates="independent_physical_arm_radians_relative_to_base_and_actor",
        )
        if any(self.metadata.get(key) != value for key, value in expected.items()):
            self._ws.close()
            raise PolicyConnectionError(
                "Dense H8 requires its physical-command whole-H8 server contract"
            )
        for key in ("physical_action_tolerance", "actor_delta_ema_beta", "vr_correction_limit_rad",
                    "vr_stage_max_rad", "cost_calibration_sha256"):
            if key not in self.metadata:
                self._ws.close()
                raise PolicyConnectionError(f"Update Dense H8 server handshake: missing {key}")
        try:
            if number(self.metadata["vr_correction_limit_rad"], "vr_correction_limit_rad", minimum=0) <= 0:
                raise ValueError("VR correction budget must be positive")
            beta = number(
                self.metadata["actor_delta_ema_beta"], "actor_delta_ema_beta", minimum=0, maximum=1
            )
            if beta == 0:
                raise ValueError("actor_delta_ema_beta must be positive")
            number(
                self.metadata["physical_action_tolerance"], "physical_action_tolerance", minimum=0
            )
            stage_limits=array(self.metadata['vr_stage_max_rad'],(3,),'vr_stage_max_rad')
            if np.any(stage_limits<=0):
                raise ValueError('three positive offline-calibrated VR stage maxima required')
            text_field(self.metadata['cost_calibration_sha256'],'cost_calibration_sha256')
        except ValueError as error:
            self._ws.close()
            raise PolicyConnectionError(f"Invalid Dense H8 recording contract: {error}") from error
        self.execution_domain = "real"
        self._wire_lock = threading.RLock()
        # Dense feedback is indexed by acknowledged source steps; elapsed time
        # remains an audit field, not a legacy C8 clock-gap cutoff or cost discount.
        self.execution = RealtimeC8Execution(
            self.generate, self.select, max_interval=float("inf"), map_action=self._map_action
        )
        self.observation_preprocessor = self.boundary_provider = None
        self.vr = None
        self.fatal_error = None
        self.recording = None
        self._grip_recording_vr = None
        self.episode_recorder = None
        self._feedback_jobs = []
        self.pending_messages = []
        self._links = []
        self._outcome = "unknown"
        self._last_endpoint = None
        self._reset_actor_ema()
        self._pending_human = False
        self._pending_mix = None
        self._original_finished = False
        self._new_identity()

    @classmethod
    def from_config(cls, config, ctx):
        return cls(
            config.host,
            config.port,
            retry_until_connected=ctx.retry_until_connected,
            max_retries=ctx.max_retries,
        )

    def _new_identity(self):
        self.original_uuid, self.episode_id, self.clock_id = (uuid.uuid4().hex for _ in range(3))

    def _reset_actor_ema(self):
        self._handback = ChunkHandback()
        self._actor_ema_seed = np.zeros(14, np.float32)
        self._actor_ema_previous_proposal_id = None
        self._actor_ema_step = -1

    def _identity(self):
        return dict(
            original_uuid=self.original_uuid, episode_id=self.episode_id, clock_id=self.clock_id
        )



    def _rpc(self, operation, **payload):
        return self._exchange(dict(operation=operation, **payload))

    def generate(self, frame, prefix):
        identity = self._identity()
        frame = self._materialize(frame)
        return self._rpc(
            "generate",
            frame=frame,
            prefix=prefix,
            prefix_coordinates="actor_physical_commands",
            **identity,
        )

    def _select_wire(self, frame, history, bundle):
        frame = self._materialize(frame)
        if frame["frame_index"] and self._actor_ema_step != frame["frame_index"] - 1:
            raise ValueError("actor EMA seed requires the last successful control-step publication")
        seed = self._actor_ema_seed.copy()
        previous_id = self._actor_ema_previous_proposal_id
        response = self._rpc(
            "select",
            frame=frame,
            history=dict(frame_index=history["frame_index"], capture_time=history["capture_time"]),
            proposal_id=bundle["proposal_id"],
            cold_start=bundle.get("cold_start", False),
            continuity_start=0,
            source_step=frame["frame_index"],
            actor_ema_seed=seed,
            actor_ema_previous_proposal_id=previous_id,
            **self._identity(),
        )
        if response.get("human_execution") != HUMAN_EXECUTION:
            raise ValueError(
                "Dense H8 selection requires full human correction with advisory alpha"
            )
        array(response["policy_actions"], (8, 14), "policy_actions")
        array(response["base_actions"], (8, 14), "base_actions")
        source_step(response["source_step"])
        text_field(response["policy_version"], "policy_version")
        number(response["alpha"], "alpha", minimum=0, maximum=1)
        joint_requirement(np.zeros((8, 14), np.float32), response["human_delta_limits"])
        validate_actor_ema(response)
        if (
            response["actor_delta_ema_beta"] != self.metadata["actor_delta_ema_beta"]
            or not np.array_equal(response["actor_ema_seed"], seed)
            or response["actor_ema_previous_proposal_id"] != (previous_id or "")
        ):
            raise ValueError("server actor EMA filter / execution seed differs")
        if (
            response["proposal_id"] != bundle["proposal_id"]
            or response["source_step"] != frame["frame_index"]
            or response["capture_time"] != frame["capture_time"]
        ):
            raise ValueError("Dense H8 selection source identity differs")
        return response

    def select(self, frame, history, bundle):
        if self.vr is None:
            raise ValueError("Select DEVICE Operation VR before Dense H8 setup")
        started = time.perf_counter()
        response = self._select_wire(frame, history, bundle)
        wire_done = time.perf_counter()
        if any(response[key] != self.metadata[key] for key in
               ('actor_correction_limit_rad', 'vr_correction_limit_rad')):
            raise ValueError('selected action budget differs from the advertised physical limit')
        policy = np.asarray(response["policy_actions"], np.float32)
        phase=array(response['phase'],(3,),'phase')
        if np.any(phase<0) or not np.isclose(phase.sum(),1.,atol=1e-5,rtol=0):
            raise ValueError('current causal H8 stage probabilities required for VR haptics')
        logger.info(
            "[DENSE_H8_SELECTION_TIMING] source_step=%d wire_select_ms=%.3f total_ms=%.3f",
            response["source_step"],
            (wire_done - started) * 1000,
            (time.perf_counter() - started) * 1000,
        )
        # Only the actor plan is committed. Future operator requests do not
        # exist yet, and must not be embedded in a supposedly executed prefix.
        selection = dict(response, **self._identity(), actions=policy, rows=[])
        if self.recording is not None:
            self.recording.submit(
                "proposals",
                response["proposal_id"],
                dict({k:v for k,v in response.items() if k!="client_timings"}, **self._identity(), format=PROPOSAL_FORMAT),
            )
        return selection

    def prepare_initial(self, observation):
        self._pending_human = False
        if self._original_finished:
            self._new_identity()
            self._original_finished = False
            self._outcome, self._last_endpoint = "unknown", None
        self.execution.prepare_initial(observation, observation["_residual_capture_time"])

    def begin_replay_recording(self, recorder=None):
        if recorder is not None:
            self.episode_recorder = recorder
        if self.episode_recorder is None:
            raise ValueError("Dense H8 recording uses the active EpisodeLogger")
        if self._original_finished:
            self._new_identity()
        bundle = self.episode_recorder.episode_artifacts(
            "dense_h8", self.original_uuid,
            manifest_format="dense_h8_control_observations_v1",
            source_contract="control_observation_source_v1",
            image_storage="episode_videos",
        )
        if self.recording is bundle:
            return
        self.recording = bundle
        self.vr.start_grip_recording(bundle,self._identity,lambda:self.execution.step)
        self._grip_recording_vr = self.vr
        self._original_finished, self._outcome = False, "unknown"
        self._links = [dict(self._identity(), policy_format=WIRE_PROTOCOL)]

    def replay_episode_links(self):
        return [
            dict(
                link,
                recording_dir=str(self.episode_recorder.artifact_directory(
                    "dense_h8", link["original_uuid"]
                )),
                physical_action_tolerance=self.metadata["physical_action_tolerance"],
            )
            for link in copy.deepcopy(self._links)
        ]

    @property
    def assistance_status(self):
        active = self.execution.active
        if active is None:
            return dict(active=False)
        selection = active["selection"]
        if not selection["rows"]:
            return dict(active=False)
        mix = selection["rows"][-1]
        return dict(
            active=True,
            alpha=float(selection["alpha"]),
            applied_gain=float(mix["applied_gain"]),
            human_active=self._pending_human,
            alpha_required=float(mix["alpha_required"]),
            trust_valid=bool(mix["trust_valid"]),
            outside_reference_range=bool(mix["alpha_required"] > 1),
        )

    def _control_source(self, observation, step):
        if self.recording is not None:
            self._check_feedback()
            self.recording.control(
                dict(
                    original_uuid=self.original_uuid,
                    clock_id=self.clock_id,
                    source_step=int(step),
                    capture_time=float(observation["_residual_capture_time"]),
                ),
                observation,
                ("cam_high", "cam_left_wrist", "cam_right_wrist"),
            )

    def observe(self, observation):
        current = observation
        self._control_source(current, self.execution.step)
        try:
            self.execution.observe(current, current["_residual_capture_time"])
        finally:
            if (
                self.execution.frames
                and self.execution.frames[-1]["frame_index"] == self.execution.step
                and self.execution.frames[-1]["capture_time"] == current["_residual_capture_time"]
            ):
                # A fresh endpoint remains factual when selection/EEF projection
                # fails before the next action is published.
                self._last_endpoint = (self.clock_id, self.execution.step)
        for record in self.execution.records:
            self._complete(record)
        self.execution.records.clear()

    def _map_action(self, actor):
        selection = self.execution.active["selection"]
        step = self.execution.step
        if not self.execution.frames or self.execution.frames[-1]["frame_index"] != step:
            raise ValueError("Live VR mapping requires the current control source observation")
        self._pending_mix = None
        self._pending_human = False
        started = time.perf_counter()
        try:
            mix = self.vr.mix(actor[None], selection["human_delta_limits"])
            row = step-int(selection['source_step'])
            base = np.asarray(selection['base_actions'],np.float32)[row:row+1]
            limited = limit_correction(base,actor[None],mix['human_delta_raw'],
                                       self.metadata['actor_correction_limit_rad'],
                                       self.metadata['vr_correction_limit_rad'])
            handback, remaining = self._handback.preview(mix['human_active_arms'][0])
            mix['handback_delta_applied'] = handback[None]
            mix['handback_steps_remaining'] = remaining[None]
            mix['applied_actions'] = limited['applied_actions'] + handback[None]
            mix['correction_limit_delta'] = limited['correction_limit_delta']
            mix['actor_delta_applied'] = limited['actor_delta_applied']
            mix['human_delta_applied'] = limited['human_delta_applied']
            self.vr.conversion_audit.update(
                requested_joint_correction=limited['requested_correction'],
                applied_joint_correction=limited['applied_correction'],
                correction_limit_active=limited['correction_limit_active'],
                actor_correction_limit_rad=self.metadata['actor_correction_limit_rad'],
                vr_correction_limit_rad=self.metadata['vr_correction_limit_rad'])
            action = np.asarray(mix["applied_actions"][0], np.float32)
            self.vr.validate()
        except (ValueError, TeleopClientError) as error:
            # Keep the failing numerical inputs in the existing application log,
            # even if this episode's later save fails. No separate data writer.
            logger.error("[DENSE_H8_REJECTED_INPUT] %s", json.dumps(dict(
                **self._identity(), proposal_id=selection['proposal_id'], source_step=step,
                actor_action=np.asarray(actor).tolist(),
                **{key: np.asarray(self.vr.conversion_audit[key]).tolist() for key in (
                    'human_target_eef', 'human_eef_delta', 'vr_sequence', 'vr_frame_received_at'
                ) if key in self.vr.conversion_audit},
                error=str(error),
            )))
            if self.recording is not None:
                self.recording.submit(
                    "rejected",
                    f"{selection['proposal_id']}-{step}",
                    {
                        **self._identity(),
                        "proposal_id": selection["proposal_id"],
                        "source_step": step,
                        "actor_action": actor,
                        **self.vr.conversion_audit,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    },
                )
            raise
        finally:
            logger.info(
                "[DENSE_H8_LIVE_VR_TIMING] source_step=%d mix_check_ms=%.3f",
                step,
                (time.perf_counter() - started) * 1000,
            )
        self._pending_mix = mix
        self._pending_human = bool(mix["human_active"][0])
        # Retain the input even if transport publication fails. Only the later
        # publish acknowledgement turns this attempt into a factual action row.
        if self.recording is not None:
            self.recording.submit(
                "vr_inputs",
                f"{selection['proposal_id']}-{step}",
                {
                    **self._identity(),
                    "proposal_id": selection["proposal_id"],
                    "source_step": step,
                    **{key:value for key,value in self.vr.conversion_audit.items() if key in (
                        'human_active_hands','human_hand_order','vr_session_id','vr_sequence',
                        'vr_generation','vr_frame_received_at')},
                },
            )
        return action

    def pop(self):
        return self.execution.pop()

    def published_action(self, actual):
        if self._pending_mix is None:
            raise ValueError("Live Dense H8 publication requires the current mapped VR input")
        row = len(self.execution.active["actions"])
        self.execution.published(actual)
        selection = self.execution.active["selection"]
        self._actor_ema_seed = np.asarray(
            selection["actor_delta_filtered_normalized"][row], np.float32
        ).copy()
        self._actor_ema_previous_proposal_id = selection["proposal_id"]
        self._actor_ema_step = self.execution.step - 1
        mix = self._pending_mix
        self.execution.active["selection"]["rows"].append(mix)
        self._pending_mix = None
        self._handback.acknowledge(mix['human_active_arms'][0],mix['human_delta_applied'][0],
                                   mix['handback_delta_applied'][0],mix['handback_steps_remaining'][0])
        self.vr.feedback_vr_correction(
            mix["human_delta_raw"][0],
            self.metadata['vr_stage_max_rad'][int(np.argmax(selection['phase']))]
        )

    @property
    def human_active(self):
        return self._pending_human

    def _aggregate_rows(self, rows):
        count = len(rows)
        if not count:
            raise ValueError("H8 aggregation requires acknowledged VR rows")
        # Every item is computed at its own control observation and appended
        # only after publication. The peak is geometry telemetry; per-row
        # requests supply the learner's cost labels independently of this peak.
        per_row = np.asarray([row["alpha_required"] for row in rows], np.float64)
        result = dict(
            alpha_required=float(per_row.max()),
            alpha_required_rows=per_row,
            trust_valid=bool(
                count == 8
                and any(row["trust_valid"] for row in rows)
                and all(row["alpha_required"] == 0 or row["trust_valid"] for row in rows)
            ),
            applied_gain=np.asarray([row["applied_gain"] for row in rows], np.float32),
            human_eef_delta=np.asarray(
                [row["human_eef_delta"] for row in rows], np.float32
            ).reshape(count, 2, 6),
            eef_jacobians=np.asarray([row["eef_jacobians"][0] for row in rows], np.float32).reshape(
                count, 2, 6, 6
            ),
            eef_reference_frame=rows[0]["eef_reference_frame"],
            kinematics_sha256=rows[0]["kinematics_sha256"],
            # Sequential operator reactions are not a pair of whole plans
            # known at block start. They cannot create a preference label.
            preference_probability=0.5,
            preference_weight=0.0,
            preference_valid=False,
        )
        for key, shape, dtype in (
            ("human_delta_raw", (count, 14), np.float32),
            ("correction_limit_delta", (count, 14), np.float32),
            ("actor_delta_applied", (count, 14), np.float32),
            ("human_delta_applied", (count, 14), np.float32),
            ("handback_delta_applied", (count, 14), np.float32),
            ("handback_steps_remaining", (count, 2), np.int64),
            ("human_active_arms", (count, 2), bool),
            ("preferred_actions", (count, 14), np.float32),
            ("applied_actions", (count, 14), np.float32),
            ("human_active", (count,), bool),
        ):
            result[key] = np.asarray([row[key][0] for row in rows], dtype=dtype).reshape(shape)
        return result

    def _complete(self, record):
        selection = record["selection"]
        identity = {
            key: selection[key]
            for key in ("original_uuid", "episode_id", "clock_id", "proposal_id", "source_step")
        }
        actual = np.asarray(record["actions"], np.float32).reshape(-1, 14)
        times = np.asarray(record["times"], np.float64)
        start = selection["source_step"]
        rows = selection["rows"]
        if len(rows) != len(actual):
            raise ValueError("Dense H8 acknowledged VR rows differ from actual commands")
        if not rows:
            if self.recording is not None:
                self.recording.submit(
                    "unclosed",
                    identity["proposal_id"],
                    dict(
                        **identity,
                        executed_actions=actual,
                        capture_time=times,
                        reason="no acknowledged action rows",
                    ),
                )
            return
        mix = self._aggregate_rows(rows)
        complete = len(actual) == 8 and len(times) == 9
        partial = len(actual) < 8 and len(times) == len(actual) + 1
        if complete or partial:
            message = dict(
                format=FEEDBACK_FORMAT if complete else CENSORED_FORMAT,
                **identity,
                **mix,
                executed_actions=actual,
                source_steps=np.arange(start, start + len(actual) + 1, dtype=np.int64),
                capture_time=times,
            )
            message["trust_valid"] = bool(
                message["trust_valid"] and complete and message["human_active"].any()
            )
            if partial:
                message["reason"] = record.get("censor_reason", record.get("end_kind", "pause"))
            proposal = dict(selection, format=PROPOSAL_FORMAT)
            message = validate_feedback(
                message,
                proposal,
                physical_action_tolerance=self.metadata["physical_action_tolerance"],
                allow_partial=partial,
            )
            kind = "feedback" if complete else "censored"
            self._queue(kind, kind, identity["proposal_id"], message)
        else:
            message = dict(
                **identity,
                **mix,
                executed_actions=actual,
                capture_time=times,
                source_steps=np.arange(start, start + len(times), dtype=np.int64),
                reason=record.get("censor_reason", record.get("end_kind", "pause")),
            )
            if self.recording is not None:
                # Preserve the last acknowledged action without inventing its missing endpoint.
                self.recording.submit("unclosed", identity["proposal_id"], message)
                logger.error(
                    "Dense H8 execution saved unclosed: actions=%d endpoints=%d",
                    len(actual),
                    len(times),
                )

    def _queue(self, operation, field, key, data):
        if self.recording is None:
            raise ValueError("Begin the Dense H8 original recording before execution")
        self.recording.submit(field, key, data)
        self.pending_messages.append((operation, field, data))

    def flush_feedback(self, *, wait=True):
        messages, self.pending_messages = self.pending_messages, []

        def commit():
            for operation, field, data in messages:
                result = self._rpc(operation, **{field: data})
                if result.get("recorded") is not True:
                    raise PolicyRequestError("Dense H8 persistence was not acknowledged")

        def completed(job):
            error = job.exception()
            if error is not None:
                self.fatal_error = f"Dense H8 feedback failed: {error}"
                logger.error(self.fatal_error, exc_info=(type(error), error, error.__traceback__))

        if messages:
            future = self.execution.executor.submit(commit)
            self._feedback_jobs.append(future)
            future.add_done_callback(completed)
        if wait:
            for job in self._feedback_jobs:
                job.result()
        self._check_feedback()

    def _check_feedback(self):
        remaining = []
        for job in self._feedback_jobs:
            if job.done():
                job.result()
            else:
                remaining.append(job)
        self._feedback_jobs = remaining

    def freeze_execution(self, kind=None, *, wait=True):
        if self.execution.active is not None:
            observed = bool(
                self.execution.frames
                and self.execution.frames[-1]["frame_index"] == self.execution.step
            )
            observation = (
                self.execution.frames[-1]["observation"] if observed else self.boundary_provider()
            )
            if observation is None:
                self.censor_execution("missing actual stop endpoint")
                return
            observation = self._materialize(dict(observation=observation, frame_index=self.execution.step, capture_time=observation["_residual_capture_time"]))["observation"]
            endpoint = self.execution.step
            record = self.execution.end(
                kind=kind or "pause", capture_time=observation["_residual_capture_time"]
            )
            if not observed:
                self._control_source(observation, endpoint)
            self._last_endpoint = (self.clock_id, endpoint)
            if record is not None:
                self._complete(record)
            self.clock_id = uuid.uuid4().hex
            self._links.append(dict(self._identity(), policy_format=WIRE_PROTOCOL))
            self._reset_actor_ema()
        self.flush_feedback(wait=wait)

    def censor_execution(self, reason, *, wait=True):
        for record in self.execution.records:
            self._complete(record)
        self.execution.records.clear()
        record = self.execution.censor(reason)
        if record is not None:
            self._complete(record)
        self.clock_id = uuid.uuid4().hex
        self._links.append(dict(self._identity(), policy_format=WIRE_PROTOCOL))
        self._reset_actor_ema()
        if self.fatal_error is None:
            self.flush_feedback(wait=wait)

    def submit_operator_event(self, event):
        if event in ("learner_success", "learner_fail"):
            self._outcome = "success" if event == "learner_success" else "failure"

    def _finish_grip_recording(self):
        # RUN binds a fresh live VR mapper after a pause. The episode subscription
        # still belongs to the mapper that started it, until save/reset/close.
        if self._grip_recording_vr is not None:
            self._grip_recording_vr.stop_grip_recording(self.recording, self._identity)
            self._grip_recording_vr = None

    def finish_replay_recording(self):
        """Stage the actual outcome before the recorder freezes its save job."""
        self._finish_grip_recording()
        if (
            self.recording is not None
            and not self._original_finished
            and self._last_endpoint is not None
        ):
            clock, step = self._last_endpoint
            end = dict(
                format=END_FORMAT,
                original_uuid=self.original_uuid,
                episode_id=self.episode_id,
                clock_id=clock,
                terminal_source_step=step,
                outcome=self._outcome,
                reason="operator score" if self._outcome != "unknown" else "unscored reset",
            )
            self._queue("episode_end", "episode_end", self.original_uuid, end)
            self.flush_feedback(wait=False)
            self._original_finished = True

    def reset(self, *, wait=True):
        self.freeze_execution(wait=False)
        self._pending_human = False
        self.finish_replay_recording()
        self.execution.reset()
        self._reset_actor_ema()
        if wait:
            self.flush_feedback()

    def infer(self, observation, prev_action=None, rtc_params=None):
        if self.execution.active is not None:
            raise ValueError("Active Dense H8 uses source-step generation/select")
        frame = dict(
            observation=observation,
            frame_index=0,
            capture_time=observation["_residual_capture_time"],
        )
        bundle = dict(self.generate(frame, np.empty((0, 14), np.float32)), cold_start=True)
        response = self._select_wire(frame, frame, bundle)
        return dict(actions=response["policy_actions"])

    def close(self):
        try:
            if self.fatal_error is None:
                self.freeze_execution()
        finally:
            try:
                self._finish_grip_recording()
                self.execution.close()
                if self.fatal_error is None:
                    result = self._rpc("release")
                    if result.get("released") is not True:
                        raise PolicyRequestError("Dense H8 owner release was not acknowledged")
            finally:
                super().close()
