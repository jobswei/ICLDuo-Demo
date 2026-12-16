"""Synchronous R1 Lite action-chunk smoothing with EMA post-processing."""

from __future__ import annotations

import dataclasses
import logging
from typing import ClassVar

import numpy as np

from core.registry import STRATEGY_REGISTRY
from strategy.base_strategy import BaseInferStrategy, FetchChunkFn

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class ActionChunkSmoother:
    """Apply pi_r1lite's joint EMA/max-step and gripper vote post-processing."""

    chunk_smooth_window: int = 3
    joint_ema_alpha: float = 0.65
    joint_max_step: float = 0.08
    smooth_actions: bool = True
    gripper_vote: bool = True
    # A step votes "open" when its raw value >= the open threshold. The
    # extremes are forced: open_threshold >= gripper_open_value always closes,
    # open_threshold <= gripper_close_value always opens (saturated outputs sit
    # exactly at the bounds, so an inclusive compare alone could never close
    # them).
    gripper_vote_open_threshold: float = 50.0
    gripper_min_vote_fraction: float = 0.6
    gripper_indices: tuple[int, ...] = (6, 13)
    gripper_open_value: float = 100.0
    gripper_close_value: float = 0.0
    previous_action: np.ndarray | None = dataclasses.field(default=None, init=False)
    _gripper_commands: dict[int, float] = dataclasses.field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.chunk_smooth_window = int(self.chunk_smooth_window)
        if self.chunk_smooth_window < 1 or self.chunk_smooth_window % 2 == 0:
            raise ValueError("chunk_smooth_window must be a positive odd integer")
        self.joint_ema_alpha = float(self.joint_ema_alpha)
        if not 0.0 < self.joint_ema_alpha <= 1.0:
            raise ValueError("joint_ema_alpha must be in (0, 1]")
        self.joint_max_step = float(self.joint_max_step)
        if self.joint_max_step < 0.0:
            raise ValueError("joint_max_step must be non-negative")
        self.gripper_vote_open_threshold = float(self.gripper_vote_open_threshold)
        if not 0.0 <= self.gripper_vote_open_threshold <= 100.0:
            raise ValueError("gripper_vote_open_threshold must be in [0, 100]")
        self.gripper_min_vote_fraction = float(self.gripper_min_vote_fraction)
        if not 0.5 <= self.gripper_min_vote_fraction <= 1.0:
            raise ValueError("gripper_min_vote_fraction must be in [0.5, 1]")
        self.gripper_indices = tuple(int(index) for index in self.gripper_indices)

    def reset(self) -> None:
        self.previous_action = None
        self._gripper_commands.clear()

    def smooth_chunk(self, actions: np.ndarray) -> np.ndarray:
        chunk = np.asarray(actions, dtype=np.float32).copy()
        if chunk.ndim != 2:
            raise ValueError(f"Expected action chunk with 2 dims, got {chunk.shape}")
        if len(chunk) == 0:
            return chunk
        if any(index < 0 or index >= chunk.shape[1] for index in self.gripper_indices):
            raise ValueError(
                f"gripper_indices {self.gripper_indices} exceed action dimension {chunk.shape[1]}"
            )

        if self.smooth_actions:
            chunk = self._smooth_joint_targets(chunk)
        if self.gripper_vote:
            self._stabilize_grippers(chunk)
        self.previous_action = chunk[-1].copy()
        return chunk

    def _joint_indices(self, action_dim: int) -> np.ndarray:
        grippers = set(self.gripper_indices)
        return np.asarray([index for index in range(action_dim) if index not in grippers])

    def _smooth_joint_targets(self, chunk: np.ndarray) -> np.ndarray:
        joint_indices = self._joint_indices(chunk.shape[1])
        if len(joint_indices) == 0:
            return chunk
        smoothed = chunk.copy()
        window = self.chunk_smooth_window
        if window > 1 and len(chunk) > 1:
            radius = window // 2
            padded = np.pad(
                smoothed[:, joint_indices],
                ((radius, radius), (0, 0)),
                mode="edge",
            )
            averaged = np.empty_like(smoothed[:, joint_indices])
            for index in range(len(smoothed)):
                averaged[index] = np.mean(padded[index : index + window], axis=0)
            smoothed[:, joint_indices] = averaged

        last = None if self.previous_action is None else self.previous_action[joint_indices].copy()
        for index in range(len(smoothed)):
            current = smoothed[index, joint_indices].copy()
            if last is not None:
                current = self.joint_ema_alpha * current + (1.0 - self.joint_ema_alpha) * last
                if self.joint_max_step > 0.0:
                    current = last + np.clip(
                        current - last, -self.joint_max_step, self.joint_max_step
                    )
            smoothed[index, joint_indices] = current
            last = current
        return smoothed

    def _stabilize_grippers(self, chunk: np.ndarray) -> None:
        for index in self.gripper_indices:
            previous = self._gripper_commands.get(index, float(self.gripper_open_value))
            values = np.asarray(chunk[:, index], dtype=np.float32).reshape(-1)
            open_threshold = float(self.gripper_vote_open_threshold)
            if open_threshold >= float(self.gripper_open_value):
                # Force-closed corner. Saturated binary outputs sit at exactly
                # the open value, so an inclusive >= would still let them vote
                # open; at/above the open value nothing can vote open.
                open_votes = 0.0
            elif open_threshold <= float(self.gripper_close_value):
                # Force-open corner: at/below the close value everything votes
                # open, even fully-closed outputs.
                open_votes = 1.0
            else:
                open_votes = float(np.mean(values >= open_threshold))
            if open_votes >= self.gripper_min_vote_fraction:
                command = float(self.gripper_open_value)
            elif open_votes <= 1.0 - self.gripper_min_vote_fraction:
                command = float(self.gripper_close_value)
            else:
                command = previous
            chunk[:, index] = command
            self._gripper_commands[index] = command


@STRATEGY_REGISTRY.register("SyncEmaInferStrategy")
@dataclasses.dataclass
class SyncEmaInferStrategy(BaseInferStrategy):
    """Synchronous R1 Lite strategy with chunk-local and recursive EMA smoothing."""

    chunk_smooth_window: int = 3
    joint_ema_alpha: float = 0.65
    joint_max_step: float = 0.08
    smooth_actions: bool = True
    # Gripper vote binarization (snap to open/close by chunk vote instead of
    # following the model's raw gripper values). The vote parameters below only
    # apply while this is on.
    gripper_vote: bool | None = None
    # Deprecated pre-rename spelling of gripper_vote; still accepted from old
    # configs and resolved in __post_init__ (an explicit gripper_vote wins).
    smooth_grippers: bool | None = None
    # Open-vote cut on the raw gripper scale: a step votes "open" when its
    # value >= this threshold. Deprecated pre-rename spelling
    # gripper_vote_threshold is still accepted (an explicit new key wins).
    gripper_vote_open_threshold: float | None = None
    gripper_vote_threshold: float | None = None
    gripper_min_vote_fraction: float = 0.6
    gripper_indices: tuple[int, ...] = (6, 13)
    gripper_open_value: float = 100.0
    gripper_close_value: float = 0.0
    _smoother: ActionChunkSmoother = dataclasses.field(init=False)

    # v2 decoupled pipeline (see the rlinf PLAN_decoupled_pipeline.md): an
    # optional callable(full_processed_chunk [T, D] -> chunk to execute
    # pre-processing [k, D]) attached by the orchestrator when an RL actor
    # drives. It receives the deployment-rendered plan and returns the
    # actor's chunk; the execution smoother (unchanged state machine) then
    # processes it. None (default) keeps the plain VLA path bit-identical.
    chunk_refiner = None
    # The full processed chunk of the latest fetch — the deployment-rendered
    # reference the actor conditioned on and the training BC target. The
    # ref-rendering uses its own smoother state machine (same params, same
    # last-executed anchor) so the execution EMA chain stays untouched.
    _ref_smoother = None
    last_full_smoothed_chunk = None

    tune_fields: ClassVar[list[dict]] = [
        {"key": "execute_horizon", "label": "exec steps", "min": 1, "step": 1, "unset": "all"},
        {"key": "chunk_smooth_window", "label": "chunk window", "min": 1, "step": 2},
        {
            "key": "joint_ema_alpha",
            "label": "joint EMA alpha",
            "min": 0.01,
            "max": 1.0,
            "step": 0.01,
        },
        {"key": "joint_max_step", "label": "joint max step", "min": 0.0, "step": 0.001},
        {
            "key": "gripper_vote",
            "label": "gripper vote",
            "type": "boolean",
            "default": True,
        },
        {
            "key": "gripper_vote_open_threshold",
            "label": "vote cut: ≥ → open",
            "min": 0.0,
            "max": 100.0,
            "step": 1.0,
        },
        {
            "key": "gripper_min_vote_fraction",
            "label": "min open-vote frac",
            "min": 0.5,
            "max": 1.0,
            "step": 0.01,
        },
    ]

    def __post_init__(self) -> None:
        if self.smooth_grippers is not None:
            logger.warning(
                "smooth_grippers is deprecated; rename the config arg to gripper_vote"
            )
            if self.gripper_vote is None:
                self.gripper_vote = self.smooth_grippers
        if self.gripper_vote is None:
            self.gripper_vote = True
        self.gripper_vote = bool(self.gripper_vote)
        # Keep the legacy attribute readable (episode metadata, old callers).
        self.smooth_grippers = self.gripper_vote
        if self.gripper_vote_threshold is not None:
            logger.warning(
                "gripper_vote_threshold is deprecated; rename the config arg to "
                "gripper_vote_open_threshold"
            )
            if self.gripper_vote_open_threshold is None:
                self.gripper_vote_open_threshold = self.gripper_vote_threshold
        if self.gripper_vote_open_threshold is None:
            self.gripper_vote_open_threshold = 50.0
        self._smoother = ActionChunkSmoother(
            chunk_smooth_window=self.chunk_smooth_window,
            joint_ema_alpha=self.joint_ema_alpha,
            joint_max_step=self.joint_max_step,
            smooth_actions=self.smooth_actions,
            gripper_vote=self.gripper_vote,
            gripper_vote_open_threshold=self.gripper_vote_open_threshold,
            gripper_min_vote_fraction=self.gripper_min_vote_fraction,
            gripper_indices=self.gripper_indices,
            gripper_open_value=self.gripper_open_value,
            gripper_close_value=self.gripper_close_value,
        )
        self.chunk_smooth_window = self._smoother.chunk_smooth_window
        self.joint_ema_alpha = self._smoother.joint_ema_alpha
        self.joint_max_step = self._smoother.joint_max_step
        # Keep the legacy attribute readable (old callers); the resolved value
        # lives on gripper_vote_open_threshold.
        self.gripper_vote_threshold = self.gripper_vote_open_threshold = (
            self._smoother.gripper_vote_open_threshold
        )
        self.gripper_min_vote_fraction = self._smoother.gripper_min_vote_fraction
        self.gripper_indices = self._smoother.gripper_indices
        super().__post_init__()
        logger.info(
            "Using SYNC-EMA strategy: execute_horizon=%s window=%d alpha=%.3f max_step=%.4f",
            self.execute_horizon if self.execute_horizon is not None else "all",
            self.chunk_smooth_window,
            self.joint_ema_alpha,
            self.joint_max_step,
        )

    def take_or_fetch_chunk(self, prompt: str, fetch_chunk: FetchChunkFn) -> np.ndarray:
        start_step = self._current_chunk_end_step()
        fetched = fetch_chunk(prompt, None)
        # Process the FULL fetched chunk, then execute the first
        # execute_horizon steps: the smoothing window and any gripper vote
        # see the whole served horizon (h50 for the JAX/RLT VLA deployments),
        # matching the server-side plan instead of a pre-cropped stub. The
        # EMA's previous_action anchor stays the last EXECUTED step, not the
        # plan's tail.
        if self.chunk_refiner is None:
            smoothed = self._smoother.smooth_chunk(fetched)
            self.last_full_smoothed_chunk = smoothed
            chunk = self._crop_chunk(smoothed)
        else:
            # v2 actor path: render the deployment view of the plan with a
            # separate state machine (the BC target / actor conditioning),
            # then let the refiner produce the executing chunk and process
            # it through the execution smoother as usual.
            if self._ref_smoother is None:
                self._ref_smoother = ActionChunkSmoother(
                    chunk_smooth_window=self.chunk_smooth_window,
                    joint_ema_alpha=self.joint_ema_alpha,
                    joint_max_step=self.joint_max_step,
                    smooth_actions=self.smooth_actions,
                    gripper_vote=self.gripper_vote,
                    gripper_vote_open_threshold=self.gripper_vote_open_threshold,
                    gripper_min_vote_fraction=self.gripper_min_vote_fraction,
                    gripper_indices=self.gripper_indices,
                    gripper_open_value=self.gripper_open_value,
                    gripper_close_value=self.gripper_close_value,
                )
            self.last_full_smoothed_chunk = self._ref_smoother.smooth_chunk(fetched)
            refined = self.chunk_refiner(self.last_full_smoothed_chunk)
            chunk = self._crop_chunk(self._smoother.smooth_chunk(refined))
        for smoother in (self._smoother, self._ref_smoother):
            if smoother is None:
                continue
            joint_indices = smoother._joint_indices(chunk.shape[1])
            if smoother.previous_action is None:
                smoother.previous_action = chunk[-1].copy()
            elif len(joint_indices):
                smoother.previous_action[joint_indices] = chunk[-1, joint_indices]
        self._activate_chunk(chunk, start_step)
        return chunk

    def prepare_warmup_chunk(self, prompt: str, fetch_chunk: FetchChunkFn) -> np.ndarray:
        """Fetch warmup data without changing the smoother's execution history."""
        return self._crop_chunk(fetch_chunk(prompt, None))

    def reset(self) -> None:
        if hasattr(self, "_smoother"):
            self._smoother.reset()
        if getattr(self, "_ref_smoother", None) is not None:
            self._ref_smoother.reset()
        self.last_full_smoothed_chunk = None
        super().reset()
