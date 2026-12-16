"""RTC (Real-Time Chunking) inference strategy — runs a background inference thread
at a fixed Hz rate with the RTC protocol (prev_action feedback for guided diffusion
alignment). Chooses between StreamActionBuffer linear overlap smoothing and
SmoothRL-style stitching via integration_mode.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import ClassVar

from core.registry import STRATEGY_REGISTRY
from strategy.action_buffer import StitchActionBuffer, StreamActionBuffer
from strategy.base_strategy import BackgroundLoopInferStrategy

logger = logging.getLogger(__name__)

RTC_INTEGRATION_MODES = ("blending", "stitching")


@STRATEGY_REGISTRY.register("RtcInferStrategy")
@dataclasses.dataclass
class RtcInferStrategy(BackgroundLoopInferStrategy):
    """RTC (Real-Time Chunking) strategy: fixed-Hz background loop with the RTC
    protocol (handled by RtcOpenPiPolicyClient, not here).

    YAML keys are inherited unchanged from BackgroundLoopInferStrategy
    (execute_horizon, sync_wait_ignore_gripper, inference_rate, latency_k), plus:

    - integration_mode: how a freshly arrived chunk joins the action stream —
      "blending" (default) linearly overlaps it with the buffered actions, the
      temporal-ensemble-style smoothing of RTC; "stitching" executes the newest
      chunk's actions verbatim at their latency-aligned steps and truncates the
      superseded older chunk (SmoothRL, arXiv:2608.29768). Stitching keeps every
      issued action identical to a policy output, which is what online RL on
      the rollout needs; blending trades that for averaging-based smoothness.

    Reference: Black et al., "Real-Time Execution of Action Chunking Flow
    Policies" (RTC), arXiv:2506.07339 (https://arxiv.org/abs/2506.07339).
    """

    integration_mode: str = "blending"

    _thread_name: str = dataclasses.field(default="eva-rtc-loop", init=False)
    _log_label: str = dataclasses.field(default="rtc", init=False)

    tune_fields: ClassVar[list[dict]] = [
        {"key": "execute_horizon", "label": "exec steps", "min": 1, "step": 1, "unset": "all"},
        {"key": "latency_k", "label": "latency k", "min": 0, "step": 1, "default": 0},
        {
            "key": "integration_mode",
            "label": "chunk integration",
            "type": "select",
            "default": "blending",
            "options": [
                {"value": "blending", "label": "blending"},
                {"value": "stitching", "label": "stitching"},
            ],
        },
    ]

    def __post_init__(self) -> None:
        mode = str(self.integration_mode).strip().lower()
        if mode not in RTC_INTEGRATION_MODES:
            raise ValueError(
                f"integration_mode must be one of {RTC_INTEGRATION_MODES}, "
                f"got {self.integration_mode!r}"
            )
        self.integration_mode = mode
        super().__post_init__()
        logger.info(
            "Using rtc inference strategy: execute_horizon=%s latency_k=%s integration=%s",
            self.execute_horizon if self.execute_horizon is not None else "all",
            self.latency_k if self.latency_k is not None else "unset",
            self.integration_mode,
        )

    def _make_buffer(self) -> StreamActionBuffer | StitchActionBuffer:
        """Create the action buffer backing this strategy per integration_mode."""
        if self.integration_mode == "stitching":
            return StitchActionBuffer()
        return StreamActionBuffer()
