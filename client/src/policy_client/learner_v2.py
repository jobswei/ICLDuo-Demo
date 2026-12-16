"""Pipeline v2 policy client — the stateless VLA feature service (③a's ①).

Decoupled RLT pipeline (see the rlinf repo's PLAN_decoupled_pipeline.md):
this client only talks to the VLA feature service (rlinf 03a, port 9210) —
an OpenPI-compatible endpoint whose response carries the raw h50 chunk plus
``z_rl`` (stage-1 token features) and ``ref_raw``. Deployment processing,
actor refinement (03b via ``actor_service.ActorServiceClient``), and
training-data publication (transition bus) happen in the orchestrator, not
here.

Differences from the v1 ``learner`` client:
- no ``select_slot`` riding (slot semantics moved to the actor request);
- no ``executed_actions`` riding (the transition bus replaces it);
- operator events are NOT forwarded to ① (stateless VLA); the orchestrator
  drains them (:meth:`take_pending_events`) and rides them on actor
  requests. The episode-reset marker is still sent (① acknowledges it, and
  the marker's ``terminal_reward`` fold keeps hardware-score parity for
  hybrid sessions).
"""

from __future__ import annotations

import logging

import numpy as np
from openpi_client import msgpack_numpy

from core.registry import POLICY_REGISTRY
from policy_client.base import PolicyBuildContext
from policy_client.learner import LearnerPolicyClient, _EPISODE_RESET_REQUEST

logger = logging.getLogger(__name__)


@POLICY_REGISTRY.register_client("learner_v2")
class LearnerV2PolicyClient(LearnerPolicyClient):
    """VLA-feature-service client for the decoupled (v2) RLT pipeline."""

    def __init__(self, *args, **kwargs):
        # select_slot semantics live on the actor request in v2.
        kwargs.pop("select_slot", None)
        super().__init__(*args, **kwargs)
        self._select_slot = None

    @classmethod
    def from_config(cls, config, ctx: PolicyBuildContext) -> "LearnerV2PolicyClient":
        options = config.get("backend_options", {})
        return cls(
            config.host,
            config.port,
            send_episode_reset=bool(options.get("send_episode_reset", True)),
            operator_topic=options.get("operator_topic", "/eva/operator_action"),
            select_slot=None,
            retry_until_connected=ctx.retry_until_connected,
            max_retries=ctx.max_retries,
        )

    def take_pending_events(self) -> list[str]:
        """Drain queued operator events (DDS forwarder + console verbs).

        The orchestrator rides them on actor-service requests; nothing goes
        to the stateless VLA endpoint.
        """
        return self._drain_pending_events()

    def infer(
        self,
        observation: dict,
        prev_action: np.ndarray | None = None,
        rtc_params: dict | None = None,
    ) -> dict:
        # ① is stateless: strip everything that would ride in v1. The full
        # response (actions + z_rl + ref_raw) reaches the orchestrator via
        # fetch_action_chunk, which stashes the extras.
        observation = {k: v for k, v in dict(observation).items()
                       if k not in ("executed_actions", "operator_events")}
        packed = self._packer.pack(observation)
        self._ws.send(packed)
        response = msgpack_numpy.unpackb(self._ws.recv())
        if not isinstance(response, dict) or "actions" not in response:
            raise ValueError(f"VLA feature service malformed response: {type(response)}")
        return response

    def reset(self) -> None:
        """Send the episode-reset marker (v1 behavior; ① acks statelessly).

        terminal_reward folding keeps hardware-score parity, though in v2
        the authoritative terminal goes over the transition bus.
        """
        if not self._send_episode_reset:
            return
        payload = {**_EPISODE_RESET_REQUEST}
        with self._events_lock:
            pending = self._pending_events
            self._pending_events = []
        terminal = {"learner_success": 1.0, "learner_fail": 0.0}
        scores = [terminal[event] for event in pending if event in terminal]
        if scores:
            payload["terminal_reward"] = scores[-1]
        try:
            self._ws.send(self._packer.pack(payload))
            response = self._ws.recv()
            if isinstance(response, bytes):
                msgpack_numpy.unpackb(response)
        except Exception:  # noqa: BLE001 - reset must never raise into the app loop
            logger.warning("VLA service episode-reset marker failed", exc_info=True)
