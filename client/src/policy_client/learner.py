"""Online-learner backend — generic WebSocket client for a learner policy server.

Any online learning stack (RLT actor-critic, RECAP-style advantage
conditioning, future methods) can drive the robot through EVA by running one
server that implements the learner policy protocol:

* Transport — WebSocket carrying msgpack-numpy frames, same as the openpi
  backend. The server sends a handshake metadata frame whose ``learner``
  field names the method (shown in logs/UI); the client does not interpret
  anything beyond connection health.
* Inference — one request per action chunk: the standard observation dict
  (``images`` / ``state`` / ``prompt``, optionally ``prev_action``), answered
  with ``{"actions": ndarray[T, action_dim]}``. Whatever routing, ensemble,
  or conditioning the method performs is server-side and invisible here.
* Episode boundary — ``reset()`` sends a marker frame so the server can
  close the current transition sequence. Servers that learn nothing across
  episodes may ignore it.
* Operator events — success/fail scoring and method-specific switches
  (e.g. handing control to an RL policy) are published on the DDS operator
  topic and read by the server directly; the client carries no event
  payload. The event labels are method-agnostic (``learner_success``,
  ``learner_fail``, ``learner_switch_policy``) and each server interprets
  the ones it knows.

Swapping learners is a configuration change (server address plus the
strategy parameters in the RL workspace config), not a code change.
"""

from __future__ import annotations

import logging
import threading

import numpy as np
from openpi_client import msgpack_numpy

from core.config import ConfigDict
from core.registry import POLICY_REGISTRY
from policy_client.base import PolicyBuildContext
from policy_client.openpi import OpenPiPolicyClient

logger = logging.getLogger(__name__)

#: Marker frame sent on ``reset()``; the server answers with an
#: action-free acknowledgement the client discards.
_EPISODE_RESET_REQUEST = {"__learner_episode_reset__": True}

#: Operator events that carry the 0-1 episode outcome to the trainer. The
#: ONLINE LEARNER gate (``learner_events_enabled``) filters exactly these:
#: control-plane events (policy switches) always ride through, scoring stops
#: the moment the session runs in offline data-collection mode.
_SCORE_EVENTS = frozenset({"learner_success", "learner_fail"})


class _OperatorEventForwarder:
    """Process-wide DDS subscription that routes operator events to a client.

    Reconnecting the policy (RL setup with force_reconnect) builds a fresh
    client; a node per client re-registered ``eva_learner_operator_forwarder``
    in the ROS graph every cycle and left the previous spin thread to crash
    ("Publisher already registered", "generator already executing"). One node
    and one spin thread per topic, shared by every client, avoids both; events
    route to the most recently constructed client because only it serves
    inference.
    """

    def __init__(self, topic: str) -> None:
        import rclpy
        from std_msgs.msg import String

        if not rclpy.ok():
            rclpy.init()
        self._lock = threading.Lock()
        self._sink: LearnerPolicyClient | None = None
        self._node = rclpy.create_node("eva_learner_operator_forwarder")

        def on_event(message: String) -> None:
            with self._lock:
                sink = self._sink
            if sink is not None:
                with sink._events_lock:
                    sink._pending_events.append(message.data)

        self._node.create_subscription(String, topic, on_event, 10)
        threading.Thread(target=rclpy.spin, args=(self._node,), daemon=True).start()

    def set_sink(self, client: "LearnerPolicyClient") -> None:
        with self._lock:
            self._sink = client


_OPERATOR_FORWARDERS: dict[str, _OperatorEventForwarder] = {}
_OPERATOR_FORWARDERS_LOCK = threading.Lock()


def _acquire_operator_forwarder(topic: str) -> _OperatorEventForwarder | None:
    """Return the shared forwarder for ``topic``, creating it on first use.

    A missing rclpy or an initialization failure disables forwarding with a
    warning — inference still works, the server just never sees operator
    events.
    """
    with _OPERATOR_FORWARDERS_LOCK:
        existing = _OPERATOR_FORWARDERS.get(topic)
    if existing is not None:
        return existing
    try:
        forwarder = _OperatorEventForwarder(topic)
    except ImportError:
        logger.warning("rclpy unavailable; learner operator events will not be forwarded")
        return None
    except Exception:  # noqa: BLE001 - event forwarding is best-effort
        logger.warning("rclpy init failed; learner events will not forward", exc_info=True)
        return None
    with _OPERATOR_FORWARDERS_LOCK:
        return _OPERATOR_FORWARDERS.setdefault(topic, forwarder)


@POLICY_REGISTRY.register_client("learner")
class LearnerPolicyClient(OpenPiPolicyClient):
    """Client for a learner policy server implementing the protocol above.

    Configuration keys (policy client section):

    * ``host`` / ``port`` — learner policy server address.
    * ``backend_options.send_episode_reset`` (default True) — notify the
      server on ``reset()`` so it can close the current transition sequence.
    * ``backend_options.select_slot`` (optional int) — RLT per-action slot
      id. When set (>=1), every inference request carries the operator event
      ``rlinf_switch_rl:<id>`` so the server keeps this policy slot active
      (per-action optimization: one error-prone action per slot, with its
      own actor, critic and 0-1 reward). The server treats the event as a
      sticky selection, so re-sending it each request is idempotent and
      survives server restarts. ``select_slot=0`` selects the VLA reference
      slot: requests carry ``rlinf_switch_vla`` and the server answers with
      chunks from its built-in stage-1 VLA (no separate JAX server needed).

    The handshake metadata (``.metadata``) reports which learner answered,
    e.g. ``{"learner": "rlt", "version": 1}``.
    """

    def __init__(
        self,
        host: str,
        port: int,
        send_episode_reset: bool = True,
        operator_topic: str | None = "/eva/operator_action",
        select_slot: int | None = None,
        retry_until_connected: bool = True,
        max_retries: int = 0,
    ) -> None:
        super().__init__(
            host, port, retry_until_connected=retry_until_connected, max_retries=max_retries
        )
        self._send_episode_reset = send_episode_reset
        self._select_slot = None if select_slot is None else int(select_slot)
        self._pending_events: list[str] = []
        self._events_lock = threading.Lock()
        # ONLINE LEARNER gate, toggled by the app (``apply_learner_gate``).
        # False = offline data-collection mode: score events are dropped at
        # drain time so no terminal reward reaches the trainer. Defaults on
        # so a bare client keeps the original always-forward behavior.
        self.learner_events_enabled = True
        self._operator_subscriber = self._attach_operator_forwarder(operator_topic)

    @classmethod
    def from_config(cls, config: ConfigDict, ctx: PolicyBuildContext) -> LearnerPolicyClient:
        """Build a learner client; server address and options come from the policy config."""
        options = config.get("backend_options", {})
        select_slot = options.get("select_slot")
        return cls(
            config.host,
            config.port,
            send_episode_reset=bool(options.get("send_episode_reset", True)),
            operator_topic=options.get("operator_topic", "/eva/operator_action"),
            select_slot=None if select_slot is None else int(select_slot),
            retry_until_connected=ctx.retry_until_connected,
            max_retries=ctx.max_retries,
        )

    @property
    def learner_name(self) -> str | None:
        """Name the server reported in its handshake, e.g. ``"rlt"``."""
        name = self.metadata.get("learner") if isinstance(self.metadata, dict) else None
        return str(name) if name else None

    def _attach_operator_forwarder(self, topic: str | None):
        """Route events from the shared DDS subscription into this client.

        Events seen between inference calls ride the next request as the
        ``operator_events`` list, keeping the server free of any ROS
        dependency. An explicit ``operator_topic=None`` disables forwarding;
        attach to the process-wide forwarder (created on first use) instead
        of a per-client node so reconnects never duplicate the ROS graph.
        """
        if topic is None:
            return None
        forwarder = _acquire_operator_forwarder(topic)
        if forwarder is not None:
            forwarder.set_sink(self)
        return forwarder

    def _drain_pending_events(self) -> list[str]:
        """Atomically take the queued operator events, honoring the gate.

        Offline mode (``learner_events_enabled`` False) drops the score
        events here — the single choke point for both ingress paths (the DDS
        forwarder and ``submit_operator_event``).
        """
        with self._events_lock:
            pending = self._pending_events
            self._pending_events = []
        if not self.learner_events_enabled:
            pending = [event for event in pending if event not in _SCORE_EVENTS]
        return pending

    def set_select_slot(self, slot: int | None) -> None:
        """Retarget the per-request slot event (live policy switching).

        Mid-rollout acting/standby swaps (``switch_rl_policy_live``) mutate
        this instead of reconnecting: the next inference request rides the
        new slot's switch event and the server keeps following it. Only
        meaningful for backends that ride ``select_slot`` at all (the v2
        client ignores it — slot semantics live on the actor request).
        """
        self._select_slot = None if slot is None else int(slot)

    def submit_operator_event(self, event: str) -> None:
        """Queue one operator event as if the DDS forwarder had received it.

        Console-originated actions that mirror a hardware operator event (the
        browser's SUCCESS/FAIL score buttons = ``learner_success`` /
        ``learner_fail``) need the same delivery: ride the next infer request,
        or fold into the episode-reset marker's ``terminal_reward`` when the
        score press and the reset land together.
        """
        with self._events_lock:
            self._pending_events.append(str(event))

    def reset(self) -> None:
        """Tell the server an episode ended so it can close its sequence.

        Fire-and-forget: a server that is momentarily unavailable logs a
        warning but must not break the operator's reset flow. Servers that
        keep no per-episode state simply ignore the marker.

        A sniffed success/fail score that never rode an infer request (the
        score press and the reset land together at episode end) is folded
        into the marker as ``terminal_reward`` so the server's flush carries
        the outcome. Scores are 0-1: fail folds to 0.0, matching the
        per-action 0-1 reward the RLT trainer consumes.
        """
        if not self._send_episode_reset:
            return
        payload = {**_EPISODE_RESET_REQUEST}
        pending = self._drain_pending_events()
        terminal = {
            "learner_success": 1.0,
            "learner_fail": 0.0,
        }
        scores = [terminal[event] for event in pending if event in terminal]
        if scores:
            payload["terminal_reward"] = scores[-1]
        try:
            self._ws.send(self._packer.pack(payload))
            response = self._ws.recv()
            if isinstance(response, bytes):
                msgpack_numpy.unpackb(response)
        except Exception:  # noqa: BLE001 - reset must never raise into the app loop
            logger.warning(
                "Learner episode-reset marker failed; server will infer the boundary",
                exc_info=True,
            )

    def infer(
        self,
        observation: dict,
        prev_action: np.ndarray | None = None,
        rtc_params: dict | None = None,
    ) -> dict:
        """Return the server's action chunk, forwarding any pending events.

        A configured ``select_slot`` rides every request first as
        ``rlinf_switch_rl:<id>``: the server keeps that policy slot active
        (sticky selection), so the acting policy entry in the RL workspace
        config pins the actor + critic pair the operator chose for the
        error-prone action being optimized. ``select_slot=0`` is the VLA
        reference slot: it rides ``rlinf_switch_vla`` instead, and the server
        answers with the reference chunks straight from its built-in stage-1
        VLA — the same switch path the Joy-Con d-pad and the browser switch
        button funnel into.
        """
        events = self._drain_pending_events()
        if self._select_slot is not None:
            events.insert(
                0,
                "rlinf_switch_vla"
                if self._select_slot == 0
                else f"rlinf_switch_rl:{self._select_slot}",
            )
        # Deployment-processed steps executed since the previous request: ride
        # the request so the server records them as the transition actions
        # (trainers receive what the robot actually ran, EMA/vote included).
        executed = (
            observation.pop("executed_actions", None)
            if isinstance(observation, dict)
            else None
        )
        if executed is not None:
            observation = {**observation, "executed_actions": np.asarray(executed)}
        if events:
            observation = {**observation, "operator_events": events}
        return super().infer(observation, prev_action=prev_action, rtc_params=rtc_params)
