"""ZMQ publication of RLT online transitions (pipeline v2 data plane).

The decoupled RLT pipeline (see the rlinf repo's
``examples/online_rl/rlt/PLAN_decoupled_pipeline.md``) moves training data
off the inference request path: EVA — the orchestrator and the single owner
of deployment processing — publishes what actually ran on the robot, and a
collector on the rlinf side assembles episodes and feeds the per-slot
trainers. This module is that bus on the EVA side; it mirrors
``episode_events.py`` (module-wide PUB socket, best-effort sends that never
break the control loop) but carries msgpack-numpy payloads.

Wire contract (PUB/SUB, msgpack_numpy blobs)::

    topic:   b"rl_transition"
    payload: {
        "schema": "eva_rlt_transition_v1",
        "episode_epoch": 17,          # per-episode monotonic id (int)
        "seq": 3,                     # ordering within the episode
        "state": [14],                # proprio at the chunk start
        "z_rl": [2048],               # stage-1 token features (03a)
        "ref": [20, 14],              # deployment-processed reference
        "executed": [k, 14],          # deployment-processed executed steps
                                      # (k = chunk length; HIL steps may be 1)
        "sticky_slot": 1 | None,     # per-action optimization slot
        "actor_switch": False,        # True when an RL actor drove the chunk
        "source": "policy" | "hil",
    }
    terminal message: {"schema", "episode_epoch", "terminal": True,
                       "terminal_reward": 0.0..1.0}

The ONLINE LEARNER gate governs this bus exactly like the episode-event
publisher: unconfigured or gated off → publishes are skipped (data
collection only; the on-disk episode + rescan path remains the fallback).
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np
from openpi_client import msgpack_numpy

logger = logging.getLogger(__name__)

TOPIC = b"rl_transition"
SCHEMA = "eva_rlt_transition_v1"
DEFAULT_ENDPOINT = "tcp://127.0.0.1:9401"

_lock = threading.Lock()
_socket: Any = None
_endpoint: str | None = None
_packer = msgpack_numpy.Packer()


def configure(endpoint: str) -> None:
    """Point the process-wide publisher at ``endpoint`` (idempotent).

    Binds the PUB socket immediately so the collector can connect and
    propagate its subscription before the first transition (a lazily bound
    PUB can race the first send and drop it). Reconfiguring closes the
    previous socket.
    """
    global _endpoint, _socket
    endpoint = str(endpoint)
    with _lock:
        if _endpoint == endpoint and _socket is not None:
            return
        _close_locked()
        import zmq

        context = zmq.Context.instance()
        socket = context.socket(zmq.PUB)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(endpoint)
        _socket = socket
        _endpoint = endpoint
        logger.info("[RL_TRANSITION_EVENTS] publishing on %s", endpoint)


def reset() -> None:
    """Close the publisher (tests / config reloads)."""
    with _lock:
        _close_locked()


def _close_locked() -> None:
    global _socket, _endpoint
    if _socket is not None:
        try:
            _socket.close(linger=0)
        except Exception:  # noqa: BLE001 - teardown must never raise
            pass
        _socket = None
    _endpoint = None


def publish_transition(
    *,
    episode_epoch: int,
    seq: int,
    state: np.ndarray,
    z_rl: np.ndarray,
    ref: np.ndarray,
    executed: np.ndarray,
    sticky_slot: int | None,
    actor_switch: bool,
    source: str = "policy",
) -> None:
    """Best-effort publish of one executed chunk; never raises into the loop."""
    payload = _packer.pack(
        {
            "schema": SCHEMA,
            "episode_epoch": int(episode_epoch),
            "seq": int(seq),
            "state": np.asarray(state, dtype=np.float32),
            "z_rl": np.asarray(z_rl, dtype=np.float32),
            "ref": np.asarray(ref, dtype=np.float32),
            "executed": np.asarray(executed, dtype=np.float32),
            "sticky_slot": sticky_slot,
            "actor_switch": bool(actor_switch),
            "source": str(source),
            "published_unix": time.time(),
        }
    )
    with _lock:
        if _socket is None:
            logger.debug(
                "transition publish skipped (bus not configured): epoch=%s seq=%s",
                episode_epoch,
                seq,
            )
            return
        try:
            _socket.send_multipart([TOPIC, payload])
        except Exception as error:  # noqa: BLE001 - signaling must not break control
            logger.warning("transition publish failed: %s", error)


def publish_terminal(*, episode_epoch: int, terminal_reward: float | None) -> None:
    """Close an episode on the bus; the collector flushes it to the trainers.

    ``terminal_reward=None`` marks a NON-terminal close (episode cut without
    a score — the collector flushes with terminal=False, mirroring the
    legacy serve's reset-without-score path); a float is clamped to [0, 1].
    """
    reward = None if terminal_reward is None else min(max(float(terminal_reward), 0.0), 1.0)
    payload = _packer.pack(
        {
            "schema": SCHEMA,
            "episode_epoch": int(episode_epoch),
            "terminal": True,
            "terminal_reward": reward,
            "published_unix": time.time(),
        }
    )
    with _lock:
        if _socket is None:
            return
        try:
            _socket.send_multipart([TOPIC, payload])
        except Exception as error:  # noqa: BLE001
            logger.warning("terminal publish failed: %s", error)
