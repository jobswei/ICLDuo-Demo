"""ZMQ publication of RL episode-save events (replaces the .done marker files).

The rollout ``EpisodeLogger`` publishes one ``rl_episode_saved`` message after
an episode's parquet, videos, and metadata have all been flushed. External
learners (RLinf RLT HIL ingestion, EXPO rollout ingestion) subscribe over ZMQ
instead of watching the filesystem for completion markers: the dataset on disk
stays a data store, never a signaling channel between EVA and a learner.

Wire contract (PUB/SUB, JSON payload)::

    topic:   b"rl_episode_saved"
    payload: {
        "schema": "eva_rl_episode_saved_v1",
        "episode_index": 3,
        "log_dir": "/abs/path/work_dirs/rl/rlt_online",
        "completed_unix": 1760000000.0,
        "meta": {"rlt_slot": 1, "learner_score": 1, "tasks": [...], ...},
    }

``meta`` is the episode's ``episodes.jsonl`` row as of the save (task, length,
intervention stats, learner score, RLT slot). Delivery is best-effort PUB
semantics: subscribers must be running to receive events, so ingestion
daemons start alongside the learner (see rlinf ``run.py online``).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TOPIC = b"rl_episode_saved"
SCHEMA = "eva_rl_episode_saved_v1"
DEFAULT_ENDPOINT = "tcp://127.0.0.1:9400"

_lock = threading.Lock()
_socket: Any = None
_endpoint: str | None = None


def configure(endpoint: str) -> None:
    """Point the process-wide publisher at ``endpoint`` (idempotent).

    Binds the PUB socket immediately so subscribers can connect and propagate
    their subscriptions before the first episode is saved (a lazily bound PUB
    can race the first send and drop it). Reconfiguring closes the previous
    socket.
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
        logger.info("[RL_EPISODE_EVENTS] publishing on %s", endpoint)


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


def publish_episode_saved(
    *,
    episode_index: int,
    log_dir: str | Path,
    meta: dict[str, Any],
) -> None:
    """Best-effort publish; a signaling failure must never fail the save."""
    payload = json.dumps(
        {
            "schema": SCHEMA,
            "episode_index": int(episode_index),
            "log_dir": str(Path(log_dir).resolve()),
            "completed_unix": time.time(),
            "meta": dict(meta),
        },
        default=str,
    ).encode("utf-8")
    global _socket
    with _lock:
        if _socket is None:
            logger.warning(
                "episode event publish skipped (no endpoint configured): "
                "episode=%s",
                episode_index,
            )
            return
        try:
            _socket.send_multipart([TOPIC, payload])
            logger.info(
                "[RL_EPISODE_SAVED] episode=%s log_dir=%s", episode_index, log_dir
            )
        except Exception as error:  # noqa: BLE001 - signaling must not break saving
            logger.warning("episode event publish failed: %s", error)
