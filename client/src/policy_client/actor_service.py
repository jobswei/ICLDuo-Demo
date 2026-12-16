"""Client for the RLT actor service (pipeline v2 ③, rlinf 03b_serve_actor).

A small side-service client (not a POLICY_REGISTRY policy — it never drives
the robot on its own; the orchestrator calls it between the VLA fetch and
execution when an RL slot is acting). Lifecycle mirrors the RL standby
policy client: built at setup, closed on workspace teardown, best-effort —
a refused connection surfaces as an error state and never blocks setup.
"""

from __future__ import annotations

import time

import numpy as np

from policy_client._ws import connect_ws


class ActorServiceClient:
    """Stateless request/response client for the actor refinement service."""

    def __init__(self, host: str, port: int):
        self._host = host
        self._port = int(port)
        self._ws = None
        self._packer = None
        self.metadata: dict = {}
        self.last_error: str = ""
        self.last_request_ms: float | None = None
        self.last_monotonic: float | None = None

    # -- lifecycle ---------------------------------------------------------

    def connect(self) -> bool:
        """Best-effort connect; False + ``last_error`` on failure."""
        from openpi_client import msgpack_numpy
        import websockets

        self.close()
        try:
            self._ws, metadata = connect_ws(
                self._host,
                self._port,
                retry_until_connected=False,
                max_retries=0,
                server_label="rlt actor service",
                retry_errors=(
                    ConnectionRefusedError,
                    OSError,
                    websockets.exceptions.InvalidMessage,
                ),
            )
        except Exception as error:  # noqa: BLE001 - offline actor never blocks
            self.last_error = str(error)
            return False
        self._packer = msgpack_numpy.Packer()
        self.metadata = dict(metadata or {})
        self.last_error = ""
        return True

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:  # noqa: BLE001 - teardown must never raise
                pass
        self._ws = None
        self._packer = None

    @property
    def connected(self) -> bool:
        return self._ws is not None

    # -- requests ----------------------------------------------------------

    def infer(
        self,
        *,
        z_rl: np.ndarray,
        proprio: np.ndarray,
        ref: np.ndarray,
        slot: int | None,
        operator_events: list[str] | None = None,
    ) -> dict | None:
        """Refine one processed reference; None + ``last_error`` on failure.

        ``ref`` is the EVA-side cropped 20-step deployment-processed chunk
        (``processed[:20]`` — the orchestrator crops, not the service).
        """
        from openpi_client import msgpack_numpy

        if self._ws is None:
            self.last_error = "actor service not connected"
            return None
        request: dict = {
            "z_rl": np.asarray(z_rl, dtype=np.float32),
            "proprio": np.asarray(proprio, dtype=np.float32),
            "ref": np.asarray(ref, dtype=np.float32),
        }
        if slot is not None:
            request["slot"] = int(slot)
        if operator_events:
            request["operator_events"] = list(operator_events)
        started = time.monotonic()
        try:
            self._ws.send(self._packer.pack(request))
            response = msgpack_numpy.unpackb(self._ws.recv())
        except Exception as error:  # noqa: BLE001 - actor down = fallback path
            self.last_error = str(error)
            self.close()
            return None
        self.last_request_ms = (time.monotonic() - started) * 1000.0
        self.last_monotonic = time.monotonic()
        self.last_error = ""
        return response
