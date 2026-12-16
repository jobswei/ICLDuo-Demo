"""EVA SSH policy-forward lifecycle, adapted to take endpoints from client config."""
from __future__ import annotations

import contextlib
import logging
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import psutil

LOCAL_HOST = "127.0.0.1"
logger = logging.getLogger("iclduo.client.ssh")


def existing_forward(local_port: int, target: str, remote_port: int) -> bool:
    """Reuse only a listener owned by the requested SSH forwarding command."""
    listeners = [
        connection
        for connection in psutil.net_connections(kind="tcp")
        if connection.status == psutil.CONN_LISTEN
        and connection.laddr.port == local_port
        and connection.laddr.ip in {LOCAL_HOST, "0.0.0.0", "::", "::1"}
    ]
    if not listeners:
        return False
    owners = {connection.pid for connection in listeners}
    if None in owners:
        raise RuntimeError(f"Port {local_port} is occupied; its owner cannot be verified")
    expected = {
        f"{local_port}:127.0.0.1:{remote_port}",
        f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
    }
    for pid in owners:
        process = psutil.Process(pid)
        args = process.cmdline()
        forwards = {args[index + 1] for index, value in enumerate(args[:-1]) if value == "-L"}
        forwards.update(value[2:] for value in args if value.startswith("-L") and value != "-L")
        if process.name() != "ssh" or target not in args or not (forwards & expected):
            raise RuntimeError(
                f"Port {local_port} is occupied by PID {pid}, "
                f"which is not the expected SSH forward to {target}"
            )
    return True


@contextlib.contextmanager
def policy_tunnel(
    *, local_port: int, target: str, remote_port: int
) -> Iterator[None]:
    """Close only the SSH master created here; never terminate an existing tunnel."""
    if existing_forward(local_port, target, remote_port):
        logger.info(
            "Reusing existing SSH forward %s:%d → %s:%d",
            LOCAL_HOST,
            local_port,
            target,
            remote_port,
        )
        yield
        return

    with tempfile.TemporaryDirectory(prefix="eva-a100-ssh-") as directory:
        control_path = str(Path(directory) / "control")
        command = [
            "ssh",
            "-fN",
            "-M",
            "-S",
            control_path,
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-L",
            f"{LOCAL_HOST}:{local_port}:127.0.0.1:{remote_port}",
            target,
        ]
        logger.info(
            "Starting SSH forward %s:%d → %s:%d", LOCAL_HOST, local_port, target, remote_port
        )
        try:
            # -f returns after authentication and forwarding setup; a bind or login
            # error exits here before the console is started.
            subprocess.run(command, check=True)
            yield
        finally:
            if Path(control_path).exists():
                subprocess.run(["ssh", "-S", control_path, "-O", "exit", target], check=True)
                logger.info("Closed the SSH forward created by this launcher")
