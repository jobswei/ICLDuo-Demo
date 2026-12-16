"""SSH lifecycle tests with process boundaries replaced; no SSH sessions are opened."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import policy_connection


@pytest.mark.unit
def test_reuses_a_verified_forward_without_owning_its_lifetime(monkeypatch):
    monkeypatch.setattr(policy_connection, "existing_forward", lambda *args: True)
    run = Mock()
    monkeypatch.setattr(policy_connection.subprocess, "run", run)
    with policy_connection.policy_tunnel(local_port=9000, target="a100-firefly", remote_port=8000):
        pass
    run.assert_not_called()


@pytest.mark.unit
def test_refuses_a_port_owned_by_another_application(monkeypatch):
    listener = SimpleNamespace(status=policy_connection.psutil.CONN_LISTEN, pid=123,
                               laddr=SimpleNamespace(ip="127.0.0.1", port=9000))
    monkeypatch.setattr(policy_connection.psutil, "net_connections", lambda **kwargs: [listener])
    monkeypatch.setattr(policy_connection.psutil, "Process", lambda pid: SimpleNamespace(
        name=lambda: "python", cmdline=lambda: ["python", "another_server.py"]))
    with pytest.raises(RuntimeError, match="not the expected SSH forward"):
        policy_connection.existing_forward(9000, "a100-firefly", 8000)


@pytest.mark.unit
def test_closes_only_its_own_forward_when_console_fails(monkeypatch):
    monkeypatch.setattr(policy_connection, "existing_forward", lambda *args: False)
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if "-fN" in command:
            Path(command[command.index("-S") + 1]).touch()

    monkeypatch.setattr(policy_connection.subprocess, "run", run)
    with pytest.raises(ValueError, match="console stopped"):
        with policy_connection.policy_tunnel(local_port=9000, target="a100-firefly", remote_port=8000):
            raise ValueError("console stopped")
    assert commands[0][-3:] == ["-L", "127.0.0.1:9000:127.0.0.1:8000", "a100-firefly"]
    assert commands[1][-3:] == ["-O", "exit", "a100-firefly"]
    assert commands[0][commands[0].index("-S") + 1] == commands[1][2]
