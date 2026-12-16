"""Resolve named policy endpoints and their inference protocols."""

from core.config import ConfigDict


def policy_server_choices(config: ConfigDict, base_config: ConfigDict) -> list[dict]:
    """List configured endpoints, retaining a custom startup endpoint as a choice."""
    choices = [
        {
            "name": name,
            "type": server.get("type", base_config.policy.type),
            "host": (server.get("ssh_forward") or server)["host"],
            "port": int((server.get("ssh_forward") or server)["port"]),
            "endpoint": f"ws://{server['host']}:{server['port']}",
            "ssh_forward": bool(server.get("ssh_forward")),
        }
        for name, server in (config.get("policy_servers") or {}).items()
    ]
    startup = base_config.policy
    if not any(
        server["host"] == startup.host
        and server["port"] == startup.port
        and server["type"] == startup.type
        for server in choices
    ):
        choices.insert(
            0,
            {
                "name": "configured",
                "type": startup.type,
                "host": startup.host,
                "port": int(startup.port),
                "endpoint": f"ws://{startup.host}:{startup.port}",
                "ssh_forward": False,
            },
        )
    return choices


def selected_policy_server(config: ConfigDict, base_config: ConfigDict) -> str | None:
    """Identify the active endpoint for status polling and browser reloads."""
    return next(
        (
            server["name"]
            for server in policy_server_choices(config, base_config)
            if server["host"] == config.policy.host
            and server["port"] == config.policy.port
            and server["type"] == config.policy.type
            and (not config.policy.get("server") or server["name"] == config.policy.server)
        ),
        None,
    )
