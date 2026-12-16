"""Connect the native EVA-VR application to the selected local input node."""

import os
import shutil
import subprocess
from urllib.parse import parse_qs, urlsplit, urlunsplit


def connect_pico(browser_url: str, *, serial: str = "") -> None:
    """Connect the selected USB/Wi-Fi ADB device and launch EVA-VR."""
    url = urlsplit(browser_url)
    token = parse_qs(url.query).get("token", [""])[0]
    if url.scheme not in {"http", "https"} or not url.port or not token:
        raise ValueError("Start the VR input node before connecting the headset")
    adb = shutil.which("adb")
    if adb is None:
        raise ValueError("Android Platform Tools (adb) is missing on the EVA workstation")

    def run(*arguments: str) -> str:
        try:
            result = subprocess.run(
                [adb, *arguments], capture_output=True, text=True, timeout=15, check=False
            )
        except subprocess.TimeoutExpired:
            raise ValueError(
                "PICO connection timed out; check the headset and its USB/Wi-Fi connection"
            ) from None
        output = (result.stdout + "\n" + result.stderr).strip()
        if result.returncode or "Error:" in output or "Error type" in output:
            raise ValueError("PICO connection failed: " + output.replace(token, "[redacted]"))
        return result.stdout.strip()

    serial = serial or os.environ.get("PICO_SERIAL", "")
    if ":" in serial:
        result = run("connect", serial)
        if not result.startswith(("connected to ", "already connected to ")):
            raise ValueError("PICO Wi-Fi connection failed: " + result)

    devices = {}
    for line in run("devices").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[1] in {"device", "unauthorized", "offline"}:
            devices[fields[0]] = fields[1]
    if not serial:
        if not devices:
            raise ValueError("Connect the PICO headset by USB and enable USB debugging")
        if len(devices) != 1:
            raise ValueError(
                "Multiple Android devices are connected; connect only the PICO headset"
            )
        serial = next(iter(devices))
    if devices.get(serial) == "unauthorized":
        raise ValueError("Accept the USB debugging authorization inside the PICO headset")
    if devices.get(serial) != "device":
        raise ValueError("PICO headset is offline; check its power and USB connection")
    packages = run("-s", serial, "shell", "pm", "list", "packages", "org.eva.pico.input")
    if "package:org.eva.pico.input" not in packages.splitlines():
        raise ValueError("EVA-VR is not installed on the PICO headset")

    endpoint = urlunsplit(
        (
            "wss" if url.scheme == "https" else "ws",
            f"127.0.0.1:{url.port}",
            "/ws",
            url.query,
            "",
        )
    )
    run("-s", serial, "reverse", f"tcp:{url.port}", f"tcp:{url.port}")
    run("-s", serial, "shell", "am", "force-stop", "org.eva.pico.input")
    run(
        "-s",
        serial,
        "shell",
        "am",
        "start",
        "-n",
        "org.eva.pico.input/.MainActivity",
        "--es",
        "server_url",
        endpoint,
    )
