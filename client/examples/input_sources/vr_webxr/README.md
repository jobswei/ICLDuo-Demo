# WebXR VR Input Node

## Online RL controls over USB

The workstation now selects the wired PICO USB serial explicitly. DEVICE Start
and Reconnect launch the installed EVA-VR app over USB ADB reverse forwarding;
no Wi-Fi target is attempted for that selection.

For the Dense H8 Online RL workflow set `settings.control_profile=online_rl`:
A starts a rollout after task/policy setup; B resets without saving the episode;
X marks failure; Y marks success.
Each side grip immediately enables the corresponding arm while held and releases
it on button release. Each new press captures a fresh controller reference pose.
HIL defaults on in `r1lite_dense_h8_vr.py`; Y does not toggle
HIL. The actor keeps running throughout assistance. Repeated A presses while a
rollout is already running do not pause it. B uses the existing UI reset flow,
stopping the rollout and returning home without scoring or saving the episode.
`collection` is the separate original B/record/home profile with long-grip toggles.

## Native EVA-VR over Wi-Fi

The native EVA-VR app can use ADB over Wi-Fi with the same node and loopback
WebSocket endpoint. Enable wireless ADB over USB once, and verify that the EVA
workstation can reach the headset's Wi-Fi address on its ADB port. Guest networks
can isolate clients even when both devices use the same SSID.

The VR device's `headset.serial` field stores the selected ADB target, for example
`192.168.50.21:5555`. DEVICE Start and Reconnect then explicitly reconnect this
target before establishing reverse forwarding and launching EVA-VR. USB may
remain attached during setup; the configured Wi-Fi target is selected. A failed
Wi-Fi connection is reported and does not switch to USB. An empty target uses the
single attached ADB device. Headset restarts or DHCP address changes can require
USB setup again; Android's ADB documentation describes the USB-assisted workflow:
https://developer.android.com/tools/adb#connect-to-a-device-over-wi-fi

Wear and wake the headset and both controllers when starting the native app.
Its dashboard shows `HOST: CONNECTED` and live head/left/right poses; DEVICE
shows **Running** once valid input arrives. Removing the headset can suspend
the app and stop input. Keep the headset awake during collection. A persistent
loading circle is not the dashboard: inspect the native app startup logs rather
than treating an ADB connection alone as valid controller input.

`node.py` serves a WebXR page on the server and sends PICO/Quest input to EVA
Client over ZMQ. The example below uses page port `43876` and ZMQ ports
`8765/8766`.

## Start the Server

```bash
cd "$CLIENT_ROOT"
source .venv/bin/activate

python examples/input_sources/vr_webxr/node.py \
  --host 127.0.0.1 \
  --port 43876 \
  --endpoint tcp://127.0.0.1:8765 \
  --ack-endpoint tcp://127.0.0.1:8766
```

Keep the process running. The WebXR URL and PICO command printed in the logs
can be used directly. If `--token` is omitted, the node generates a random
token; use the URL from the logs.

## Input Protocol

The VR protocol version sent by the node to EVA Client is `3`. Each hand sends
the absolute WebXR pose: `position` and `orientation_xyzw`. EVA Client's
retargeter computes the relative-pose reference and accumulated delta.

The node consumes each hand's `grip` (WebXR gamepad button 1) locally to
toggle that hand's `grip_engaged` state after a long press. One long press
enables it and the next disables it. The raw grip button is not sent to EVA
Client; only the debounced state is sent with the absolute pose. For an
unauthorized hand, the client uses the inactive-arm mask to hold the current
robot joint positions. The first long-press unlock calibrates that controller
against the arm's live measured EEF pose. When authorization is restored after
a later lock, the new controller-pose delta is added to the previously
accumulated delta.

When ARM is OFF or teleop is reset, the client clears the accumulated deltas
and reference poses for both hands. After each grip long-press toggle, the node
sends a short haptic feedback signal for the corresponding controller to the
WebXR page. The actual vibration effect depends on WebXR Gamepad haptics support
in the device browser.

The existing short-press `arm_toggle` event for the right-hand B button (WebXR
gamepad button 5) is unchanged; `client/app` still owns the global ARM state.
Pressing B does not calibrate the controllers. Grip authorization and the
B-button ARM state are independent data streams.

## Ubuntu Port Forwarding

Keep the SSH tunnel running on the Ubuntu host connected to the PICO:

```bash
ssh -N \
  -p 22 \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -L 43876:127.0.0.1:43876 \
  <remote-user>@<remote-host>
```

## Open or Refresh the PICO Page on Ubuntu

Connect the PICO to the Ubuntu host with a USB cable and query the device
serial number:

```bash
adb devices -l
```

When only one authorized device is present, run the script to identify it,
create the ADB reverse port forwarding, and open the WebXR page:

```bash
export VR_TOKEN="<TOKEN_FROM_NODE_LOG>"
./examples/input_sources/vr_webxr/open_pico.sh
```

You can also specify the device explicitly with an argument or environment
variable:

```bash
./examples/input_sources/vr_webxr/open_pico.sh "<PICO_SERIAL>"

export PICO_SERIAL="<PICO_SERIAL>"
export VR_TOKEN="<TOKEN_FROM_NODE_LOG>"
./examples/input_sources/vr_webxr/open_pico.sh
```

Force a page refresh (`-S` first stops the browser application hosting the URL):

```bash
VR_URL="http://127.0.0.1:43876/?token=<TOKEN_FROM_NODE_LOG>&mode=ar&reload=$(date +%s)"
adb -s "$PICO_SERIAL" shell "am start -S -a android.intent.action.VIEW -d '$VR_URL'"
```

After opening the page, click `ENTER MR`. The example uses `127.0.0.1` through
SSH/ADB. Directly accessing the node through a remote IP requires HTTPS/WSS.
