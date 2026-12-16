# R1 Lite hardware adapters

These adapters were imported from EVA-CLIENT-phase2 for the DEVICE tab. The
ICLDuo integration uses the isolated environment under `client/.venv`; see the
[client guide](../../../README.md) for installation and the main entry point.
Relative paths in the low-level helpers are resolved from `client/`.

- `config.yaml`: robot/CAT addresses, launch defaults, camera topics and arm/gripper mappings.
- `remote_node.py`: the DEVICE service supervisor for explicitly started remote robot/CAT stacks.
- `cat_operator_button.py`: CAT operator events on `/eva/operator_action`.
- `run_hardware.sh` / `kill_hardware.sh`: manual hardware stack start/stop helpers.
- `reset_torso.py`: explicit torso-pose command helper.
- `fake_node.py` / `run_fake_node.sh`: local ROS2 fake publishers and controls.
- `fastdds/fastdds_super_client.example.xml`: DDS profile template for a workstation.

Starting the main client does not execute these hardware start/reset helpers.
Use the console's DEVICE controls for the existing robot workflow; robot motion
is initiated separately through its explicit control actions.

Hardware helpers run in the foreground and stream their output through SSH. Vendor YAML commands and delays are preserved; Ctrl+C/DEVICE Stop uses the existing vendor shutdown commands and closes the owned SSH workers.
