# EVA client source

This directory incorporates the native EVA client runtime from the local
`EVA-CLIENT-phase2` checkout, based on commit
`38191e77ecd2e0fa6b8432524dfac1923b07cdc5`, including its working-tree changes at
integration time. The EVA project is published at
[Noietch/EVA-CLIENT](https://github.com/Noietch/EVA-CLIENT).

The upstream Apache-2.0 [LICENSE](LICENSE) and bundled font notices are retained.
`UPSTREAM_SHA256SUMS` records the original bytes of the incorporated files;
paths are relative to this directory. It identifies the imported source version
even where upstream had uncommitted changes.

The shared console, transport, recording, policy, strategy, conversion and
kinematics implementations are reused. Only R1 Lite robot assets and its related
hardware/input-source helpers are included. Existing datasets, virtual
environments, logs, other robots, and unrelated deployment/learning presets were
not imported.

Integration changes:

- `start_client.py` adapts the native entry point with an isolated Python 3.10
  environment, ROS environment loading, task/endpoint options and a read-only
  dry run.
- `policy_connection.py` reuses the verified SSH lifecycle from upstream
  `tools/run_eva_a100.py`; the default local connection comes from `configs/deploy.py`. The optional
  `configs/a100.py` profile enables SSH forwarding for the remote A100 service.
- `src/robots/__init__.py` registers only R1 Lite.
- `src/core/devices/service.py` places device logs under outer
  `work_dirs/client/devices/`.
- `src/core/app/run.py` lets an occupied console port fail normally rather than
  terminating its existing owner.
- `configs/defaults.py` uses R1 Lite without machine-specific policy endpoints;
  new deployment/task presets use the ICLDuo service contract and outer output
  paths.
- The R1 Lite helper project refers to `iclduo-client` with Python 3.10.
- The R1 Lite helper README points to the integrated launcher and client paths.
- The imported ROS2 tests refer to the bundled deployment preset; new integration
  tests cover launch configuration and the ICLDuo wire protocol.

- The R1 Lite/CAT launch adapters run attached SSH workers and supervise the original vendor YAML commands without terminal-multiplexer sessions; these changes are checked with fake processes, not live robot motion.
