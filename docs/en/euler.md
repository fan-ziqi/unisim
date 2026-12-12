# Euler Backend Profile

[English](euler.md) | [中文](../zh/euler.md)

The `euler` adapter runs the native Euler C-ABI physics engine behind UniSim's `SimBackend` contract through the optional `euler_unisim` package. Importing `unisim` or `unisim.EulerBackend` never loads `euler_unisim` or `libeuler`; discovery happens only when the adapter is constructed.

## Installation and runtime

Install the optional `euler` extra (or provide `euler_unisim` on `PYTHONPATH`) together with the compiled `libeuler` shared library:

```sh
pip install "unisim-core[euler]"
EULER_NATIVE_LIBRARY=/path/to/libeuler.so python -c "import unisim; print(unisim.ADAPTER_SPECS[-1])"
```

Set `EULER_NATIVE_LIBRARY` (or pass `euler_native_library_path=...` to `create_backend`) when loading a locally built `libeuler.so` or `libeuler.dylib`. Factory kwargs `euler_num_workers`, `euler_integrator`, `euler_mjcf_resource_root`, and `euler_use_gpu` configure worker threading, integrator selection, asset resolution, and optional GPU stepping without leaking native handles outside the adapter.

## Contract coverage and capabilities

Euler operates as an in-process `HOST_BRIDGE` adapter exposing both `cpu` and `cuda` Torch tensors through a single packed host-bridge boundary per phase (`bind_host_bridge_io`), with `AUTHORITATIVE_VIEWS` selected-reset publication and backend-owned packed reset transactions (`bind_packed_reset`).

| Surface | Support | Notes |
| --- | --- | --- |
| Whole MJCF, fragments, portable `entity_assets` | exact | Compiles portable scenes through `unisim.scene.compiler` |
| Fixed variants (`SAME_LAYOUT`) | exact | Per-environment variant routing with frozen public topology |
| Reset domain randomization | exact | All 16 UniSim `TensorResetRandomizationPayload` terms plus `kp_mask`/`kd_mask` |
| Interval randomization | exact | All 5 interval terms (`body_force`, `body_torque`, `push`, linear/angular velocity delta) |
| Floating-root servo and generalized force | exact | `configure_floating_root_servo` and persistent `joint_f`/`body_f` |
| Mocap, heightfield terrain, perception projections | exact | Mocap pose updates, procedural `TerrainCfg`, ray/render scene & camera projections |
| Playback | record / headless | Physics-state snapshots plus offline MuJoCo video capture (`interactive` fails closed) |

Runtime diagnostics and `get_import_report()` inspect effective timestep, gravity, body inertia, actuators, collision exclusions, and sensors on the cold path. Hot-path stepping, sensor reads, and resets operate on preallocated buffers with zero model reparsing.

## Quick start

```python
import torch
from unisim import create_backend
from unisim.scene import SceneCfg

backend = create_backend(
    "euler",
    scene=SceneCfg(model_file="/path/to/scene_flat.xml", default_keyframe_name="home"),
    num_envs=16,
    sim_dt=0.005,
)
try:
    backend.materialize()
    ctrl = torch.zeros((16, backend.num_actuators), dtype=torch.float32)
    backend.step_tensor(ctrl, nsteps=4)
    state = backend.get_state_views(("qpos", "qvel"), device=torch.device("cpu"))
finally:
    backend.close()
```

Call `close()` (or `cleanup_scene_assets()`) when finished so native world handles and any compiled portable-scene temporary artifacts are released cleanly.

## Validation

Run the adapter conformance suite and support-matrix verification with `euler_unisim` and `EULER_NATIVE_LIBRARY` configured:

```sh
pytest -q tests/adapters/euler/test_euler_adapter.py
python scripts/diagnostics/check_support.py --check-docs
```
