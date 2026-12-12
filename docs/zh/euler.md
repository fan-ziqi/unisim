# Euler 后端配置说明

[English](../en/euler.md) | [中文](euler.md)

`euler` 适配器通过可选包 `euler_unisim` 将原生 Euler C-ABI 物理引擎接入 UniSim 的 `SimBackend` 契约。导入 `unisim` 或 `unisim.EulerBackend` 不会加载 `euler_unisim` 或 `libeuler`；运行时发现仅在构造适配器时执行。

## 安装与运行时

安装可选 `euler` extra（或通过 `PYTHONPATH` 提供 `euler_unisim`）并配置编译好的 `libeuler` 共享库：

```sh
pip install "unisim-core[euler]"
EULER_NATIVE_LIBRARY=/path/to/libeuler.so python -c "import unisim; print(unisim.ADAPTER_SPECS[-1])"
```

使用本地构建的 `libeuler.so` 或 `libeuler.dylib` 时，可设置环境变量 `EULER_NATIVE_LIBRARY`（或在 `create_backend` 中传入 `euler_native_library_path=...`）。工厂参数 `euler_num_workers`、`euler_integrator`、`euler_mjcf_resource_root` 与 `euler_use_gpu` 分别用于配置工作线程数、积分器选择、资产解析根目录以及可选 GPU 步进，原生句柄不会泄漏出适配器边界。

## 契约覆盖与能力边界

Euler 作为进程内 `HOST_BRIDGE` 适配器运行，通过每个阶段单次打包的 host-bridge 边界（`bind_host_bridge_io`）同时暴露 `cpu` 与 `cuda` Torch 张量，具备 `AUTHORITATIVE_VIEWS` 选择性重置发布语义和后端拥有的 packed reset 事务（`bind_packed_reset`）。

| 能力面 | 支持等级 | 说明 |
| --- | --- | --- |
| 整体 MJCF、fragment、可移植 `entity_assets` | exact | 通过 `unisim.scene.compiler` 编译可移植场景 |
| 固定变体（`SAME_LAYOUT`） | exact | 保持公开拓扑冻结的逐环境变体路由 |
| Reset 域随机化 | exact | 全部 16 项 UniSim `TensorResetRandomizationPayload` 项及 `kp_mask`/`kd_mask` |
| Interval 随机化 | exact | 全部 5 项 interval 项（`body_force`、`body_torque`、`push`、线/角速度增量） |
| 浮动根伺服与广义力 | exact | `configure_floating_root_servo` 以及持久 `joint_f`/`body_f` |
| Mocap、高度场地形、感知投影 | exact | Mocap 姿态写入、程序化 `TerrainCfg`、射线与渲染场景/相机投影 |
| 回放 | record / headless | 物理状态快照与离线 MuJoCo 视频录制（`interactive` 快速失败） |

运行时诊断与 `get_import_report()` 在冷路径校验有效时间步长、重力、刚体惯量、执行器、碰撞排除与传感器。热路径步进、传感器读取与重置仅操作预分配缓冲区，不发生任何模型重解析。

## 快速开始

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

使用结束后请调用 `close()`（或 `cleanup_scene_assets()`），确保原生世界句柄与可移植场景编译生成的临时资源被完整释放。

## 验证

在配置好 `euler_unisim` 与 `EULER_NATIVE_LIBRARY` 后运行适配器一致性测试与支持矩阵检查：

```sh
pytest -q tests/adapters/euler/test_euler_adapter.py
python scripts/diagnostics/check_support.py --check-docs
```
