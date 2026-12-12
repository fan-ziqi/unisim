"""End-to-end adapter tests for the lazy ``euler`` backend.

Skips cleanly when the optional ``euler_unisim`` package or native ``libeuler``
library is not installed. When present, exercises the full public UniSim 2.10.0
``SimBackend`` contract: conformance helpers, floating-root servo, perception
ray/render projections, playback, all 16 reset DR terms, all 5 interval DR
terms, mocap bodies, SAME_LAYOUT fixed variants, and packed host-bridge I/O.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from unisim import create_backend
from unisim.backend.base import HostBridgeTransferPlan, TensorIOSpec
from unisim.conformance import (
    assert_backend_conformance,
    assert_floating_root_servo_conformance,
)
from unisim.dr.interval import (
    INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_FORCE,
    INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
    INTERVAL_TERM_BODY_TORQUE,
    INTERVAL_TERM_PUSH,
)
from unisim.dr.types import (
    RESET_TERM_SPECS,
    FixedVariantLayout,
    FixedVariantPlan,
    IntervalRandomizationPlan,
    IntervalTermOp,
    ModelSourceDescriptor,
    TensorResetRandomizationPayload,
)
from unisim.scene import SceneCfg

pytest.importorskip("euler_unisim")


def _require_euler_native_library() -> None:
    from euler_unisim.errors import BackendUnavailableError
    from euler_unisim.native import resolve_native_library_path

    try:
        resolve_native_library_path()
    except BackendUnavailableError as exc:
        pytest.skip(f"Euler native library unavailable: {exc}")


_TEST_MODEL_XML = """
<mujoco model="euler_conformance_bot">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.05" friction="1.0 0.005 0.0001"/>
    <camera name="overview" pos="0 -2.0 1.2" xyaxes="1 0 0 0 0.5 0.866"/>
    <body name="mocap_target" mocap="true" pos="0.5 0.0 0.8">
      <geom name="mocap_geom" type="sphere" size="0.04" contype="0" conaffinity="0"/>
    </body>
    <body name="pelvis" pos="0 0 0.8">
      <freejoint name="root_free"/>
      <site name="imu_site" pos="0.02 0 0.01"/>
      <geom name="pelvis_geom" type="capsule" size="0.06 0.12"
            mass="4.0" friction="0.9 0.005 0.0001"/>
      <body name="thigh" pos="0 0 -0.25">
        <joint name="hip_pitch" type="hinge" axis="0 1 0" range="-1.2 1.2"
               damping="0.1" armature="0.02" frictionloss="0.05"/>
        <geom name="thigh_geom" type="capsule" size="0.04 0.10"
              mass="1.5" friction="0.8 0.005 0.0001"/>
        <body name="shin" pos="0 0 -0.25">
          <joint name="knee_pitch" type="hinge" axis="0 1 0" range="-1.5 1.5"
                 damping="0.1" armature="0.01" frictionloss="0.02"/>
          <geom name="foot_geom" type="sphere" size="0.05" mass="0.8" friction="0.7 0.005 0.0001"/>
          <site name="foot_site" pos="0 0 -0.05"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="hip_act" joint="hip_pitch" kp="25" kv="1.5" ctrlrange="-1.2 1.2"/>
    <position name="knee_act" joint="knee_pitch" kp="20" kv="1.0" ctrlrange="-1.5 1.5"/>
  </actuator>
  <sensor>
    <gyro site="imu_site" name="base_gyro"/>
    <velocimeter site="imu_site" name="base_linvel"/>
    <framezaxis objtype="site" objname="imu_site" name="base_up"/>
    <framepos objtype="site" objname="foot_site" name="foot_pos"/>
    <contact name="foot_contact" geom1="floor" geom2="foot_geom" data="found" num="1"/>
  </sensor>
  <keyframe>
    <key name="home" qpos="0 0 0.8 1 0 0 0 0.1 -0.2" ctrl="0.1 -0.2"/>
  </keyframe>
</mujoco>
"""


def _write_model(tmp_path: Path, name: str = "bot.xml", xml: str = _TEST_MODEL_XML) -> Path:
    path = tmp_path / name
    path.write_text(xml, encoding="utf-8")
    return path


def _make_backend(
    tmp_path: Path,
    *,
    num_envs: int = 3,
    sim_dt: float = 0.005,
    xml: str = _TEST_MODEL_XML,
    default_keyframe_name: str | None = "home",
    **kwargs: Any,
):
    _require_euler_native_library()
    model_path = _write_model(tmp_path, xml=xml)
    scene = SceneCfg(model_file=str(model_path), default_keyframe_name=default_keyframe_name)
    return create_backend("euler", scene=scene, num_envs=num_envs, sim_dt=sim_dt, **kwargs)


def test_euler_backend_conformance(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, num_envs=3)
    try:
        assert_backend_conformance(backend)
    finally:
        backend.close()


def test_euler_floating_root_servo_conformance(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, num_envs=3)
    try:
        backend.materialize()
        assert_floating_root_servo_conformance(backend, "pelvis")
    finally:
        backend.close()


def test_euler_perception_ray_and_render_projections(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, num_envs=2)
    try:
        backend.materialize()
        ray_scene = backend.get_ray_scene_description()
        assert ray_scene.num_bodies > 0
        assert len(ray_scene.geom_types) > 0

        ray_collision = backend.get_ray_collision_description()
        assert ray_collision.scene.num_bodies == ray_scene.num_bodies

        ray_geom_state = backend.get_ray_geometry_state()
        assert ray_geom_state.geom_sizes.shape[:2] == (2, len(ray_scene.geom_types))

        site_frames = backend.get_ray_site_frames(("imu_site", "foot_site"))
        assert tuple(frame.site_name for frame in site_frames) == ("imu_site", "foot_site")

        render_scene = backend.get_render_scene_description()
        assert len(render_scene.body_names) > 0
        assert len(render_scene.geom_types) > 0

        cameras = backend.get_render_cameras(("overview",), width=64, height=48)
        assert len(cameras) == 1
        assert cameras[0].name == "overview"
    finally:
        backend.close()


def test_euler_playback_capabilities_and_headless_rollout(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, num_envs=2)
    try:
        backend.materialize()
        caps = backend.get_play_capabilities()
        assert caps.supports_physics_state_playback is True
        assert caps.supports_mocap_playback is True
        assert caps.supports_debug_overlay is True
        assert caps.supports_native_interactive_renderer is False

        record_plan = backend.resolve_play_render_plan(
            play_render_mode="auto",
            play_steps=5,
            output_video=tmp_path / "out.mp4",
        )
        assert record_plan.record_video is True
        assert record_plan.renderer == "mujoco_offline"

        none_plan = backend.resolve_play_render_plan(
            play_render_mode="none",
            play_steps=4,
            output_video=None,
        )
        assert none_plan.record_video is False
        assert none_plan.headless is True

        with pytest.raises(NotImplementedError):
            backend.resolve_play_render_plan(
                play_render_mode="interactive",
                play_steps=4,
                output_video=None,
            )

        steps_seen = 0

        def _init() -> int:
            return 0

        def _step(obs: int) -> int:
            nonlocal steps_seen
            ctrl = torch.zeros((2, backend.num_actuators), dtype=torch.float32)
            backend.step_tensor(ctrl, nsteps=1)
            steps_seen += 1
            return obs + 1

        out = backend.run_playback(
            env=None,
            initialize=_init,
            step=_step,
            num_steps=3,
            output_video=None,
            render_spacing=None,
            render_offset_mode=None,
            headless=True,
            record_video=False,
            frame_state_getter=None,
            camera_kwargs=None,
        )
        assert out is None
        assert steps_seen == 3
    finally:
        backend.close()


def test_euler_all_16_reset_dr_terms(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, num_envs=3)
    try:
        backend.materialize()
        dr_caps = backend.get_dr_capabilities()
        expected_terms = frozenset(spec.name for spec in RESET_TERM_SPECS)
        assert len(expected_terms) == 16
        assert dr_caps.supported_reset_terms == expected_terms

        rows = torch.tensor([0, 2], dtype=torch.int64)
        qpos = torch.as_tensor(
            np.tile(backend.get_default_qpos(), (2, 1)), dtype=torch.float32
        ).contiguous()
        qvel = torch.as_tensor(
            np.tile(backend.get_init_qvel(), (2, 1)), dtype=torch.float32
        ).contiguous()

        payload_kwargs: dict[str, torch.Tensor] = {}
        for spec in RESET_TERM_SPECS:
            default = np.asarray(backend.get_reset_term_default(spec.name), dtype=np.float32)
            row = default if default.ndim == spec.tail_ndim else default[0]
            if spec.name == "base_mass_delta":
                val = np.full((2,), 0.25, dtype=np.float32)
            elif spec.name == "base_com_offset":
                val = np.tile(np.array([0.01, -0.01, 0.005], dtype=np.float32), (2, 1))
            elif spec.name == "body_iquat":
                val = np.tile(row, (2,) + (1,) * row.ndim).astype(np.float32)
            elif spec.name == "gravity":
                val = np.tile(np.array([0.0, 0.0, -9.5], dtype=np.float32), (2, 1))
            elif spec.name == "geom_solimp":
                val = np.tile(row, (2,) + (1,) * row.ndim).astype(np.float32)
                val[..., 0] = np.clip(val[..., 0], 0.05, 0.95)
            else:
                val = np.tile(row, (2,) + (1,) * row.ndim).astype(np.float32)
                if spec.name in {
                    "body_mass",
                    "body_inertia",
                    "geom_size",
                    "geom_friction",
                    "geom_solref",
                    "kp",
                    "kd",
                }:
                    val = np.where(val > 0.0, val * 1.05, val)
                else:
                    val = val + np.float32(0.01)
            payload_kwargs[spec.name] = torch.as_tensor(val, dtype=torch.float32).contiguous()

        payload = TensorResetRandomizationPayload(**payload_kwargs)
        backend.set_state_tensor(rows, qpos, qvel, payload)
        backend.step_tensor(torch.zeros((3, backend.num_actuators), dtype=torch.float32), nsteps=2)
        state = backend.get_state_views(("qpos", "qvel"), device=torch.device("cpu"))
        assert torch.isfinite(state["qpos"]).all()
        assert torch.isfinite(state["qvel"]).all()
    finally:
        backend.close()


def test_euler_all_5_interval_dr_terms(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, num_envs=3)
    try:
        backend.materialize()
        dr_caps = backend.get_dr_capabilities()
        expected_interval = frozenset(
            {
                INTERVAL_TERM_BODY_FORCE,
                INTERVAL_TERM_BODY_TORQUE,
                INTERVAL_TERM_PUSH,
                INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
            }
        )
        assert dr_caps.supported_interval_terms == expected_interval

        pelvis_id = int(backend.get_body_ids(("pelvis",))[0])
        body_ids = torch.tensor([pelvis_id], dtype=torch.int64)
        plan = IntervalRandomizationPlan(
            ops=(
                IntervalTermOp(
                    term=INTERVAL_TERM_BODY_FORCE,
                    body_ids=body_ids,
                    payload=torch.tensor(
                        [[[1.5, 0.0, 0.0]], [[0.0, 0.0, 0.0]], [[-1.5, 0.0, 0.0]]],
                        dtype=torch.float32,
                    ),
                ),
                IntervalTermOp(
                    term=INTERVAL_TERM_BODY_TORQUE,
                    body_ids=body_ids,
                    payload=torch.tensor(
                        [[[0.0, 0.2, 0.0]], [[0.0, 0.0, 0.0]], [[0.0, -0.2, 0.0]]],
                        dtype=torch.float32,
                    ),
                ),
                IntervalTermOp(
                    term=INTERVAL_TERM_PUSH,
                    payload=torch.tensor(
                        [[0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.5, 0.0, 0.0]],
                        dtype=torch.float32,
                    ),
                ),
                IntervalTermOp(
                    term=INTERVAL_TERM_BODY_LINEAR_VELOCITY_DELTA,
                    body_ids=body_ids,
                    payload=torch.tensor(
                        [[[0.05, 0.0, 0.0]], [[0.0, 0.0, 0.0]], [[-0.05, 0.0, 0.0]]],
                        dtype=torch.float32,
                    ),
                ),
                IntervalTermOp(
                    term=INTERVAL_TERM_BODY_ANGULAR_VELOCITY_DELTA,
                    body_ids=body_ids,
                    payload=torch.tensor(
                        [[[0.0, 0.0, 0.1]], [[0.0, 0.0, 0.0]], [[0.0, 0.0, -0.1]]],
                        dtype=torch.float32,
                    ),
                ),
            )
        )
        backend.apply_interval_randomization(plan)
        backend.step_tensor(torch.zeros((3, backend.num_actuators), dtype=torch.float32), nsteps=2)
        state = backend.get_state_views(("qpos", "qvel"), device=torch.device("cpu"))
        assert torch.isfinite(state["qpos"]).all()
        assert torch.isfinite(state["qvel"]).all()
        assert not torch.allclose(state["qvel"][0], state["qvel"][1])
    finally:
        backend.close()


def test_euler_mocap_pose_updates(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, num_envs=3)
    try:
        backend.materialize()
        binding = backend.bind_mocap_pose("mocap_target")
        initial = binding.read()
        assert initial.shape == (3, 7)

        rows = torch.tensor([0, 2], dtype=torch.int64)
        new_poses = torch.tensor(
            [
                [1.25, -0.5, 0.9, 1.0, 0.0, 0.0, 0.0],
                [-0.75, 0.4, 1.1, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        backend.set_mocap_pose_tensor("mocap_target", rows, new_poses)

        updated = binding.read()
        np.testing.assert_allclose(updated[0], new_poses[0].numpy(), atol=1e-5)
        np.testing.assert_allclose(updated[1], initial[1], atol=1e-5)
        np.testing.assert_allclose(updated[2], new_poses[1].numpy(), atol=1e-5)

        pos0, quat0 = backend.get_playback_mocap_state(0)
        np.testing.assert_allclose(pos0[0], [1.25, -0.5, 0.9], atol=1e-5)
        np.testing.assert_allclose(quat0[0], [1.0, 0.0, 0.0, 0.0], atol=1e-5)
    finally:
        backend.close()


def test_euler_fixed_variants_same_layout(tmp_path: Path) -> None:
    _require_euler_native_library()
    v0 = _write_model(tmp_path, name="v0.xml", xml=_TEST_MODEL_XML)
    v1 = _write_model(
        tmp_path,
        name="v1.xml",
        xml=_TEST_MODEL_XML.replace('mass="4.0"', 'mass="7.5"'),
    )
    plan = FixedVariantPlan(
        assignment=np.array([0, 1, 0, 1], dtype=np.int64),
        variants=(
            ModelSourceDescriptor(model_file=str(v0)),
            ModelSourceDescriptor(model_file=str(v1)),
        ),
        layout=FixedVariantLayout.SAME_LAYOUT,
    )
    scene = SceneCfg(
        model_file=str(v0),
        default_keyframe_name="home",
        fixed_variant_plan=plan,
    )
    backend = create_backend("euler", scene=scene, num_envs=4, sim_dt=0.005)
    try:
        backend.materialize()
        masses = np.asarray(backend.get_reset_term_default("body_mass"), dtype=np.float32)
        pelvis_id = int(backend.get_body_ids(("pelvis",))[0])
        assert masses.shape[0] == 4
        np.testing.assert_allclose(masses[[0, 2], pelvis_id], 4.0, atol=1e-4)
        np.testing.assert_allclose(masses[[1, 3], pelvis_id], 7.5, atol=1e-4)

        backend.step_tensor(torch.zeros((4, backend.num_actuators), dtype=torch.float32), nsteps=3)
        state = backend.get_state_views(("qpos", "qvel"), device=torch.device("cpu"))
        assert torch.isfinite(state["qpos"]).all()
        assert torch.isfinite(state["qvel"]).all()
    finally:
        backend.close()


def test_euler_host_bridge_transfer_plan(tmp_path: Path) -> None:
    backend = _make_backend(tmp_path, num_envs=3)
    try:
        backend.materialize()
        spec = TensorIOSpec(
            state_fields=("qpos", "qvel", "ctrl", "time"),
            sensor_names=("base_gyro", "foot_pos", "foot_contact"),
            body_names=("pelvis", "shin"),
            body_fields=("pos_w", "quat_w"),
            device="cpu",
        )
        plan = backend.bind_host_bridge_io(spec)
        assert isinstance(plan, HostBridgeTransferPlan)
        try:
            ctrl = torch.zeros((3, backend.num_actuators), dtype=torch.float32)
            plan.write_control(ctrl)
            step_res = plan.step(nsteps=2)
            assert step_res is not None
            views = plan.read_state_sensors()
            assert views["qpos"].shape[0] == 3
            assert views["base_gyro"].shape == (3, 3)
            assert views["foot_pos"].shape == (3, 3)
            assert views["foot_contact"].shape == (3, 1)
            assert torch.isfinite(views["qpos"]).all()

            body_poses = plan.get_body_pose_views()
            assert body_poses.pos_w.shape == (3, 2, 3)
            assert body_poses.quat_w.shape == (3, 2, 4)

            rows = torch.tensor([1], dtype=torch.int64)
            qpos0 = torch.as_tensor(
                backend.get_default_qpos()[None], dtype=torch.float32
            ).contiguous()
            qvel0 = torch.as_tensor(
                backend.get_init_qvel()[None], dtype=torch.float32
            ).contiguous()
            plan.apply_reset(rows, qpos0, qvel0)
            selected = plan.read_selected_state_sensors()
            torch.testing.assert_close(selected["qpos"][1], qpos0[0], atol=1e-5, rtol=1e-5)

            stats = plan.transfer_stats
            assert stats["d2h_count"] >= 2
            assert stats["h2d_count"] >= 2
        finally:
            plan.close()
    finally:
        backend.close()
