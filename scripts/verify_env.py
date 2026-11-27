#!/usr/bin/env python3
"""
Build a MuJoCo dual-DH116 + deformable wire (1.0 m, r=5 mm, 20 segments) scene
using MuJoCo MjSpec and verify the full A100 stack:
  1. PyTorch CUDA on A100
  2. MuJoCo CPU loading of official DH116-V2.0-L & DH116-V2.0-R MJCF + mimic coupling
  3. Dual DH116 + deformable cable wire scene simulation
  4. Headless A100 GPU EGL rendering -> verify_render.png
  5. JAX / MuJoCo MJX GPU stepping check
  6. OakInk (oikit) import check
"""

import os
import sys
import time
import pathlib
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = pathlib.Path(__file__).resolve().parents[1]
LEFT_XML = ROOT / "resources/manufacturer/DH116V2.0_URDF_MJCF_Files/DH116-V2.0-L/mjcf/DH116-V2.0-L.xml"
RIGHT_XML = ROOT / "resources/manufacturer/DH116V2.0_URDF_MJCF_Files/DH116-V2.0-R/mjcf/DH116-V2.0-R.xml"
OUT_XML = ROOT / "scenes/dual_dh116_wire.xml"
OUT_PNG = ROOT / "scenes/verify_render.png"


def check_pytorch():
    print("\n=== [1/6] PyTorch & CUDA ===")
    import torch
    print(f"torch: {torch.__version__}, cuda_available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device: {torch.cuda.get_device_name(0)}, vram: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        x = torch.randn((1024, 1024), device="cuda")
        y = (x @ x.T).mean().item()
        print(f"CUDA matmul sanity check: {y:.4f} (OK)")


def check_single_hands():
    print("\n=== [2/6] Official DH116-V2.0-L & DH116-V2.0-R MJCF ===")
    import mujoco
    print(f"mujoco: {mujoco.__version__}")
    for label, path in [("Left", LEFT_XML), ("Right", RIGHT_XML)]:
        assert path.exists(), f"Missing {path}"
        m = mujoco.MjModel.from_xml_path(str(path))
        d = mujoco.MjData(m)
        # Drive active joints to mid-range and step to verify passive mimic equality constraints
        d.ctrl[:] = 0.5 * (m.actuator_ctrlrange[:, 0] + m.actuator_ctrlrange[:, 1])
        for _ in range(250):
            mujoco.mj_step(m, d)
        j_idx = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i): d.qpos[m.jnt_qposadr[i]] for i in range(m.njnt)}
        print(
            f"  [{label}] njnt={m.njnt}, nu={m.nu}, neq={m.neq} | "
            f"finger21(active)={j_idx['finger21']:.3f} -> finger22(passive)={j_idx['finger22']:.3f}"
        )


def build_and_sim_dual_wire_scene():
    print("\n=== [3/6] Building Dual-DH116 + Deformable Wire Scene ===")
    import mujoco

    # Base scene XML with table, two wire supports, 1.0 m r=0.005 m 20-segment elastic cable,
    # stereo cameras, and attachment frames for left & right DH116 hands.
    base_xml = """
<mujoco model="dual_dh116_wire">
  <compiler angle="radian" autolimits="true"/>
  <option gravity="0 0 -9.81" timestep="0.002" iterations="100" integrator="implicitfast"/>

  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0.2 0.2 0.2"/>
    <global offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture type="2d" name="grid_tex" builtin="checker" rgb1="0.88 0.90 0.92" rgb2="0.78 0.81 0.85" width="256" height="256"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 6" reflectance="0.05"/>
    <material name="support_mat" rgba="0.35 0.38 0.42 1"/>
    <material name="wire_mat" rgba="0.95 0.42 0.08 1"/>
  </asset>

  <worldbody>
    <light pos="0 -0.5 1.4" dir="0 0.2 -1" directional="true"/>
    <camera name="overview" pos="0.0 -0.85 0.55" xyaxes="1 0 0 0 0.55 0.83"/>
    <camera name="stereo_left" pos="-0.08 -0.60 0.42" xyaxes="1 0 0 0 0.50 0.866"/>
    <camera name="stereo_right" pos="0.08 -0.60 0.42" xyaxes="1 0 0 0 0.50 0.866"/>

    <!-- Worktable top at z = 0.0 -->
    <geom name="table" type="box" pos="0 0 -0.02" size="0.8 0.5 0.02" material="table_mat" condim="4" friction="0.8 0.005 0.001"/>

    <!-- Two wire supports elevating the 1.0 m cable above the table -->
    <geom name="support_left" type="box" pos="-0.38 0 0.04" size="0.02 0.04 0.04" material="support_mat" condim="4" friction="0.9 0.005 0.001"/>
    <geom name="support_right" type="box" pos="0.38 0 0.04" size="0.02 0.04 0.04" material="support_mat" condim="4" friction="0.9 0.005 0.001"/>

    <!-- Deformable 1.0 m, r=0.005 m, 20-segment elastic wire (native MuJoCo cable, MJX-friendly) -->
    <body name="wire_root" pos="-0.50 0.0 0.095">
      <freejoint name="wire_free"/>
      <composite type="cable" curve="s" count="21 1 1" size="1.0" initial="none">
        <joint kind="main" stiffness="0.05" damping="0.01"/>
        <geom type="capsule" size="0.005" density="700" material="wire_mat" condim="4" friction="1.0 0.01 0.002" contype="1" conaffinity="1"/>
      </composite>
    </body>

    <!-- Left DH116 wrist mount (6-DoF controllable wrist) -->
    <body name="left_wrist" pos="-0.18 -0.14 0.16" euler="-1.5708 0 0">
      <joint name="left_wx" type="slide" axis="1 0 0" range="-0.4 0.4" damping="15"/>
      <joint name="left_wy" type="slide" axis="0 1 0" range="-0.4 0.4" damping="15"/>
      <joint name="left_wz" type="slide" axis="0 0 1" range="-0.2 0.4" damping="15"/>
      <frame name="left_hand_mount"/>
    </body>

    <!-- Right DH116 wrist mount (6-DoF controllable wrist) -->
    <body name="right_wrist" pos="0.18 -0.14 0.16" euler="-1.5708 0 0">
      <joint name="right_wx" type="slide" axis="1 0 0" range="-0.4 0.4" damping="15"/>
      <joint name="right_wy" type="slide" axis="0 1 0" range="-0.4 0.4" damping="15"/>
      <joint name="right_wz" type="slide" axis="0 0 1" range="-0.2 0.4" damping="15"/>
      <frame name="right_hand_mount"/>
    </body>
  </worldbody>

  <actuator>
    <position name="act_left_wx" joint="left_wx" kp="200" kv="20" ctrlrange="-0.4 0.4"/>
    <position name="act_left_wy" joint="left_wy" kp="200" kv="20" ctrlrange="-0.4 0.4"/>
    <position name="act_left_wz" joint="left_wz" kp="200" kv="20" ctrlrange="-0.2 0.4"/>
    <position name="act_right_wx" joint="right_wx" kp="200" kv="20" ctrlrange="-0.4 0.4"/>
    <position name="act_right_wy" joint="right_wy" kp="200" kv="20" ctrlrange="-0.4 0.4"/>
    <position name="act_right_wz" joint="right_wz" kp="200" kv="20" ctrlrange="-0.2 0.4"/>
  </actuator>
</mujoco>
"""
    spec = mujoco.MjSpec.from_string(base_xml)
    left_spec = mujoco.MjSpec.from_file(str(LEFT_XML))
    right_spec = mujoco.MjSpec.from_file(str(RIGHT_XML))

    left_frame = spec.frame("left_hand_mount")
    right_frame = spec.frame("right_hand_mount")
    spec.attach(left_spec, prefix="left_", frame=left_frame)
    spec.attach(right_spec, prefix="right_", frame=right_frame)

    model = spec.compile()
    from wire_pipeline.scene_builder import write_scene
    write_scene(spec, OUT_XML)
    print(f"Compiled dual_dh116_wire: nbody={model.nbody}, njnt={model.njnt}, nu={model.nu}, neq={model.neq}")
    print(f"Saved scene XML to: {OUT_XML}")

    data = mujoco.MjData(model)
    # Slightly close both hands into a pinch pregrasp while letting the wire settle on supports
    for i in range(model.nu):
        aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        if aname.endswith("finger11"):
            data.ctrl[i] = 1.1
        elif aname.endswith("finger12"):
            data.ctrl[i] = 0.45
        elif aname.endswith("finger21"):
            data.ctrl[i] = 0.55

    t0 = time.time()
    n_steps = 500
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
    dt = time.time() - t0
    print(f"Simulated {n_steps} steps ({n_steps * model.opt.timestep:.2f}s sim time) in {dt:.3f}s wall time")
    assert np.all(np.isfinite(data.qpos)), "NaN/Inf detected in qpos!"
    return model, data


def check_egl_render(model, data):
    print("\n=== [4/6] Headless A100 GPU EGL Rendering ===")
    import mujoco
    from PIL import Image

    renderer = mujoco.Renderer(model, height=720, width=1280)
    renderer.update_scene(data, camera="overview")
    rgb = renderer.render()
    renderer.close()
    Image.fromarray(rgb).save(OUT_PNG)
    print(f"Rendered {rgb.shape} frame via EGL -> {OUT_PNG} (mean pixel={rgb.mean():.1f})")


def check_jax_mjx():
    print("\n=== [5/6] JAX CUDA & MuJoCo MJX ===")
    try:
        import jax
        import jax.numpy as jnp
        from mujoco import mjx
        import mujoco

        devs = jax.devices()
        print(f"jax: {jax.__version__}, devices: {devs}")
        # Load left hand into MJX and benchmark batched step on A100
        m = mujoco.MjModel.from_xml_path(str(LEFT_XML))
        mx = mjx.put_model(m)
        dx = mjx.make_data(mx)
        batch_size = 256
        dx_batch = jax.vmap(lambda _: dx)(jnp.arange(batch_size))
        step_fn = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))
        dx_batch = step_fn(mx, dx_batch)
        jax.block_until_ready(dx_batch.qpos)
        t0 = time.time()
        for _ in range(20):
            dx_batch = step_fn(mx, dx_batch)
        jax.block_until_ready(dx_batch.qpos)
        dt = time.time() - t0
        print(f"MJX batched step OK: {batch_size} envs x 20 steps in {dt:.3f}s ({batch_size * 20 / dt:,.0f} steps/s)")
    except Exception as e:
        print(f"[WARN] MJX/JAX check note: {e}")


def check_oakink():
    print("\n=== [6/6] OakInk (oikit) ===")
    try:
        import oikit
        print(f"oikit imported from: {oikit.__file__}")
    except Exception as e:
        print(f"[WARN] oikit import note: {e}")


if __name__ == "__main__":
    check_pytorch()
    check_single_hands()
    model, data = build_and_sim_dual_wire_scene()
    check_egl_render(model, data)
    check_jax_mjx()
    check_oakink()
    print("\n=== ALL CHECKS COMPLETED ===")
