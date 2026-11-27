#!/usr/bin/env python3
"""
Build the Dual-DH116 + 1.0m / r=5mm deformable wire MuJoCo scene matching the
exact hand wrist orientations, tabletop layout, and oblique perspective camera
from the original dexterous-hand-dh116 Isaac Sim setup:
  - Wire runs along Y-axis at x=0.0, z~0.088 on two slim grooved supports (y=±0.25)
  - Hands approach from +X (back-upper side) with palm angled down toward the wire
    using the exact base_pose_wxyz quaternions from gpu_teacher_style_seeds_v1.json
  - 4-DoF wrist per hand (wx, wy, wz, pitch) + 6 active fingers = 20-DoF total
  - Overview (Isaac-style oblique 45° view) + Stereo RGB pair
"""

import json
import pathlib
import os
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

ROOT = pathlib.Path(__file__).resolve().parents[1]
LEFT_XML = ROOT / "resources/manufacturer/DH116V2.0_URDF_MJCF_Files/DH116-V2.0-L/mjcf/DH116-V2.0-L.xml"
RIGHT_XML = ROOT / "resources/manufacturer/DH116V2.0_URDF_MJCF_Files/DH116-V2.0-R/mjcf/DH116-V2.0-R.xml"
TASK_XML = ROOT / "scenes/dual_dh116_wire_3grasp.xml"
STEREO_CALIBRATION = json.loads((ROOT / "configs/cameras/student_stereo.json").read_text())
STEREO_WH = (STEREO_CALIBRATION["width"], STEREO_CALIBRATION["height"])


def configure_stereo(spec, nominal_wire_z):
    # Translate between fixture origins only. Randomized cable poses do not move the rig.
    offset = np.array([0., 0., nominal_wire_z]) - STEREO_CALIBRATION["scene_center_m"]
    for side in ("left", "right"):
        camera = spec.camera(f"stereo_{side}")
        pose = np.array(STEREO_CALIBRATION[f"T_world_{side}"])
        camera.pos = pose[:3, 3] + offset
        # MuJoCo local axes are right, up, back. The calibration uses right, down, forward.
        rotation = pose[:3, :3] @ np.diag([1., -1., -1.])
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rotation.ravel())
        camera.quat = quat
        fy = STEREO_CALIBRATION[f"K_{side}"][1][1]
        camera.fovy = np.rad2deg(2 * np.arctan(STEREO_WH[1] / (2 * fy)))
        camera.resolution = STEREO_WH


WIRE_LENGTH_M = 1.0
WIRE_SEGMENT_M = 0.025
NOMINAL_WIRE_EI = 0.009  # N m^2, shared by the three init1 grasps.

# Coordinates in each manufacturer's link frame. The right thumb's distal
# direction is +Y, while the left thumb's distal direction is -Z.
FINGERTIP_REGIONS = {
    "thumb_left": ("finger14_link", (0.0, -0.010, -0.032), 2, -1.0, 0.02545, 1),
    "thumb_right": ("finger14_link", (0.0, 0.030, -0.012), 1, 1.0, 0.02391, 2),
    "index": ("finger23_link", (0.0, -0.010, 0.040), 2, 1.0, 0.03348, 1),
    "middle": ("finger33_link", (0.0, -0.010, 0.047), 2, 1.0, 0.04052, 1),
    "ring": ("finger43_link", (0.0, -0.010, 0.040), 2, 1.0, 0.03348, 1),
    "pinky": ("finger53_link", (0.0, -0.009, 0.031), 2, 1.0, 0.02380, 1),
}


def configure_grasp_geometry(spec: mujoco.MjSpec):
    """Correct existing scenes before MuJoCo compiles collision structures."""
    for side in ("left", "right"):
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            key = f"thumb_{side}" if finger == "thumb" else finger
            link, position, *_ = FINGERTIP_REGIONS[key]
            spec.site(f"{side}_{link}_pad").pos = position
        # Bit 2 enables palm/wire contact without introducing palm/finger
        # self-collisions in the manufacturer's overlapping meshes.
        spec.geom(f"{side}_base_link").contype = 2
        spec.geom(f"{side}_base_link").conaffinity = 0
    for geom in spec.geoms:
        if geom.parent.name.startswith("B_"):
            geom.conaffinity |= 2


def build_task_spec(init1=False, cable_case=None, *, bending_ei=NOMINAL_WIRE_EI):
    # Exact base orientations from original repo (shifted by [-0.43, 0, -0.22] so wire is at x=0, z~0.088)
    # Left wrist centered at (0.090, +0.165, 0.185), Right wrist at (0.105, -0.165, 0.125)
    base_xml = """
<mujoco model="dual_dh116_wire_3grasp">
  <compiler angle="radian" autolimits="true"/>
  <option gravity="0 0 -9.81" timestep="0.002" iterations="100" integrator="implicitfast"/>

  <visual>
    <headlight diffuse=".33 .33 .33" ambient=".20 .20 .20" specular=".07 .07 .07"/>
    <rgba fog="0.94 0.95 0.96 1"/>
    <global offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="flat" rgb1="0.95 0.96 0.97" rgb2="0.90 0.92 0.94" width="64" height="64"/>
    <material name="table_mat" rgba="0.78 0.79 0.80 1" reflectance="0.03"/>
    <material name="support_mat" rgba="0.45 0.47 0.50 1"/>
    <material name="wire_mat" rgba="0.88 0.48 0.14 1"/>
    <material name="target_mat" rgba="0.15 0.78 0.35 0.35"/>
  </asset>

  <worldbody>
    <light pos="-0.4 -0.4 1.3" dir="0.3 0.3 -1" directional="true" diffuse=".37 .37 .37" specular=".06 .06 .06"/>
    <light pos="0.5 0.3 1.2" dir="-0.3 -0.2 -1" directional="true" diffuse=".16 .16 .16" specular=".06 .06 .06"/>

    <!-- Oblique overview and fixed stereo rig calibrated below -->
    <camera name="overview" pos="-0.44 -0.52 0.38" xyaxes="0.76 -0.65 0 0.34 0.40 0.85"/>
    <camera name="stereo_left" />
    <camera name="stereo_right" />

    <!-- Light gray tabletop at z = 0.0 -->
    <geom name="table" type="box" pos="0.08 0 -0.02" size="0.85 0.85 0.02" material="table_mat"
          condim="4" friction="0.8 0.005 0.001" contype="1" conaffinity="1"/>

    <!-- Two slim grooved supports at y = ±0.24, top at z = 0.084 -->
    <geom name="support_left" type="box" pos="0 0.24 0.042" size="0.028 0.014 0.042" material="support_mat"
          condim="4" friction="1.0 0.005 0.001" contype="1" conaffinity="1"/>
    <geom name="support_left_lip_f" type="box" pos="-0.022 0.24 0.090" size="0.006 0.014 0.007" material="support_mat" contype="1" conaffinity="1"/>
    <geom name="support_left_lip_b" type="box" pos="0.022 0.24 0.090" size="0.006 0.014 0.007" material="support_mat" contype="1" conaffinity="1"/>

    <geom name="support_right" type="box" pos="0 -0.24 0.042" size="0.028 0.014 0.042" material="support_mat"
          condim="4" friction="1.0 0.005 0.001" contype="1" conaffinity="1"/>
    <geom name="support_right_lip_f" type="box" pos="-0.022 -0.24 0.090" size="0.006 0.014 0.007" material="support_mat" contype="1" conaffinity="1"/>
    <geom name="support_right_lip_b" type="box" pos="0.022 -0.24 0.090" size="0.006 0.014 0.007" material="support_mat" contype="1" conaffinity="1"/>

    <!-- Visual target height bar (non-colliding) at z = 0.185 -->
    <geom name="target_bar" type="capsule" fromto="0 -0.22 0.185 0 0.22 0.185" size="0.0025"
          material="target_mat" contype="0" conaffinity="0"/>

    <!-- Deformable 1.0 m, r=0.005 m, 20-segment elastic wire running along Y-axis -->
    <body name="wire_root" pos="0.0 -0.50 0.092" euler="0 0 1.5707963">
      <freejoint name="wire_free"/>
      <composite type="cable" curve="s" count="21 1 1" size="1.0" initial="none">
        <joint kind="main" stiffness="0.06" damping="0.012"/>
        <geom type="capsule" size="0.005" density="700" material="wire_mat"
              condim="4" friction="1.5 0.02 0.004" solref="0.008 1" solimp="0.9 0.98 0.001"
              contype="1" conaffinity="3"/>
      </composite>
    </body>

    <!-- Left DH116 wrist (world-axis slide carriage + local wrist pitch) using exact repo orientation -->
    <body name="left_wrist_base" pos="0.090 0.165 0.185">
      <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      <joint name="left_wx" type="slide" axis="1 0 0" range="-0.15 0.15" damping="25"/>
      <joint name="left_wy" type="slide" axis="0 1 0" range="-0.15 0.15" damping="25"/>
      <joint name="left_wz" type="slide" axis="0 0 1" range="-0.12 0.22" damping="25"/>
      <body name="left_wrist_rot" pos="0 0 0" quat="-0.4821 -0.5623 0.6110 0.2795">
        <inertial pos="0 0 0" mass="0.05" diaginertia="5e-5 5e-5 5e-5"/>
        <joint name="left_wrx" type="hinge" axis="1 0 0" range="-0.55 0.55" damping="4.0" armature="0.02"/>
        <frame name="left_hand_mount"/>
      </body>
    </body>

    <!-- Right DH116 wrist (world-axis slide carriage + local wrist pitch) using exact repo orientation -->
    <body name="right_wrist_base" pos="0.105 -0.165 0.125">
      <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      <joint name="right_wx" type="slide" axis="1 0 0" range="-0.15 0.15" damping="25"/>
      <joint name="right_wy" type="slide" axis="0 1 0" range="-0.15 0.15" damping="25"/>
      <joint name="right_wz" type="slide" axis="0 0 1" range="-0.12 0.22" damping="25"/>
      <body name="right_wrist_rot" pos="0 0 0" quat="0.6357 0.4640 -0.4019 -0.4680">
        <inertial pos="0 0 0" mass="0.05" diaginertia="5e-5 5e-5 5e-5"/>
        <joint name="right_wrx" type="hinge" axis="1 0 0" range="-0.55 0.55" damping="4.0" armature="0.02"/>
        <frame name="right_hand_mount"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_left_wx" joint="left_wx" kp="300" kv="30" ctrlrange="-0.15 0.15"/>
    <position name="act_left_wy" joint="left_wy" kp="300" kv="30" ctrlrange="-0.15 0.15"/>
    <position name="act_left_wz" joint="left_wz" kp="300" kv="30" ctrlrange="-0.12 0.22"/>
    <position name="act_left_wrx" joint="left_wrx" kp="60" kv="6" ctrlrange="-0.55 0.55"/>
    <position name="act_right_wx" joint="right_wx" kp="300" kv="30" ctrlrange="-0.15 0.15"/>
    <position name="act_right_wy" joint="right_wy" kp="300" kv="30" ctrlrange="-0.15 0.15"/>
    <position name="act_right_wz" joint="right_wz" kp="300" kv="30" ctrlrange="-0.12 0.22"/>
    <position name="act_right_wrx" joint="right_wrx" kp="60" kv="6" ctrlrange="-0.55 0.55"/>
  </actuator>
</mujoco>
"""
    if init1:
        xml = ET.fromstring(base_xml)
        world = xml.find("worldbody")
        # Build the cable around the fixed hand and support stations.
        wire = world.find("body[@name='wire_root']")
        wire.set("pos", f"0 {-WIRE_LENGTH_M / 2} 0.067")
        cable = wire.find("composite")
        cable.set("size", str(WIRE_LENGTH_M))
        cable.set("count", f"{round(WIRE_LENGTH_M / WIRE_SEGMENT_M) + 1} 1 1")
        # Convert bending rigidity (N m^2) to joint stiffness using the segment length.
        segment_length = float(cable.get("size")) / (int(cable.get("count").split()[0]) - 1)
        scale = cable_case.stiffness_scale if cable_case is not None else 1.0
        cable.find("joint").set("stiffness", str(scale * bending_ei / segment_length))
        for geom in world.findall("geom"):
            if geom.get("name").startswith("support_"):
                pos = [float(v) for v in geom.get("pos").split()]
                if "lip" in geom.get("name"):
                    pos[2] -= 0.024
                else:
                    pos[2] = 0.030
                    geom.set("size", "0.028 0.014 0.030")
                geom.set("pos", " ".join(map(str, pos)))
        world.find("body[@name='left_wrist_base']").set("pos", "0.10 -0.17 0.10")
        world.find("body[@name='right_wrist_base']").set("pos", "0.10 0.17 0.10")
        if cable_case is not None:
            rotation, origin = cable_case.rotation, cable_case.origin
            yaw = np.deg2rad(cable_case.yaw_deg)
            radius = cable_case.radius_mm / 1000
            wire.set("pos", f"0 {-WIRE_LENGTH_M / 2} {0.062 + radius}")
            for element in [wire, *[g for g in world.findall("geom") if g.get("name").startswith("support_")]]:
                p = rotation @ np.fromstring(element.get("pos"), sep=" ") + origin
                element.set("pos", " ".join(map(str, p)))
                element.set("euler", f"0 0 {yaw + (np.pi / 2 if element is wire else 0)}")
            cable.find("geom").set("size", str(radius))
            cable.find("geom").set("friction", f"{cable_case.friction} 0.02 0.004")
            cable.find("geom").set("priority", "1")
        base_xml = ET.tostring(xml, encoding="unicode")
    spec = mujoco.MjSpec.from_string(base_xml)
    configure_stereo(spec, 0.067 if init1 else 0.092)
    left_spec = mujoco.MjSpec.from_file(str(LEFT_XML))
    right_spec = mujoco.MjSpec.from_file(str(RIGHT_XML))

    for hand_spec, xml_file in ((left_spec, LEFT_XML), (right_spec, RIGHT_XML)):
        mesh_dir = (xml_file.parent / "../meshes").resolve()
        hand_spec.meshdir = ""
        for mesh in hand_spec.meshes:
            mesh.file = str(mesh_dir / pathlib.Path(mesh.file).name)

    # Full 5 fingertip pad sites + palm pad site
    for side, hand_spec in (("left", left_spec), ("right", right_spec)):
        pad_offsets = {"base_link": [0.0, -0.015, 0.088]}
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            key = f"thumb_{side}" if finger == "thumb" else finger
            link, position, *_ = FINGERTIP_REGIONS[key]
            pad_offsets[link] = position
        for bname, offset in pad_offsets.items():
            body = hand_spec.body(bname)
            site = body.add_site()
            site.name = "palm_pad" if bname == "base_link" else f"{bname}_pad"
            site.pos = offset
            site.size = [0.004, 0.004, 0.004]
            site.rgba = [0.1, 0.85, 0.4, 0.5] if bname == "base_link" else [0.1, 0.7, 1.0, 0.5]
        for g in hand_spec.geoms:
            if g.contype == 1:
                g.friction = [1.6, 0.02, 0.004]
        hand_spec.geom("base_link").contype = 2
        hand_spec.geom("base_link").conaffinity = 0

    spec.attach(left_spec, prefix="left_", frame=spec.frame("left_hand_mount"))
    spec.attach(right_spec, prefix="right_", frame=spec.frame("right_hand_mount"))

    return spec


def build_task_xml(out_path: pathlib.Path = TASK_XML) -> pathlib.Path:
    spec = build_task_spec()
    spec.compile()
    return write_scene(spec, out_path)


def write_scene(spec, out_path):
    """Write reloadable MJCF with paths relative to the exported scene."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xml = ET.fromstring(spec.to_xml())
    for mesh in xml.findall("./asset/mesh[@file]"):
        path = pathlib.Path(mesh.get("file"))
        if not path.is_absolute():
            side = mesh.get("name").split("_", 1)[0]
            hand_xml = {"left": LEFT_XML, "right": RIGHT_XML}[side]
            path = hand_xml.parent.parent / "meshes" / path.name
        mesh.set("file", os.path.relpath(path, out_path.parent))
    with tempfile.NamedTemporaryFile(dir=out_path.parent, delete=False) as stream:
        pending = pathlib.Path(stream.name)
    try:
        ET.ElementTree(xml).write(pending, encoding="utf-8")
        os.replace(pending, out_path)
    finally:
        pending.unlink(missing_ok=True)
    return out_path


if __name__ == "__main__":
    p = build_task_xml()
    m = mujoco.MjModel.from_xml_path(str(p))
    print(f"Built {p}: nbody={m.nbody}, njnt={m.njnt}, nu={m.nu}, neq={m.neq}")
