#!/usr/bin/env python3
"""
Multi-Grasp (Pinch / Tripod / Power) Dual-DH116 Deformable Wire Environment.
Pinch requires opposing thumb/index fingertip contacts. Tripod additionally
requires the middle fingertip. Unused fingers stay extended and clear of the
wire. Power requires all five fingers to contact and close around the wire,
with supporting contact on the palm. Both hands must satisfy their mode.

Grounded in real SHA256-verified OakInk-Shape slender-object grasp priors on active fingers.
"""

import json
import os
import pathlib
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

from wire_pipeline.scene_builder import (
    build_task_xml, build_task_spec, TASK_XML, STEREO_WH, FINGERTIP_REGIONS, configure_grasp_geometry,
)
from wire_pipeline import init1_task, pinch_geometry
from wire_pipeline import power_retention, palm_wrap
from wire_pipeline.power_acquisition import PowerSequence

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRIORS_JSON = ROOT / "data/oakink_dh116_priors.json"

JOINT_PROFILES = ("joint", "joint_wrap", "joint_parallel", "joint_retention")
PARALLEL_PROFILES = ("power_parallel", "joint_parallel", "joint_retention", "power_retention")
GRASP_MODES = ("pinch", "tripod", "power")
MODE_TO_IDX = {m: i for i, m in enumerate(GRASP_MODES)}

ACTUATOR_ORDER = [
    # Left wrist (4: world x, y, z + local pitch rx) + Left DH116 active fingers (6)
    "act_left_wx", "act_left_wy", "act_left_wz", "act_left_wrx",
    "left_act_finger11", "left_act_finger12", "left_act_finger21",
    "left_act_finger31", "left_act_finger41", "left_act_finger51",
    # Right wrist (4) + Right DH116 active fingers (6)
    "act_right_wx", "act_right_wy", "act_right_wz", "act_right_wrx",
    "right_act_finger11", "right_act_finger12", "right_act_finger21",
    "right_act_finger31", "right_act_finger41", "right_act_finger51",
]

# Strict finger action masks per mode (1.0 = active, 0.0 = hard-locked straight at 0.05 rad)
# Indices within 6-finger vector: [thumb_abd(11), thumb_flex(12), index(21), middle(31), ring(41), pinky(51)]
MODE_FINGER_MASK = {
    "pinch":  np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    "tripod": np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32),
    "power":  np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
}
STRAIGHT_FINGER_Q = 0.04  # Cleanly extended upward, out of the way of the wire
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MODE_FINGERS = {"pinch": FINGERS[:2], "tripod": FINGERS[:3], "power": FINGERS}
MIN_CONTACT_FORCE = 1e-4  # N, exclude unloaded collision candidates
POWER_MIN_Q = np.array([0.90, 0.50, 0.95, 0.95, 0.95, 0.95], dtype=np.float32)
GRASP_HOLD_SECONDS = 1.0

# Mode-specific initial wrist offsets (left 4 + right 4) so all 3 modes start poised cleanly above/around the wire
MODE_WRIST_INIT = {
    "pinch":  (np.array([0.005, 0.0, 0.015, 0.0], dtype=np.float32),
               np.array([-0.010, 0.0, 0.015, 0.0], dtype=np.float32)),
    "tripod": (np.array([0.005, 0.0, 0.015, 0.0], dtype=np.float32),
               np.array([-0.010, 0.0, 0.015, 0.0], dtype=np.float32)),
    "power":  (np.array([-0.010, 0.0, 0.005, 0.05], dtype=np.float32),
               np.array([-0.020, 0.0, 0.010, 0.05], dtype=np.float32)),
}

WIRE_SAMPLE_BODIES = ["B_first", "B_4", "B_6", "B_10", "B_13", "B_16", "B_last"]
WIRE_MID_BODIES = ["B_6", "B_7", "B_8", "B_9", "B_10", "B_11", "B_12", "B_13", "B_14"]


def load_oakink_priors(path: pathlib.Path = PRIORS_JSON) -> dict:
    assert path.exists(), f"Real OakInk prior file missing: {path}."
    return json.loads(path.read_text(encoding="utf-8"))


class DualDH116WireEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: pathlib.Path = TASK_XML,
        priors_path: pathlib.Path = PRIORS_JSON,
        grasp_mode: str = "multi",
        max_steps: int = 240,
        substeps: int = 10,
        target_z: float = 0.185,
        wire_x_rand: float = 0.012,
        stereo_size: int | None = None,
        enable_renderer: bool = False,
        task_profile: str = "legacy",
        cable_case: pinch_geometry.CableCase | None = None,
        carry_reference: bool = False,
    ):
        super().__init__()
        assert grasp_mode in ("multi", "pinch", "tripod", "power"), f"Invalid grasp_mode: {grasp_mode}"

        xml_path = pathlib.Path(xml_path)
        if not xml_path.exists():
            build_task_xml(xml_path)

        self.requested_profile = task_profile
        self.retention_task = task_profile == "power_retention" or (task_profile == "joint_retention" and grasp_mode == "power")
        self.retention = None
        task_profile = {"power_retention": "power_parallel", "joint_retention": "joint_parallel"}.get(task_profile, task_profile)
        self.parallel_power = task_profile == "power_parallel" or (task_profile == "joint_parallel" and grasp_mode == "power")
        if task_profile in PARALLEL_PROFILES:
            task_profile = "joint_wrap" if task_profile == "joint_parallel" else "power_wrap"
        self.wrap_schema = task_profile in ("joint_wrap", "power_wrap")
        self.palm_wrap_task = task_profile == "power_wrap" or (task_profile == "joint_wrap" and grasp_mode == "power")
        self.palm_wrap = None
        self.joint_training = task_profile in ("joint", "joint_wrap")
        if task_profile == "power_wrap":
            task_profile = "power_sequential"
        if self.joint_training:
            if grasp_mode not in GRASP_MODES:
                raise ValueError("each joint-training lane needs a fixed grasp mode")
            task_profile = {"pinch": "pinch_general", "tripod": "init1", "power": "power_sequential"}[grasp_mode]
            carry_reference = True
        if task_profile == "power_sequential":
            if grasp_mode not in ("multi", "power"):
                raise ValueError("power_sequential requires Power")
            grasp_mode = "power"
            carry_reference = True
        self.carry_reference = carry_reference
        self.power_reach = carry_reference and grasp_mode == "power"
        if carry_reference and not (
            (grasp_mode == "pinch" and task_profile == "pinch_general")
            or (grasp_mode in ("tripod", "power") and task_profile in ("init1", "power_sequential"))
        ):
            raise ValueError("carry_reference requires a single strict grasp and its matching profile")
        if carry_reference:
            self.carry_pose = json.loads((ROOT / "configs/tasks/carry113_mujoco.json").read_text())["grasps"][grasp_mode]
        if self.palm_wrap_task:
            self.carry_pose = json.loads((ROOT / "configs/tasks/power_palm_wrap.json").read_text())
        self.pinch_general = task_profile == "pinch_general"
        if self.pinch_general:
            grasp_mode = "pinch"
        elif cable_case is not None:
            raise ValueError("cable cases require pinch_general")
        self.cable_case = (cable_case or pinch_geometry.TRAIN_CASES[0]) if self.pinch_general else None
        self.init1 = task_profile in ("init1", "pinch_general", "power_sequential")
        if self.init1:
            spec = build_task_spec(init1=True, cable_case=self.cable_case)
        else:
            spec = mujoco.MjSpec.from_file(str(xml_path))
        configure_grasp_geometry(spec)
        if self.retention_task:
            power_retention.configure_scene(spec)
            for hand in self.carry_pose.values():
                hand["offset"][2] = .14
        self.model = spec.compile()
        if carry_reference and grasp_mode in ("pinch", "tripod"):
            # Reduce soft-constraint tangential drift in precision grasps.
            self.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
            self.model.opt.impratio = 10
            self.model.opt.tolerance = 1e-10
        if task_profile not in ("legacy", "grasp_lift", "init1", "pinch_general", "power_sequential"):
            raise ValueError(f"Unknown task profile: {task_profile}")
        self.task_profile = task_profile
        self.physics_splits = 4 if self.retention_task else 1
        if task_profile != "legacy":
            self.model.opt.timestep = 1 / (480 * self.physics_splits)
            substeps = 8
            max_steps = 1800 if carry_reference else 600
        self.data = mujoco.MjData(self.model)
        if self.init1:
            self.references = json.loads(init1_task.REFERENCE_PATH.read_text())["grasps"]
            self.courses = {mode: init1_task.GraspCourse() for mode in GRASP_MODES}

        self.priors_data = load_oakink_priors(priors_path)
        self.mode_seeds = {
            m: np.array([s["q_active"] for s in self.priors_data["modes"][m]["seeds"]], dtype=np.float32)
            for m in GRASP_MODES
        }
        self.mode_means = {
            m: np.array(self.priors_data["modes"][m]["q_mean"], dtype=np.float32)
            for m in GRASP_MODES
        }

        self.grasp_mode_cfg = grasp_mode
        self.active_mode = "pinch" if grasp_mode == "multi" else grasp_mode
        self.current_oakink_prior = self.mode_means[self.active_mode].copy()
        self._episode_counter = 0

        self.max_steps = max_steps
        self.substeps = substeps
        self.target_z = target_z
        self.wire_x_rand = wire_x_rand
        self.stereo_size = stereo_size
        self.stereo_wh = STEREO_WH if stereo_size is None else (stereo_size, stereo_size)

        self.act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ACTUATOR_ORDER],
            dtype=np.int32,
        )
        self.ctrl_low = self.model.actuator_ctrlrange[self.act_ids, 0].astype(np.float32)
        self.ctrl_high = self.model.actuator_ctrlrange[self.act_ids, 1].astype(np.float32)

        self.act_jnt_ids = self.model.actuator_trnid[self.act_ids, 0]
        self.act_qpos_adr = self.model.jnt_qposadr[self.act_jnt_ids]
        self.act_qvel_adr = self.model.jnt_dofadr[self.act_jnt_ids]

        self.sites = {}
        for side in ("left", "right"):
            self.sites[side] = {
                "palm": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm_pad"),
                "thumb": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_finger14_link_pad"),
                "index": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_finger23_link_pad"),
                "middle": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_finger33_link_pad"),
                "ring": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_finger43_link_pad"),
                "pinky": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_finger53_link_pad"),
            }

        self.wire_sample_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in WIRE_SAMPLE_BODIES
        ]
        self.wire_mid_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in WIRE_MID_BODIES
        ]
        # Wire runs from y=-0.50 (B_first) to y=+0.50 (B_last):
        # Right hand is at y=-0.165 (near B_6), Left hand is at y=+0.165 (near B_13)
        self.wire_right_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "B_6")
        self.wire_left_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "B_13")
        self.wire_free_qpos_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "wire_free")
        ]

        self.wire_geom_ids = set()
        self.support_geom_ids = {
            gid for gid in range(self.model.ngeom)
            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("support_")
        }
        self.finger_geoms = {
            "left": {"thumb": set(), "index": set(), "middle": set(), "ring": set(), "pinky": set()},
            "right": {"thumb": set(), "index": set(), "middle": set(), "ring": set(), "pinky": set()},
        }
        self.geom_finger = {}
        self.tip_geom_regions = {}
        self.distal_pad_geoms = set()
        self.palm_geoms = {
            self.model.geom(f"{side}_base_link").id: side for side in ("left", "right")
        }
        for side in ("left", "right"):
            for finger in FINGERS:
                key = f"thumb_{side}" if finger == "thumb" else finger
                link, _, axis, direction, cutoff, pad_axis = FINGERTIP_REGIONS[key]
                gid = self.model.geom(f"{side}_{link}").id
                self.distal_pad_geoms.add(gid)
                self.tip_geom_regions[gid] = (axis, direction, cutoff, pad_axis)
                # The rubber pad and its distal shell share the same link frame.
                # Both can contact the cable inside the physical fingertip region.
                shell_links = {"thumb": "finger13_link", "index": "finger22_link",
                               "middle": "finger32_link", "ring": "finger42_link", "pinky": "finger52_link"}
                shell_gid = self.model.geom(f"{side}_{shell_links[finger]}").id
                self.tip_geom_regions[shell_gid] = (axis, direction, cutoff, pad_axis)
        finger_prefix_map = {
            "finger1": "thumb", "finger2": "index", "finger3": "middle",
            "finger4": "ring", "finger5": "pinky",
        }
        for gid in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[gid]) or ""
            if bname.startswith("B_"):
                self.wire_geom_ids.add(gid)
            else:
                for side in ("left", "right"):
                    if bname.startswith(f"{side}_finger"):
                        for fp, fname in finger_prefix_map.items():
                            if bname.startswith(f"{side}_{fp}"):
                                self.finger_geoms[side][fname].add(gid)
                                self.geom_finger[gid] = (side, fname)

        self.action_scale = np.array([
            0.010, 0.010, 0.010, 0.04, 0.14, 0.14, 0.16, 0.16, 0.16, 0.16,
            0.010, 0.010, 0.010, 0.04, 0.14, 0.14, 0.16, 0.16, 0.16, 0.16,
        ], dtype=np.float32)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(24 if self.init1 else 20,), dtype=np.float32)
        self.wire_body_ids = sorted({int(self.model.geom_bodyid[g]) for g in self.wire_geom_ids})
        if self.init1:
            # Keep the seven observation landmarks at the same fractions along the cable.
            n = len(self.wire_body_ids)
            self.wire_sample_ids = [self.wire_body_ids[min(round(n * fraction), n - 1)]
                                    for fraction in (0., .2, .3, .5, .65, .8, 1.)]
            self.wire_mid_ids = self.wire_body_ids[round(.3*n):round(.7*n)+1]
        self.external_geoms = self.support_geom_ids | {int(self.model.geom("table").id)}
        if self.init1:
            self.wire_weight = -self.model.opt.gravity[2] * self.model.body_mass[self.wire_body_ids].sum()
        if self.task_profile != "legacy":
            self.action_scale = np.tile([0, 0, 0.05 / 60, 0, *([1.2 / 60] * 6)], 2).astype(np.float32)
        if self.power_reach:
            self.action_scale[[0, 1, 10, 11]] = 0.05 / 60
        if self.pinch_general:
            self.action_scale[[0, 1, 10, 11]] = 0.05 / 60
            self.action_scale[[3, 13]] = 0.5 / 60
            self.wrist_corrections = [0, 1, 3, 10, 11, 13]
            self.wire_geom_by_body = {self.model.geom_bodyid[g]: g for g in self.wire_geom_ids}
            wire_geoms = sorted(self.wire_geom_ids)
            half_lengths = self.model.geom_size[wire_geoms, 1]
            ends = np.cumsum(2 * half_lengths)
            self.wire_stations = dict(zip(wire_geoms, ends - half_lengths))
            self.wire_mid_station = ends[-1] / 2
            self.cable_rotation = self.cable_case.rotation
            self.cable_origin = self.cable_case.origin

        self.last_action = np.zeros(20, dtype=np.float32)
        self.current_ctrl = np.zeros(20, dtype=np.float32)
        self.wire_x_offset = 0.0
        self.init_wire_z = 0.075
        self.step_count = 0
        self.compliant_steps = 0
        self.success_steps = 0
        self.grasp_wire_origin = None

        dummy_obs = self.get_privileged_obs()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=dummy_obs.shape, dtype=np.float32
        )

        self._stereo_renderer = None
        self._overview_renderer = None
        if enable_renderer:
            self._ensure_renderers()

    def _ensure_renderers(self):
        if self._stereo_renderer is None:
            self._stereo_renderer = mujoco.Renderer(
                self.model, height=self.stereo_wh[1], width=self.stereo_wh[0]
            )
        if self._overview_renderer is None:
            self._overview_renderer = mujoco.Renderer(self.model, height=480, width=640)

    def _mode_onehot(self) -> np.ndarray:
        oh = np.zeros(3, dtype=np.float32)
        oh[MODE_TO_IDX[self.active_mode]] = 1.0
        return oh

    def _enforce_finger_lock(self, ctrl: np.ndarray) -> np.ndarray:
        """Hard-lock non-participating fingers straight in Pinch (3,4,5) and Tripod (4,5)."""
        mask = MODE_FINGER_MASK[self.active_mode]
        out = ctrl.copy()
        for i, start in enumerate((4, 14)):
            f = out[start : start + 6]
            locked = self.reset_fingers[i] if self.init1 else STRAIGHT_FINGER_Q
            out[start : start + 6] = np.where(mask > 0.5, f, locked)
        return out

    def _contact_region(self, geom_id: int, world_position: np.ndarray) -> str:
        """Classify the actual contact point in the manufacturer's body frame."""
        bid = self.model.geom_bodyid[geom_id]
        local = self.data.xmat[bid].reshape(3, 3).T @ (world_position - self.data.xpos[bid])
        if geom_id in self.palm_geoms:
            return "palm" if local[1] < -0.005 and 0.05 <= local[2] <= 0.12 else "other"
        if geom_id in self.tip_geom_regions:
            axis, direction, cutoff, pad_axis = self.tip_geom_regions[geom_id]
            # Last 12 mm of the rubber pad on its palmar surface.
            if direction * local[axis] >= cutoff and local[pad_axis] <= -0.002:
                return "tip"
        return "other"

    def _detect_grasp_contacts(self) -> dict:
        contacts = {}
        if self.init1:
            midpoint = self.data.xpos[self.wire_sample_ids[3], 1]
        for side in ("left", "right"):
            contacts[side] = {
                "fingers": dict.fromkeys(FINGERS, False),
                "tips": dict.fromkeys(FINGERS, False),
                "non_tip": dict.fromkeys(FINGERS, False),
                "tip_normals": {f: np.zeros(3) for f in FINGERS},
                "palm": False,
                "palm_any": False,
                "normal_force_n": 0.0,
                "wire_force_n": np.zeros(3),
            }
            if self.init1:
                contacts[side].update(pad_loads=dict.fromkeys((*MODE_FINGERS[self.active_mode],)
                                      + (("palm",) if self.active_mode == "power" else ()), 0.0),
                                      palm_normal=np.zeros(3), foreign_load=0.0)
            if self.palm_wrap_task:
                pads = (*FINGERS, "palm")
                contacts[side].update(wrap_loads=dict.fromkeys(pads, 0.),
                                      wrap_normals={p: np.zeros(3) for p in pads}, wrap_foreign=0.)
            if self.pinch_general:
                contacts[side]["pinch_samples"] = {"thumb": [], "index": []}
        force = np.zeros(6)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            other = g2 if g1 in self.wire_geom_ids else (g1 if g2 in self.wire_geom_ids else None)
            if other not in self.geom_finger and other not in self.palm_geoms:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force)
            if force[0] <= MIN_CONTACT_FORCE:
                continue
            region = self._contact_region(other, con.pos)
            side = self.palm_geoms[other] if other in self.palm_geoms else self.geom_finger[other][0]
            direction = 1.0 if other == g1 else -1.0
            contacts[side]["normal_force_n"] += float(force[0])
            contacts[side]["wire_force_n"] += direction * con.frame.reshape(3, 3).T @ force[:3]
            if self.init1:
                c = contacts[side]
                pad = "palm" if other in self.palm_geoms else self.geom_finger[other][1]
                correct_side = (con.pos[1] < midpoint) if side == "left" else (con.pos[1] > midpoint)
                if self.palm_wrap_task:
                    palm_wrap.record_contact(self, c, other, side, pad, con.pos, direction * con.frame[:3],
                                             force[0], correct_side)
                on_pad = region == ("palm" if pad == "palm" else "tip")
                if self.pinch_general:
                    wire_geom = g1 if other == g2 else g2
                    correct_side = (self.wire_stations[wire_geom] < self.wire_mid_station) == (side == "left")
                    on_pad &= other in self.distal_pad_geoms
                if pad in c["pad_loads"] and on_pad and correct_side:
                    c["pad_loads"][pad] += force[0]
                    normal = c["palm_normal"] if pad == "palm" else c["tip_normals"][pad]
                    normal += direction * force[0] * con.frame[:3]
                    if self.pinch_general:
                        sample = pinch_geometry.contact_sample(
                            con.pos, direction * con.frame[:3], force[0], self.data.geom_xpos[wire_geom],
                            -self.data.geom_xmat[wire_geom].reshape(3, 3)[:, 2], self.model.geom_size[wire_geom, 1],
                            self.wire_stations[wire_geom],
                        )
                        if sample is not None:
                            c["pinch_samples"][pad].append(sample)
                        else:
                            c["foreign_load"] += force[0]
                else:
                    c["foreign_load"] += force[0]
            if other in self.palm_geoms:
                side = self.palm_geoms[other]
                contacts[side]["palm_any"] = True
                contacts[side]["palm"] |= region == "palm"
                continue
            side, finger = self.geom_finger[other]
            c = contacts[side]
            c["fingers"][finger] = True
            c["tips"][finger] |= region == "tip"
            c["non_tip"][finger] |= region != "tip"
            if region == "tip" and not self.init1:
                direction = 1.0 if other == g1 else -1.0
                c["tip_normals"][finger] += direction * force[0] * con.frame[:3]
        if self.pinch_general:
            for row in contacts.values():
                samples = row["pinch_samples"]
                row["clean_geometry"] = pinch_geometry.clean_pinch(
                    samples["thumb"], samples["index"], self.cable_case.radius_mm / 1000,
                )
        return contacts

    def _detect_finger_contacts(self) -> dict:
        contacts = self._detect_grasp_contacts()
        return {side: contacts[side]["fingers"] for side in ("left", "right")}

    def _hand_mode_compliant(self, contacts: dict, q_fingers: np.ndarray) -> bool:
        if self.init1:
            return self._init1_grip(contacts)[0]
        required = MODE_FINGERS[self.active_mode]
        if self.active_mode == "power":
            return bool(
                all(contacts["fingers"].values())
                and contacts["palm"]
                and np.all(q_fingers >= POWER_MIN_Q)
            )
        normals = contacts["tip_normals"]
        thumb_normal = normals["thumb"]
        opposing_normal = sum((normals[f] for f in required[1:]), start=np.zeros(3))
        denominator = np.linalg.norm(thumb_normal) * np.linalg.norm(opposing_normal)
        opposed = np.dot(thumb_normal, opposing_normal) < -0.2 * max(denominator, 1e-12)
        inactive = MODE_FINGER_MASK[self.active_mode] < 0.5
        return bool(
            all(contacts["tips"][f] for f in required)
            and not any(contacts["fingers"][f] for f in FINGERS if f not in required)
            and not any(contacts["non_tip"].values())
            and not contacts["palm_any"]
            and np.all(np.abs(q_fingers[inactive] - STRAIGHT_FINGER_Q) <= 0.08)
            and opposed
        )

    def _init1_grip(self, contacts):
        loads = np.array(list(contacts["pad_loads"].values()))
        normals = np.array([contacts["palm_normal"] if key == "palm" else contacts["tip_normals"][key]
                            for key in contacts["pad_loads"]])
        valid, touches, progress, balance = init1_task.grip_metrics(self.active_mode, loads, normals)
        if self.pinch_general:
            clean, score, _, _ = contacts["clean_geometry"]
            return valid and clean, touches, 0.5 * (progress + score), balance * clean
        return valid, touches, progress, balance

    def _horizontal_approach(self):
        progress = []
        for side, wire in (("left", self.wire_left_id), ("right", self.wire_right_id)):
            geom = self.wire_geom_by_body[wire]
            center = self.data.geom_xpos[geom]
            tangent = -self.data.geom_xmat[geom].reshape(3, 3)[:, 2]
            lateral = np.cross(tangent, [0., 0., 1.])
            if np.linalg.norm(lateral) < 0.1:
                progress.append(0.)
                continue
            lateral *= (self.cable_case.radius_mm / 1000) / np.linalg.norm(lateral)
            tips = self.data.site_xpos[[self.sites[side]["thumb"], self.sites[side]["index"]]]
            station = np.clip((tips.mean(0) - center) @ tangent, -0.0125, 0.0125)
            target = center + tangent * station + np.stack([lateral, -lateral])
            error = min(np.linalg.norm(tips - target, axis=1).mean(),
                        np.linalg.norm(tips - target[::-1], axis=1).mean())
            progress.append(float(np.exp(-error / 0.018)))
        return float(np.mean(progress))

    def get_proprio(self) -> np.ndarray:
        """Student low-dim proprioception ONLY (43-dim): qpos(20) + last_action(20) + mode_onehot(3)."""
        qpos = self.data.qpos[self.act_qpos_adr].astype(np.float32)
        return np.concatenate([qpos, self.last_action, self._mode_onehot()], axis=0)

    def get_aux_wire_target(self) -> np.ndarray:
        wl = self.data.xpos[self.wire_left_id].astype(np.float32)
        wr = self.data.xpos[self.wire_right_id].astype(np.float32)
        return np.concatenate([wl, wr], axis=0)

    def get_privileged_obs(self) -> np.ndarray:
        qpos = self.data.qpos[self.act_qpos_adr].astype(np.float32)
        qvel = np.clip(self.data.qvel[self.act_qvel_adr], -10.0, 10.0).astype(np.float32)

        wl = self.data.xpos[self.wire_left_id].astype(np.float32)
        wr = self.data.xpos[self.wire_right_id].astype(np.float32)

        rel_vecs = []
        for side, wtarget in (("left", wl), ("right", wr)):
            for key in ("palm", "thumb", "index", "middle", "ring", "pinky"):
                rel_vecs.append(self.data.site_xpos[self.sites[side][key]].astype(np.float32) - wtarget)
        rel_vecs = np.concatenate(rel_vecs, axis=0)  # 36

        wire_pts = np.concatenate(
            [self.data.xpos[bid].astype(np.float32) for bid in self.wire_sample_ids], axis=0
        )  # 21

        mid_zs = np.array([self.data.xpos[bid][2] for bid in self.wire_mid_ids], dtype=np.float32)
        z_mid = float(mid_zs.mean())
        z_sag = float(mid_zs.max() - mid_zs.min())

        if self.retention_task:
            fingers = self.retention.finger_geometry if self.retention else np.zeros((2, 5))
            enclosed = self.retention.enclosed if self.retention else [False, False]
            c_vec = fingers.ravel()
            pad_features = np.column_stack((fingers, enclosed)).ravel().tolist()
        else:
            contacts = self._detect_grasp_contacts()
            region = "fingers" if self.active_mode == "power" else "tips"
            c = {side: contacts[side][region] for side in ("left", "right")}
            c_vec = np.array(
                [float(c[s][f]) for s in ("left", "right") for f in ("thumb", "index", "middle", "ring", "pinky")],
                dtype=np.float32,
            )  # 10

            if self.joint_training or self.task_profile == "power_sequential":
                pad_features = [contacts[side]["pad_loads"].get(pad, 0.) for side in init1_task.HANDS
                                for pad in (*FINGERS, "palm")]

        extras = [self.target_z - z_mid, z_sag, float(self.wire_x_offset)]
        if self.init1:
            extras += [min(getattr(self, "clamp_ticks", 0), init1_task.DWELL_TICKS) / init1_task.DWELL_TICKS,
                       self.hold_ticks / init1_task.HOLD_TICKS if hasattr(self, "hold_ticks") else 0,
                       self.courses[self.active_mode].level / 4]
        if self.joint_training:
            # Fixed order for every grasp, including idle pads. Zero dwell means no confirmed grasp.
            extras.extend(pad_features)
            seq = getattr(self, "power_sequence", None)
            extras.extend([min(n / init1_task.DWELL_TICKS, 1.) for n in seq.dwell] if seq else [0., 0.])
            extras.extend([contacts[s]["clean_geometry"][1] for s in init1_task.HANDS] if self.pinch_general else [0., 0.])
            if self.wrap_schema:
                extras.extend(self.palm_wrap.entered if self.palm_wrap else [False, False])
            extras.extend(self.cable_case.context if self.cable_case else [1., 1., 1.])
            retained = getattr(self, "carry_retained", False)
            ready = getattr(self, "carry_ready", False)
            extras.extend([seq.can_move(h) for h in range(2)] if seq else [not retained, not retained])
            extras.append(retained or (ready and not self.pinch_general))
        elif self.task_profile == "power_sequential":
            seq = getattr(self, "power_sequence", None)
            extras.extend(pad_features)
            extras.extend([min(n / init1_task.DWELL_TICKS, 1.) for n in seq.dwell] if seq else [0., 0.])
            if self.wrap_schema:
                extras.extend(self.palm_wrap.entered if self.palm_wrap else [False, False])
            # The final three phase flags precede the common 29-field suffix.
            extras += [float(seq.can_move(h)) if seq else 0. for h in range(2)]
            extras += [float(getattr(self, "carry_ready", False))]
        if self.pinch_general and not self.joint_training:
            extras += [self.cable_case.radius_mm / 5, *(contacts[s]["clean_geometry"][1] for s in init1_task.HANDS)]
            # Kept directly before the mode/goal/action suffix for policy masking.
            extras += [float(getattr(self, "latched_fingers", None) is not None)]
        return np.concatenate(
            [qpos, qvel, rel_vecs, wire_pts, c_vec, np.array(extras, dtype=np.float32),
             self._mode_onehot(), self.current_oakink_prior, self.last_action],
            axis=0,
        )

    def render_stereo(self) -> tuple[np.ndarray, np.ndarray]:
        self._ensure_renderers()
        self._stereo_renderer.update_scene(self.data, camera="stereo_left")
        img_l = self._stereo_renderer.render().copy()
        self._stereo_renderer.update_scene(self.data, camera="stereo_right")
        img_r = self._stereo_renderer.render().copy()
        return img_l, img_r

    def render_overview(self) -> np.ndarray:
        self._ensure_renderers()
        self._overview_renderer.update_scene(self.data, camera="overview")
        return self._overview_renderer.render().copy()

    def reset(self, seed=None, options=None):
        requested_mode = (options or {}).get("grasp_mode", self.grasp_mode_cfg)
        if requested_mode not in ("multi", *GRASP_MODES):
            raise ValueError(f"Invalid grasp_mode: {requested_mode}")
        if self.carry_reference and requested_mode != self.grasp_mode_cfg:
            raise ValueError("carry reference is specific to the configured grasp")
        if self.power_reach:
            first = (options or {}).get("first_hand")
            if self.parallel_power and first is not None:
                raise ValueError("parallel Power acquires either hand first")
            self.power_sequence = PowerSequence(None if self.parallel_power else first or "left")
        if self.pinch_general and requested_mode != "pinch":
            raise ValueError("pinch_general only supports pinch")
        if self.pinch_general:
            self.pose_noise = float((options or {}).get("pose_noise", 1.0))
            if not 0 <= self.pose_noise <= 1:
                raise ValueError("pose_noise must be between zero and one")
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        if requested_mode == "multi":
            self.active_mode = GRASP_MODES[self._episode_counter % 3]
        else:
            self.active_mode = requested_mode
        self._episode_counter += 1

        if not self.init1:
            seeds = self.mode_seeds[self.active_mode]
            raw_prior = seeds[int(self.np_random.integers(0, len(seeds)))].copy()
            mask = MODE_FINGER_MASK[self.active_mode]
            self.current_oakink_prior = np.where(mask > 0.5, raw_prior, STRAIGHT_FINGER_Q).astype(np.float32)

        # Lateral wire randomization along X (perpendicular to wire axis Y)
        offset_range = min(self.wire_x_rand, 0.004) if self.pinch_general else self.wire_x_rand
        self.wire_x_offset = float(self.np_random.uniform(-offset_range, offset_range)) if offset_range > 0 else 0.
        if self.pinch_general:
            q = self.wire_free_qpos_adr
            self.data.qpos[q:q + 3] += self.wire_x_offset * self.cable_rotation[:, 0]
        else:
            self.data.qpos[self.wire_free_qpos_adr] += self.wire_x_offset

        if self.init1:
            self._reset_init1_pose()
        else:
            wl_init, wr_init = MODE_WRIST_INIT[self.active_mode]
            # Open pregrasp on active fingers; non-active fingers locked straight at 0.04 rad
            f_open = np.where(
                mask > 0.5,
                np.clip(self.current_oakink_prior * np.array([0.85, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float32), 0.0, 1.3),
                STRAIGHT_FINGER_Q,
            )
            self.current_ctrl = np.concatenate([wl_init, f_open, wr_init, f_open], axis=0)
            self.current_ctrl = self._enforce_finger_lock(np.clip(self.current_ctrl, self.ctrl_low, self.ctrl_high))
            self.data.ctrl[self.act_ids] = self.current_ctrl
            for _ in range(180):
                mujoco.mj_step(self.model, self.data)
        self.last_action = np.zeros(20, dtype=np.float32)
        self.step_count = 0
        self.compliant_steps = 0
        self.success_steps = 0
        self.grasp_wire_origin = None

        mid_zs = [self.data.xpos[bid][2] for bid in self.wire_mid_ids]
        self.init_wire_z = float(np.mean(mid_zs))
        z = self.data.xpos[self.wire_body_ids, 2]
        self.reset_heights = np.array([np.median(z), z.min()])
        self.strict_anchor = None
        self.hold_ticks = 0

        info = {
            "grasp_mode": self.active_mode,
            "init_wire_z": self.init_wire_z,
            "wire_x_offset": self.wire_x_offset,
        }
        if self.init1:
            info["goal_q_rad"] = self.finger_goals.tolist()
        else:
            info["oakink_prior"] = self.current_oakink_prior.tolist()
        return self.get_privileged_obs(), info

    def _reset_init1_pose(self):
        refs = self.references[self.active_mode]["hands"]
        self.reset_fingers = np.array([refs[s]["initial_fingers_rad"] for s in init1_task.HANDS])
        self.finger_goals = np.array([refs[s]["target_fingers_rad"] for s in init1_task.HANDS])
        if self.pinch_general:
            self.finger_goals[:, :3] = [pinch_geometry.PREGRASP[s]["target"] for s in init1_task.HANDS]
            self.finger_goals[:, 3:] = STRAIGHT_FINGER_Q
            self.reset_fingers = self.finger_goals - np.array([0., 0.005, 0.01, 0., 0., 0.])
        if self.carry_reference:
            for i, side in enumerate(init1_task.HANDS):
                target = self.carry_pose[side]["fingers_rad"]
                self.finger_goals[i, :len(target)] = target
                self.reset_fingers[i, :len(target)] = self.carry_pose[side].get("open_fingers_rad", target)
        # Let the cable settle on its supports with the hands parked.
        parked = np.zeros(20)
        parked[[0, 10]] = 0.145
        parked[[2, 12]] = 0.16
        self.data.qpos[self.act_qpos_adr] = parked
        self.data.ctrl[self.act_ids] = parked
        for _ in range(180):
            mujoco.mj_step(self.model, self.data, nstep=self.physics_splits)
        points = self.data.xpos[self.wire_body_ids]
        if self.pinch_general:
            points = (points - self.cable_origin) @ self.cable_rotation
            yaw = np.deg2rad(self.cable_case.yaw_deg + self.pose_noise * self.np_random.uniform(-2, 2))
            estimate_quat = np.array([np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)])
            estimate_rot = np.empty(9)
            mujoco.mju_quat2Mat(estimate_rot, estimate_quat)
            estimate_rot = estimate_rot.reshape(3, 3)
            sensor_offset = self.pose_noise * self.np_random.uniform(-1, 1, 3) * [0.004, 0.004, 0.003]
        order = np.argsort(points[:, 1])
        wire = points[order]
        pose = np.zeros(20, dtype=np.float32)
        for i, side in enumerate(init1_task.HANDS):
            ref = refs[side]
            y = ref["station_y_m"]
            station = np.array([np.interp(y, wire[:, 1], wire[:, k]) for k in range(3)])
            station_body = self.wire_body_ids[order[np.abs(wire[:, 1] - y).argmin()]]
            setattr(self, f"wire_{side}_id", station_body)
            wrist = self.model.body(f"{side}_wrist_base")
            start = i * 10
            offset, quat = ref["wrist_offset_m"], np.asarray(ref["wrist_quat_wxyz"])
            nominal = self.carry_pose[side] if self.carry_reference else None
            if self.carry_reference:
                offset, quat = nominal["offset"], np.array(nominal["quat"])
            if self.pinch_general:
                nominal = nominal or pinch_geometry.PREGRASP[side]
                geom = self.wire_geom_by_body[station_body]
                station = (self.data.geom_xpos[geom] - self.cable_origin) @ self.cable_rotation
                station = self.cable_origin + estimate_rot @ station + sensor_offset
                offset = estimate_rot @ nominal["offset"]
                combined = np.empty(4)
                mujoco.mju_mulQuat(combined, estimate_quat, np.asarray(nominal["quat"]))
                quat = combined
                pose[start + 3] = nominal["pitch"] + self.pose_noise * self.np_random.uniform(-0.035, 0.035)
                station += self.pose_noise * self.np_random.uniform(-1, 1, 3) * [0.003, 0.003, 0.002]
            self.model.body(f"{side}_wrist_rot").quat = quat
            pose[start : start + 3] = station + offset - wrist.pos
            pose[start + 4 : start + 10] = self.reset_fingers[i]
        pose = np.clip(pose, self.ctrl_low, self.ctrl_high)
        self.reset_fingers = pose.reshape(2, 10)[:, 4:].copy()
        self.data.qpos[self.act_qpos_adr] = pose
        for eq in range(self.model.neq):
            dependent, driver = self.model.eq_obj1id[eq], self.model.eq_obj2id[eq]
            if self.model.eq_type[eq] == mujoco.mjtEq.mjEQ_JOINT and driver >= 0:
                q = self.data.qpos[self.model.jnt_qposadr[driver]]
                value = np.polynomial.polynomial.polyval(q, self.model.eq_data[eq, :5])
                self.data.qpos[self.model.jnt_qposadr[dependent]] = np.clip(value, *self.model.jnt_range[dependent])
                self.data.qvel[self.model.jnt_dofadr[dependent]] = 0
        self.data.qvel[self.act_qvel_adr] = 0
        self.data.qacc_warmstart[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.wrist_vertical = np.array([2, 12])
        self.servo_bias = self.data.qfrc_bias[self.act_qvel_adr] / self.model.actuator_gainprm[self.act_ids, 0]
        self.current_ctrl = self._enforce_finger_lock(pose)
        if self.palm_wrap_task:
            self.palm_wrap = palm_wrap.PalmWrap(self)
            if self.retention_task:
                self.retention = power_retention.Retention(self)
        if self.pinch_general:
            self.pregrasp_ctrl = self.current_ctrl[self.wrist_corrections].copy()
        self.data.ctrl[self.act_ids] = np.clip(self.current_ctrl + self.servo_bias, self.ctrl_low, self.ctrl_high)
        self.current_oakink_prior = self.finger_goals.mean(axis=0).astype(np.float32)
        self.clamp_ticks = 0
        self.preload_ticks = 0
        self.best_carry_hold = self.best_carry_grip = 0
        self.best_carry_lift = 0.
        self.carry_ready = False
        self.carry_retained = False
        self.latched_fingers = None
        self.course = self.courses[self.active_mode]
        self.course.reset()
        self.contact_progress = self.load_balance = self.course_reward = self.contact_cost = 0.0

    def _compute_hand_mode_reward(self, side: str, wpos: np.ndarray, contacts: dict, q_fingers: np.ndarray):
        s = self.sites[side]
        d_palm = float(np.linalg.norm(self.data.site_xpos[s["palm"]] - wpos))
        d_t = float(np.linalg.norm(self.data.site_xpos[s["thumb"]] - wpos))
        d_i = float(np.linalg.norm(self.data.site_xpos[s["index"]] - wpos))
        d_m = float(np.linalg.norm(self.data.site_xpos[s["middle"]] - wpos))
        d_r = float(np.linalg.norm(self.data.site_xpos[s["ring"]] - wpos))
        d_p = float(np.linalg.norm(self.data.site_xpos[s["pinky"]] - wpos))

        hand_contacts = contacts[side]
        c = hand_contacts["fingers"] if self.active_mode == "power" else hand_contacts["tips"]
        n_c = sum(int(v) for v in c.values())
        any_c = any(c[f] for f in MODE_FINGERS[self.active_mode])
        mask = MODE_FINGER_MASK[self.active_mode]

        if self.active_mode == "pinch":
            # Strictly 2-finger opposing pinch: thumb + index
            d_key = 0.5 * (d_t + d_i)
            r_reach = 2.2 * np.exp(-12.0 * d_key)
            r_close = 1.2 * np.exp(-25.0 * float(np.linalg.norm(
                self.data.site_xpos[s["thumb"]] - self.data.site_xpos[s["index"]]
            ))) if d_key < 0.06 else 0.0
            r_contact = (
                1.2 * float(c["thumb"]) + 1.2 * float(c["index"])
                + 2.5 * float(c["thumb"] and c["index"])
            )

        elif self.active_mode == "tripod":
            # Strictly 3-finger opposing pinch: thumb + index + middle
            d_key = (d_t + d_i + d_m) / 3.0
            r_reach = 2.2 * np.exp(-12.0 * d_key)
            r_close = 1.2 * np.exp(-20.0 * 0.5 * (
                float(np.linalg.norm(self.data.site_xpos[s["thumb"]] - self.data.site_xpos[s["index"]]))
                + float(np.linalg.norm(self.data.site_xpos[s["thumb"]] - self.data.site_xpos[s["middle"]]))
            )) if d_key < 0.065 else 0.0
            r_contact = (
                1.0 * float(c["thumb"]) + 1.0 * float(c["index"]) + 1.0 * float(c["middle"])
                + 2.5 * float(c["thumb"] and (c["index"] or c["middle"]))
                + 1.5 * float(c["thumb"] and c["index"] and c["middle"])
            )

        else:  # power (5-finger enveloping fist)
            d_four = 0.25 * (d_i + d_m + d_r + d_p)
            d_key = 0.35 * d_palm + 0.20 * d_t + 0.45 * d_four
            r_reach = 2.2 * np.exp(-10.0 * d_key) + 1.0 * np.exp(-12.0 * d_palm)
            # The least-closed finger limits closure credit, including the thumb.
            closure = float(np.min(np.clip(q_fingers / POWER_MIN_Q, 0.0, 1.0)))
            r_close = 1.6 * closure if d_key < 0.085 else 0.0
            r_contact = 0.8 * n_c + 1.5 * float(hand_contacts["palm"])

        mode_ok = self._hand_mode_compliant(hand_contacts, q_fingers)
        r_contact += 4.0 * float(mode_ok)
        if self.active_mode != "power":
            forbidden = sum(hand_contacts["non_tip"].values()) + int(hand_contacts["palm_any"])
            forbidden += sum(hand_contacts["fingers"][f] for f in FINGERS if f not in MODE_FINGERS[self.active_mode])
            r_contact -= 2.0 * forbidden

        # OakInk prior applied strictly on active fingers for the chosen mode
        active_err = ((q_fingers - self.current_oakink_prior) ** 2) * mask
        r_oakink = -0.20 * float(np.sum(active_err) / max(1.0, float(np.sum(mask))))
        return r_reach + r_close + r_contact + r_oakink, d_key, any_c, n_c, mode_ok

    def _external_load(self):
        support_n = 0.0
        force = np.zeros(6)
        for i, con in enumerate(self.data.contact):
            g1, g2 = con.geom1, con.geom2
            if ((g1 in self.wire_geom_ids and g2 in self.external_geoms)
                    or (g2 in self.wire_geom_ids and g1 in self.external_geoms)):
                mujoco.mj_contactForce(self.model, self.data, i, force)
                support_n += np.linalg.norm(force[:3]) if self.init1 else max(0.0, force[0])
        return float(support_n)

    def _measure_retention(self):
        geom = self.retention
        clear = geom.contact_geometry(self.data)
        geom.on_support |= geom.support_between_checks
        q = self.data.qpos[self.act_qpos_adr].reshape(2, 10)[:, 4:]
        geom.enclosed = [clear[h] and geom.contains(self, h, q[h]) for h in range(2)]
        # Geometric containment is checked afresh each tick, so a cable is free to slide inside a fist.
        self.power_sequence.measure(geom.enclosed, None, True)
        both = all(self.power_sequence.held)
        self.clamp_ticks = self.clamp_ticks + 1 if both else 0
        self.preload_ticks = self.clamp_ticks
        self.carry_ready = both
        self.carry_retained = both and not geom.on_support and geom.peak_penetration <= power_retention.PENETRATION_LIMIT
        self.hold_ticks = self.hold_ticks + 1 if self.carry_retained else 0
        z = self.data.xpos[self.wire_body_ids, 2]
        lift = float(np.min(np.array([np.median(z), z.min()]) - self.reset_heights))
        self.best_carry_hold = max(self.best_carry_hold, self.hold_ticks)
        self.best_carry_grip = max(self.best_carry_grip, self.clamp_ticks)
        if both:
            self.best_carry_lift = max(self.best_carry_lift, lift)
        self.contact_progress += sum(geom.enclosed) * .5 / self.substeps
        self.course_reward += self.course.measure((any(geom.enclosed), both, self.carry_retained,
                                                    self.hold_ticks >= 480, self.carry_retained))
        return lift, 0., self._external_load()

    def _strict_measure(self):
        """Check continuous hold every physics step, using fixed wire stations in the palm frames."""
        if self.retention_task:
            return self._measure_retention()
        contacts = self._detect_grasp_contacts()
        local = []
        bilateral = True
        grip = [self._init1_grip(contacts[s]) for s in init1_task.HANDS] if self.init1 else None
        for side, wire, offset in (("left", self.wire_left_id, 4), ("right", self.wire_right_id, 14)):
            q = self.data.qpos[self.act_qpos_adr[offset:offset + 6]]
            if not self.init1:
                bilateral &= self._hand_mode_compliant(contacts[side], q)
            palm = self.model.body(f"{side}_base_link").id
            local.append(self.data.xmat[palm].reshape(3, 3).T @ (self.data.xpos[wire] - self.data.xpos[palm]))
        if self.init1:
            normal = [contacts[s]["normal_force_n"] for s in init1_task.HANDS]
            foreign = sum(contacts[s]["foreign_load"] for s in init1_task.HANDS)
            safe = foreign <= 0.05 and max(normal) < 40
            bilateral = safe and all(row[0] for row in grip)
            self.clamp_ticks = self.clamp_ticks + 1 if bilateral else 0
            if self.carry_reference:
                loaded = bilateral
                if self.active_mode == "pinch":
                    # Scale 11-3's acquisition forces to this cable's actual weight.
                    scale = self.wire_weight / 1.1772
                    loaded = bilateral and all(
                        sum(row["pad_loads"].values()) >= 2.0 * scale
                        and min(row["pad_loads"].values()) >= 0.5 * scale for row in contacts.values()
                    )
                if self.power_reach:
                    valid = [g[0] and contacts[s]["foreign_load"] <= .05 and normal[i] < 40
                             for i, (s, g) in enumerate(zip(init1_task.HANDS, grip))]
                    sequence_safe = safe
                    if self.palm_wrap_task:
                        fingers = self.data.qpos[self.act_qpos_adr].reshape(2, 10)[:, 4:]
                        valid = [self.palm_wrap.entered[h] and palm_wrap.loaded_wrap(contacts[s], fingers[h])
                                 for h, s in enumerate(init1_task.HANDS)]
                        sequence_safe = sum(contacts[s]["wrap_foreign"] for s in init1_task.HANDS) <= .05
                    self.power_sequence.measure(valid, local, sequence_safe)
                    loaded = all(self.power_sequence.held) and (self.palm_wrap_task or bilateral)
                    if not loaded:
                        self.carry_ready = self.carry_retained = False
                self.preload_ticks = self.preload_ticks + 1 if loaded else 0
                if self.preload_ticks >= init1_task.DWELL_TICKS:
                    self.carry_ready = True
            elif not bilateral:
                self.latched_fingers = None
            elif self.clamp_ticks == init1_task.DWELL_TICKS:
                self.latched_fingers = self.data.qpos[self.act_qpos_adr].reshape(2, 10)[:, 4:].copy()
            self.contact_progress += (grip[0][2] + grip[1][2]) * 0.5 / self.substeps
            totals = [sum(contacts[s]["pad_loads"].values()) for s in init1_task.HANDS]
            bilateral_balance = 1 - abs(totals[0] - totals[1]) / max(sum(totals), 1e-12)
            self.load_balance += min(grip[0][3], grip[1][3]) * bilateral_balance / self.substeps
            self.contact_cost += (min(foreign / 0.05, 2) + np.clip((max(normal) - 15) / 25, 0, 1)) / self.substeps
        local = np.asarray(local)
        if not bilateral:
            self.strict_anchor = None
        elif self.strict_anchor is None:
            self.strict_anchor = local.copy()
        slip = float(np.linalg.norm(local - self.strict_anchor, axis=1).max()) if bilateral else 0.0
        support_n = self._external_load()
        z = self.data.xpos[self.wire_body_ids, 2]
        lift = float(np.min(np.array([np.median(z), z.min()]) - self.reset_heights))
        if self.carry_reference and self.carry_ready and (bilateral or self.palm_wrap_task) and (self.pinch_general or lift >= .003):
            self.carry_retained = True
        support_limit = init1_task.SUPPORT_LIMIT if self.init1 else MIN_CONTACT_FORCE
        free = bilateral and support_n <= support_limit and slip <= init1_task.SLIP_LIMIT
        eligible = free and lift >= init1_task.LIFT_TARGET and (not self.carry_reference or self.carry_retained)
        self.hold_ticks = self.hold_ticks + 1 if eligible else 0
        if self.carry_reference:
            self.best_carry_hold = max(self.best_carry_hold, self.hold_ticks)
            self.best_carry_grip = max(self.best_carry_grip, self.clamp_ticks)
            if bilateral:
                self.best_carry_lift = max(self.best_carry_lift, lift)
        if self.init1:
            self.course_reward += self.course.measure(
                (safe and all(row[1] for row in grip), bilateral, free and lift >= 0.005,
                 free and lift >= 0.015, eligible)
            )
        return lift, slip, support_n

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32)
        if self.init1:
            if action.shape != self.action_space.shape or not np.isfinite(action).all():
                raise ValueError("init1 requires a finite 24D action")
            action = action[init1_task.MUJOCO_FROM_INIT1]
        action = np.clip(action, -1.0, 1.0)
        # Apply action mask on non-participating fingers so Pinch/Tripod remain physically pure
        mask = MODE_FINGER_MASK[self.active_mode]
        masked_act = action.copy()
        masked_act[4:10] *= mask
        masked_act[14:20] *= mask
        if self.pinch_general:
            if self.latched_fingers is not None:
                masked_act[self.wrist_corrections] = 0
            # Bound world-XYZ command speed to 0.05 m/s per wrist.
            for start in (0, 10):
                translation = masked_act[start:start + 3]
                translation /= max(1., np.linalg.norm(translation))
        elif self.power_reach:
            masked_act[[3, 13]] = 0
            self.power_sequence.mask(masked_act, self.carry_ready)
            if self.palm_wrap_task:
                self.palm_wrap.constrain(self, masked_act)
        elif self.task_profile != "legacy":
            masked_act[[0, 1, 3, 10, 11, 13]] = 0

        if self.joint_training and self.active_mode == "tripod":
            if not self.carry_ready:
                masked_act[self.wrist_vertical] = 0
            else:
                masked_act[self.wrist_vertical] = max(0., masked_act[self.wrist_vertical].mean())
        increments = masked_act * self.action_scale
        if self.init1:
            fingers = self.current_ctrl.reshape(2, 10)[:, 4:]
            if self.carry_reference and (self.carry_retained or self.power_reach and self.carry_ready):
                # Retain the commanded finger, wrist XY and orientation targets.
                increments.reshape(2, 10)[:, [0, 1, 3, 4, 5, 6, 7, 8, 9]] = 0
                dz = max(0., increments[self.wrist_vertical].mean())
                room = (self.ctrl_high - self.servo_bias - self.current_ctrl)[self.wrist_vertical]
                increments[self.wrist_vertical] = min(dz, max(0., room.min()))
            elif self.latched_fingers is None and not self.carry_reference:
                # Let the policy offset the measured near-wire reference during closure.
                step = self.action_scale[4:10]
                target = np.clip((self.finger_goals - fingers) / step, -1, 1)
                increments.reshape(2, 10)[:, 4:] += 0.25 * target * (1 - np.abs(masked_act.reshape(2, 10)[:, 4:])) * step
            elif self.latched_fingers is not None:
                increment = np.clip(increments[self.wrist_vertical].mean(), 0, None)
                room = (self.ctrl_high - self.servo_bias - self.current_ctrl)[self.wrist_vertical]
                increments[self.wrist_vertical] = min(increment, max(0., room.min()))
                if self.hold_ticks:
                    increments[self.wrist_vertical] = 0
                increments.reshape(2, 10)[:, 4:] = (
                    np.clip(fingers + increments.reshape(2, 10)[:, 4:],
                            self.latched_fingers - 0.04, self.latched_fingers + 0.04) - fingers
                )
            self.contact_progress = self.load_balance = self.course_reward = self.contact_cost = 0.0
        self.current_ctrl = np.clip(self.current_ctrl + increments, self.ctrl_low, self.ctrl_high)
        if self.pinch_general:
            limit = np.array([0.035, 0.025, 0.14] * 2)
            self.current_ctrl[self.wrist_corrections] = np.clip(
                self.current_ctrl[self.wrist_corrections], self.pregrasp_ctrl - limit, self.pregrasp_ctrl + limit,
            )
        self.current_ctrl = self._enforce_finger_lock(self.current_ctrl)
        control = self.current_ctrl + self.servo_bias if self.init1 else self.current_ctrl
        self.data.ctrl[self.act_ids] = np.clip(control, self.ctrl_low, self.ctrl_high)

        strict = self.task_profile != "legacy"
        reached = False
        for _ in range(self.substeps):
            if self.retention_task:
                self.retention.support_between_checks = False
            for split in range(self.physics_splits):
                mujoco.mj_step(self.model, self.data)
                if self.retention_task and split + 1 < self.physics_splits:
                    self.retention.contact_geometry(self.data)
                    self.retention.support_between_checks |= self.retention.on_support
            if strict:
                strict_lift, strict_slip, support_n = self._strict_measure()
                reached |= self.hold_ticks >= init1_task.HOLD_TICKS

        self.step_count += 1
        self.last_action = masked_act.copy()

        wl = self.data.xpos[self.wire_left_id]
        wr = self.data.xpos[self.wire_right_id]
        contacts = self._detect_grasp_contacts()

        q_fl = self.data.qpos[self.act_qpos_adr[4:10]].astype(np.float32)
        q_fr = self.data.qpos[self.act_qpos_adr[14:20]].astype(np.float32)

        r_l, d_l, lc, nl, l_ok = self._compute_hand_mode_reward("left", wl, contacts, q_fl)
        r_r, d_r, rc, nr, r_ok = self._compute_hand_mode_reward("right", wr, contacts, q_fr)

        mode_compliant = bool(l_ok and r_ok)
        wire_local = []
        for side, target in (("left", wl), ("right", wr)):
            bid = self.model.body(f"{side}_base_link").id
            wire_local.append(self.data.xmat[bid].reshape(3, 3).T @ (target - self.data.xpos[bid]))
        wire_local = np.array(wire_local)
        if self.grasp_wire_origin is None:
            self.grasp_wire_origin = wire_local.copy()
        slip_m = float(np.max(np.linalg.norm(wire_local - self.grasp_wire_origin, axis=1)))
        if mode_compliant and slip_m <= 0.01:
            self.compliant_steps += 1
        else:
            self.compliant_steps = 0
            self.grasp_wire_origin = wire_local.copy()
        r_dual = 1.5 * float(mode_compliant)

        mid_zs = np.array([self.data.xpos[bid][2] for bid in self.wire_mid_ids])
        z_mid = float(mid_zs.mean())
        z_sag = float(mid_zs.max() - mid_zs.min())
        lift_gain = max(0.0, z_mid - self.init_wire_z)
        lift_denom = max(0.02, self.target_z - self.init_wire_z)
        lift_frac = float(np.clip(lift_gain / lift_denom, 0.0, 1.25))

        engaged = float(mode_compliant)
        r_lift = engaged * (14.0 * lift_frac)
        r_straight = engaged * lift_frac * (2.5 * float(np.exp(-25.0 * z_sag)))

        supported = False
        force = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            other = contact.geom2 if contact.geom1 in self.wire_geom_ids else contact.geom1
            if other in self.support_geom_ids and (contact.geom1 in self.wire_geom_ids or contact.geom2 in self.wire_geom_ids):
                mujoco.mj_contactForce(self.model, self.data, index, force)
                supported |= force[0] > MIN_CONTACT_FORCE
        held_free = mode_compliant and slip_m <= 0.01 and lift_gain >= 0.02 and not supported
        self.success_steps = self.success_steps + 1 if held_free else 0
        control_dt = float(self.model.opt.timestep * self.substeps * self.physics_splits)
        r_hold = 4.0 * min(self.success_steps * control_dt / GRASP_HOLD_SECONDS, 1.0)
        if strict:
            r_lift = 14.0 * float(mode_compliant and support_n <= MIN_CONTACT_FORCE) * np.clip(strict_lift / 0.03, 0, 1)
            r_hold = 4.0 * min(self.hold_ticks / 2400, 1.0)

        r_smooth = -0.02 * float(np.mean(masked_act ** 2))
        reward = float(r_l + r_r + r_dual + r_lift + r_straight + r_hold + r_smooth)

        terminated = False
        truncated = self.step_count >= self.max_steps

        info = {
            "grasp_mode": self.active_mode,
            "left_contact": lc,
            "right_contact": rc,
            "left_n_fingers": nl,
            "right_n_fingers": nr,
            "left_mode_compliant": l_ok,
            "right_mode_compliant": r_ok,
            "mode_compliant": mode_compliant,
            "stable_grasp": self.compliant_steps * control_dt >= GRASP_HOLD_SECONDS,
            "success": self.success_steps * control_dt >= GRASP_HOLD_SECONDS,
            "hold_seconds": self.compliant_steps * control_dt,
            "unsupported_hold_seconds": self.success_steps * control_dt,
            "slip_mm": slip_m * 1000.0,
            "wire_on_supports": bool(supported),
            "left_normal_force_n": contacts["left"]["normal_force_n"],
            "right_normal_force_n": contacts["right"]["normal_force_n"],
            "left_wire_force_n": contacts["left"]["wire_force_n"].tolist(),
            "right_wire_force_n": contacts["right"]["wire_force_n"].tolist(),
            "left_tip_fingers": [f for f in FINGERS if contacts["left"]["tips"][f]],
            "right_tip_fingers": [f for f in FINGERS if contacts["right"]["tips"][f]],
            "left_palm_contact": contacts["left"]["palm"],
            "right_palm_contact": contacts["right"]["palm"],
            "ring_pinky_mean_rad": float(0.25 * (q_fl[4] + q_fl[5] + q_fr[4] + q_fr[5])),
            "lift_cm": float(lift_gain * 100.0),
            "z_mid_cm": float(z_mid * 100.0),
            "sag_cm": float(z_sag * 100.0),
        }
        if strict:
            terminated = bool(reached)
            truncated = truncated and not terminated
            info.update(success=terminated, lift_cm=100 * strict_lift, slip_mm=1000 * strict_slip,
                        slip_valid=self.strict_anchor is not None, support_load_n=support_n,
                        wire_on_supports=support_n > MIN_CONTACT_FORCE, unsupported_hold_seconds=self.hold_ticks / 480)
        if self.init1:
            balanced = self.load_balance
            level = self.course.level
            lift_progress = 0.0
            if self.clamp_ticks > 0 and strict_slip <= init1_task.SLIP_LIMIT:
                height = np.clip(strict_lift / init1_task.LIFT_TARGET, 0, 1)
                if support_n <= init1_task.SUPPORT_LIMIT:
                    lift_progress = 0.5 + 0.5 * height
                else:
                    upward = sum(contacts[side]["wire_force_n"][2] for side in init1_task.HANDS)
                    load_transfer = min(upward / self.wire_weight, 1 - support_n / self.wire_weight)
                    lift_progress = 0.5 * np.clip(load_transfer, 0, 1)
            approach = 2 * (self._horizontal_approach() if self.pinch_general else np.exp(-12 * (d_l + d_r) * 0.5))
            progress = approach + 2 * self.contact_progress + balanced + 4 * lift_progress + 4 * self.hold_ticks / init1_task.HOLD_TICKS
            if self.retention_task:
                progress = approach + 2 * self.contact_progress + 2 * self.carry_retained + 4 * self.hold_ticks / init1_task.HOLD_TICKS
            if self.power_reach:
                # Only newly achieved per-episode progress earns this shaping reward.
                progress += sum(min(n / init1_task.DWELL_TICKS, 1.) for n in self.power_sequence.dwell)
            if self.palm_wrap_task:
                progress += sum(self.palm_wrap.entered)
            reward = float(max(0., progress - self.course.peak) + self.course_reward
                           - (0.1 + self.contact_cost) / 60 + r_smooth)
            self.course.peak = max(self.course.peak, progress)
            info.update(
                left_contact=self._init1_grip(contacts["left"])[1], right_contact=self._init1_grip(contacts["right"])[1],
                mode_compliant=self.clamp_ticks > 0,
                wire_on_supports=support_n > init1_task.SUPPORT_LIMIT, grip_balance=balanced, course_level=level + 1,
                course_ticks=self.course.ticks, course_reward=self.course_reward, clamp_ticks=self.clamp_ticks,
                left_pad_loads_n=contacts["left"]["pad_loads"], right_pad_loads_n=contacts["right"]["pad_loads"],
            )
            if self.power_reach:
                if self.palm_wrap_task:
                    info["palm_entered"] = dict(zip(init1_task.HANDS, self.palm_wrap.entered))
                    info["palm_wrap_events"] = self.palm_wrap.events.copy()
                info["power_held"] = dict(zip(init1_task.HANDS, self.power_sequence.held))
                searching = [side for h, side in enumerate(init1_task.HANDS) if self.power_sequence.can_move(h)]
                if self.parallel_power:
                    info["power_searching"] = searching
                    info["first_held"] = self.power_sequence.first_held
                else:
                    active = self.power_sequence.searching()
                    info["power_searching"] = None if active is None else init1_task.HANDS[active]
            if self.carry_reference:
                info.update(carry_ready=self.carry_ready, carry_retained=self.carry_retained,
                            preload_ticks=self.preload_ticks,
                            foreign_load_n=sum(row["foreign_load"] for row in contacts.values()))
            if self.retention_task:
                info.update(wire_on_supports=self.retention.on_support, power_enclosed=dict(zip(init1_task.HANDS, self.retention.enclosed)),
                            penetration_mm=1000*self.retention.depth, peak_penetration_mm=1000*self.retention.peak_penetration,
                            left_mode_compliant=self.retention.enclosed[0], right_mode_compliant=self.retention.enclosed[1],
                            stable_grasp=all(self.power_sequence.held), hold_seconds=self.hold_ticks/480)
            if self.pinch_general:
                for side in init1_task.HANDS:
                    clean, score, height, axial = contacts[side]["clean_geometry"]
                    info[f"{side}_clean_pinch"] = bool(clean and self._init1_grip(contacts[side])[0])
                    info[f"{side}_pinch_geometry"] = dict(score=score, height_error_mm=height * 1000,
                                                           axial_error_mm=axial * 1000)
                info["cable_case"] = self.cable_case.name
        obs = self.get_privileged_obs()
        if self.init1 and (terminated or truncated):
            self.course.finish(terminated)
        return obs, reward, terminated, truncated, info

    def close(self):
        if self._stereo_renderer is not None:
            self._stereo_renderer.close()
            self._stereo_renderer = None
        if self._overview_renderer is not None:
            self._overview_renderer.close()
            self._overview_renderer = None
