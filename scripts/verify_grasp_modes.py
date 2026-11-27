#!/usr/bin/env python3
"""Regression checks for fingertip precision grasps and five-finger power grasps."""

import copy
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from wire_pipeline.env import DualDH116WireEnv, FINGERS, MODE_FINGERS, POWER_MIN_Q, GRASP_HOLD_SECONDS
from wire_pipeline.scene_builder import FINGERTIP_REGIONS, build_task_xml


def valid_contacts(mode):
    required = MODE_FINGERS[mode]
    return {
        "fingers": {f: f in required for f in FINGERS},
        "tips": {f: f in required for f in FINGERS},
        "non_tip": dict.fromkeys(FINGERS, False),
        "tip_normals": {f: np.array([1.0 if f == "thumb" else -1.0, 0, 0]) for f in FINGERS},
        "palm": mode == "power",
        "palm_any": mode == "power",
    }


class GraspRequirementsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = DualDH116WireEnv(wire_x_rand=0)
        cls.env.reset(seed=0)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_precision_accepts_required_opposing_fingertips(self):
        for mode in ("pinch", "tripod"):
            with self.subTest(mode=mode):
                self.env.active_mode = mode
                self.assertTrue(self.env._hand_mode_compliant(valid_contacts(mode), np.full(6, 0.04)))

    def test_precision_rejects_shaft_palm_and_unused_fingers(self):
        for mode in ("pinch", "tripod"):
            self.env.active_mode = mode
            for invalid in ("shaft", "palm", "unused", "missing_tip", "bent_unused"):
                with self.subTest(mode=mode, invalid=invalid):
                    c = valid_contacts(mode)
                    q = np.full(6, 0.04)
                    if invalid == "shaft":
                        c["non_tip"]["index"] = True
                    elif invalid == "palm":
                        c["palm_any"] = True
                    elif invalid == "unused":
                        c["fingers"]["ring"] = True
                    elif invalid == "missing_tip":
                        c["tips"][MODE_FINGERS[mode][-1]] = False
                    else:
                        q[-1] = 0.5
                    self.assertFalse(self.env._hand_mode_compliant(c, q))

    def test_precision_rejects_contacts_from_same_side(self):
        self.env.active_mode = "tripod"
        c = valid_contacts("tripod")
        c["tip_normals"] = {f: np.array([1.0, 0, 0]) for f in FINGERS}
        self.assertFalse(self.env._hand_mode_compliant(c, np.full(6, 0.04)))

    def test_power_requires_every_finger_palm_and_closure(self):
        self.env.active_mode = "power"
        c = valid_contacts("power")
        q = POWER_MIN_Q + 0.05
        self.assertTrue(self.env._hand_mode_compliant(c, q))
        for finger in FINGERS:
            incomplete = copy.deepcopy(c)
            incomplete["fingers"][finger] = False
            self.assertFalse(self.env._hand_mode_compliant(incomplete, q))
        for joint in range(6):
            opened = q.copy()
            opened[joint] = 0.04
            self.assertFalse(self.env._hand_mode_compliant(c, opened))
        c["palm"] = False
        self.assertFalse(self.env._hand_mode_compliant(c, q))

    def test_fingertip_regions_follow_both_manufacturer_frames(self):
        for side in ("left", "right"):
            for finger in FINGERS:
                with self.subTest(side=side, finger=finger):
                    key = f"thumb_{side}" if finger == "thumb" else finger
                    link, position, axis, direction, cutoff, _ = FINGERTIP_REGIONS[key]
                    gid = self.env.model.geom(f"{side}_{link}").id
                    bid = self.env.model.geom_bodyid[gid]
                    rotation = self.env.data.xmat[bid].reshape(3, 3)
                    world = self.env.data.xpos[bid] + rotation @ position
                    self.assertEqual(self.env._contact_region(gid, world), "tip")
                    shell_links = {"thumb": "finger13_link", "index": "finger22_link",
                                   "middle": "finger32_link", "ring": "finger42_link", "pinky": "finger52_link"}
                    shell_gid = self.env.model.geom(f"{side}_{shell_links[finger]}").id
                    self.assertEqual(self.env._contact_region(shell_gid, world), "tip")
                    shaft = np.array(position)
                    shaft[axis] = direction * (cutoff - 0.008)
                    world = self.env.data.xpos[bid] + rotation @ shaft
                    self.assertEqual(self.env._contact_region(gid, world), "other")
                    self.assertEqual(self.env._contact_region(shell_gid, world), "other")

    def test_unloaded_contacts_and_contact_order(self):
        env = self.env
        real_data = env.data
        gid = env.model.geom("left_finger23_link").id
        wire_gid = next(iter(env.wire_geom_ids))
        bid = env.model.geom_bodyid[gid]
        world = real_data.xpos[bid] + real_data.xmat[bid].reshape(3, 3) @ FINGERTIP_REGIONS["index"][1]
        con = SimpleNamespace(geom1=gid, geom2=wire_gid, pos=world, frame=np.eye(3).ravel())
        env.data = SimpleNamespace(ncon=1, contact=[con], xpos=real_data.xpos, xmat=real_data.xmat)
        try:
            for normal_force, expected in ((0.0, False), (1.0, True)):
                def set_force(model, data, index, force):
                    force[:] = 0
                    force[0] = normal_force
                with patch.object(mujoco, "mj_contactForce", side_effect=set_force):
                    result = env._detect_grasp_contacts()["left"]
                    self.assertEqual(result["tips"]["index"], expected)
                    con.geom1, con.geom2 = wire_gid, gid
                    con.frame = -np.eye(3).ravel()
                    reverse = env._detect_grasp_contacts()["left"]
                    np.testing.assert_allclose(result["tip_normals"]["index"], reverse["tip_normals"]["index"])
                    con.geom1, con.geom2 = gid, wire_gid
                    con.frame = np.eye(3).ravel()
        finally:
            env.data = real_data

    def test_one_hand_cannot_pass_and_hold_resets(self):
        env = self.env
        env.reset(seed=1, options={"grasp_mode": "pinch"})
        reward = (1.0, 0.01, True, 2)
        with patch.object(env, "_compute_hand_mode_reward", side_effect=[(*reward, True), (*reward, False)]):
            _, _, _, _, info = env.step(np.zeros(20))
        self.assertFalse(info["mode_compliant"])
        with patch.object(env, "_compute_hand_mode_reward", return_value=(*reward, True)):
            for _ in range(round(GRASP_HOLD_SECONDS / (env.model.opt.timestep * env.substeps))):
                _, _, _, _, info = env.step(np.zeros(20))
        self.assertTrue(info["stable_grasp"])
        env.reset(seed=1)
        self.assertEqual(env.compliant_steps, 0)

    def test_live_rollouts_shapes_and_inactive_controls(self):
        env = self.env
        for mode in MODE_FINGERS:
            obs, _ = env.reset(seed=3, options={"grasp_mode": mode})
            self.assertEqual(obs.shape, (139,))
            self.assertEqual(env.get_proprio().shape, (43,))
            for step in range(env.max_steps):
                obs, reward, _, truncated, info = env.step(np.full(20, 1.0 if step % 2 else -1.0))
                self.assertTrue(np.all(np.isfinite(obs)))
                self.assertTrue(np.isfinite(reward))
                self.assertGreaterEqual(info['left_normal_force_n'], 0.0)
                self.assertGreaterEqual(info['right_normal_force_n'], 0.0)
                if info['success']:
                    self.assertFalse(info['wire_on_supports'])
                    self.assertGreaterEqual(info['unsupported_hold_seconds'], 1.0)
                    self.assertGreaterEqual(info['lift_cm'], 2.0)
                self.assertEqual(info["mode_compliant"], info["left_mode_compliant"] and info["right_mode_compliant"])
                if mode != "power":
                    inactive_start = 7 if mode == "pinch" else 8
                    for start in (0, 10):
                        np.testing.assert_allclose(env.current_ctrl[start + inactive_start:start + 10], 0.04)
            self.assertTrue(truncated)

    def test_old_and_new_scenes_enable_palm_wire_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            scene = build_task_xml(pathlib.Path(directory) / "grasp.xml")
            generated = mujoco.MjModel.from_xml_path(str(scene))
            for model in (self.env.model, generated):
                for side in ("left", "right"):
                    palm = model.geom(f"{side}_base_link").id
                    palm_body = model.geom_bodyid[palm]
                    wire = next(iter(self.env.wire_geom_ids))
                    self.assertTrue(model.geom_contype[palm] & model.geom_conaffinity[wire])
                    self.assertGreater(model.body_bvhnum[palm_body], 0)
                    self.assertTrue(model.body_contype[palm_body] & model.body_conaffinity[model.geom_bodyid[wire]])
                    tip = model.geom(f"{side}_finger23_link").id
                    self.assertFalse(model.geom_contype[palm] & model.geom_conaffinity[tip])

    def test_physical_palm_wire_contact(self):
        env = self.env
        for side in ("left", "right"):
            with self.subTest(side=side):
                env.reset(seed=0, options={"grasp_mode": "power"})
                bid = env.model.body(f"{side}_base_link").id
                palm = env.data.xpos[bid] + env.data.xmat[bid].reshape(3, 3) @ np.array([0, -0.015, 0.088])
                wire_center = env.data.xpos[env.model.body("B_10").id].copy()
                env.data.qpos[env.wire_free_qpos_adr:env.wire_free_qpos_adr + 3] += palm - wire_center
                mujoco.mj_forward(env.model, env.data)
                self.assertTrue(env._detect_grasp_contacts()[side]["palm"])

    def test_invalid_reset_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            self.env.reset(options={"grasp_mode": "invalid"})


class SuperMimicMuJoCoTests(unittest.TestCase):
    def test_clean_pinch_distinguishes_geometric_failures(self):
        from wire_pipeline.pinch_geometry import clean_pinch, contact_sample

        def sample(x, y=0., z=0., load=1.):
            point = np.array([x, y, z])
            normal = np.array([-np.sign(x), 0., 0.])
            return contact_sample(point, normal, load, np.zeros(3), np.array([0., 1., 0.]), 0.0125, 0.2)

        thumb, index = sample(0.005), sample(-0.005)
        self.assertTrue(clean_pinch([thumb], [index], 0.005)[0])
        self.assertFalse(clean_pinch([thumb], [sample(-0.005, z=0.002)], 0.005)[0])
        self.assertFalse(clean_pinch([thumb], [sample(-0.005, y=0.003)], 0.005)[0])
        self.assertFalse(clean_pinch([thumb], [sample(0.005)], 0.005)[0])
        self.assertFalse(clean_pinch([thumb], [index, sample(-0.005, z=0.003, load=0.5)], 0.005)[0])
        tilted = index.copy()
        tilted[4] = 0.6
        self.assertFalse(clean_pinch([thumb], [tilted], 0.005)[0])

    def test_general_pinch_uses_disjoint_physics_and_wrist_corrections(self):
        from wire_pipeline.pinch_geometry import TRAIN_CASES, HELD_OUT_CASES
        from wire_pipeline.supermimic import Teacher, mode_mask, world_state

        self.assertFalse(set(TRAIN_CASES) & set(HELD_OUT_CASES))
        case = HELD_OUT_CASES[1]
        env = DualDH116WireEnv(task_profile="pinch_general", cable_case=case)
        self.addCleanup(env.close)
        obs, info = env.reset(seed=3)
        self.assertEqual(int(mode_mask("pinch", "pinch_general").sum()), 14)
        geom = min(env.wire_geom_ids)
        self.assertAlmostEqual(env.model.geom_size[geom, 0], case.radius_mm / 1000)
        self.assertAlmostEqual(env.model.geom_friction[geom, 0], case.friction)
        first = world_state(env, obs, info)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_allclose(first[-3:], case.context)
        teacher = Teacher(len(obs), "pinch_general")
        import torch
        action = torch.ones(24)
        corrected = teacher.constrain_action(action, torch.as_tensor(obs))
        self.assertAlmostEqual(float(corrected[12:15].norm()), 1, places=6)
        latched = obs.copy()
        latched[-30] = 1.
        constrained = teacher.constrain_action(action, torch.as_tensor(latched))
        self.assertEqual(float(constrained[[12, 13, 15, 16, 18, 21]].abs().sum()), 0.)
        before = env.current_ctrl.copy()
        _, _, _, _, info = env.step(corrected.numpy())
        self.assertGreater(float(env.current_ctrl[0]), float(before[0]))
        self.assertGreater(float(env.current_ctrl[3]), float(before[3]))
        self.assertIn("left_clean_pinch", info)
        self.assertFalse(info["success"])

    def test_init1_action_order_and_reset(self):
        from wire_pipeline import init1_task
        from wire_pipeline.supermimic import mode_mask, world_state

        env = DualDH116WireEnv(task_profile="init1", wire_x_rand=0)
        self.addCleanup(env.close)
        for mode, dims in (("pinch", 8), ("tripod", 10), ("power", 14)):
            with self.subTest(grasp=mode):
                obs, info = env.reset(seed=3, options={"grasp_mode": mode})
                before = env.current_ctrl.copy()
                left, right = [env.data.xpos[env.model.body(f"{s}_wrist_base").id] for s in init1_task.HANDS]
                self.assertLess(left[1], 0)
                self.assertGreater(right[1], 0)
                mask = mode_mask(mode, "init1")
                self.assertEqual(mask.sum(), dims)
                self.assertEqual(list(np.flatnonzero(mask[12:]) + 12), [14, 17])
                mapped = mask[init1_task.MUJOCO_FROM_INIT1]
                state = world_state(env, obs, info)
                obs, reward, _, _, info = env.step(np.ones(24))
                np.testing.assert_array_equal(env.last_action, mapped)
                np.testing.assert_array_equal(env.current_ctrl[mapped == 0], before[mapped == 0])
                self.assertEqual(world_state(env, obs, info).shape, state.shape)
                self.assertTrue(np.isfinite(reward))
                self.assertFalse(info["success"])
        with self.assertRaises(ValueError):
            env.step(np.zeros(20))

    def test_init1_course_requires_consecutive_phys_steps_and_episodes(self):
        from wire_pipeline.init1_task import GraspCourse

        course = GraspCourse()
        for _ in range(3):
            course.reset()
            for _ in range(7):
                self.assertEqual(course.measure((True, False, False, False, False)), 0)
            self.assertEqual(course.measure((False,) * 5), 0)
            for _ in range(7):
                self.assertEqual(course.measure((True, False, False, False, False)), 0)
            self.assertEqual(course.measure((True, False, False, False, False)), 1)
            self.assertEqual(course.measure((True, False, False, False, False)), 0)
            course.finish(False)
        self.assertEqual(course.level, 1)

    def test_profile_masks_and_measurements(self):
        from wire_pipeline.supermimic import mode_mask, world_state
        env = DualDH116WireEnv(task_profile="grasp_lift")
        self.addCleanup(env.close)
        self.assertEqual(env.max_steps, 600)
        self.assertAlmostEqual(env.substeps * env.model.opt.timestep, 1 / 60)
        for mode, dimensions in (("pinch", 8), ("tripod", 10), ("power", 14)):
            obs, info = env.reset(seed=3, options={"grasp_mode": mode})
            before = env.current_ctrl.copy()
            state = world_state(env, obs, info)
            mask = mode_mask(mode)
            self.assertEqual(mask.sum(), dimensions)
            obs, _, _, _, info = env.step(np.ones(20, dtype=np.float32))
            np.testing.assert_array_equal(env.last_action, mask)
            np.testing.assert_array_equal(env.current_ctrl[mask == 0], before[mask == 0])
            nxt = world_state(env, obs, info)
            self.assertEqual(state.shape, nxt.shape)
            self.assertTrue(np.isfinite(nxt).all())
            self.assertGreaterEqual(info["support_load_n"], 0)
            self.assertFalse(info["success"])

    def test_unsupported_hold_loses_credit_on_supported_reset_scene(self):
        env = DualDH116WireEnv(task_profile="grasp_lift")
        self.addCleanup(env.close)
        env.reset(seed=3, options={"grasp_mode": "pinch"})
        env.hold_ticks = 2399
        _, _, term, _, info = env.step(np.zeros(20, dtype=np.float32))
        self.assertFalse(term)
        self.assertFalse(info["success"])
        self.assertEqual(env.hold_ticks, 0)
        self.assertEqual(info["unsupported_hold_seconds"], 0)


class PowerSequenceTests(unittest.TestCase):
    def test_both_orders_hold_explore_lift_and_recover(self):
        from wire_pipeline import init1_task
        from wire_pipeline.power_acquisition import PowerSequence

        for first, side in enumerate(init1_task.HANDS):
            other = 1 - first
            seq = PowerSequence(side)
            local = np.zeros((2, 3))
            for _ in range(init1_task.DWELL_TICKS):
                seq.measure([True, True], local, True)
            self.assertTrue(seq.held[first])
            self.assertTrue(seq.can_move(other))
            cmd = np.ones(20)
            seq.mask(cmd, ready=False)
            np.testing.assert_array_equal(cmd.reshape(2, 10)[first], 0.)
            np.testing.assert_array_equal(cmd.reshape(2, 10)[other], 1.)
            for _ in range(init1_task.DWELL_TICKS):
                seq.measure([True, True], local, True)
            self.assertEqual(seq.held, [True, True])
            seq.mask(cmd, ready=True)
            self.assertEqual(np.flatnonzero(cmd).tolist(), [2, 12])
            self.assertEqual(cmd[2], cmd[12])
            local[first, 1] = init1_task.SLIP_LIMIT * 2
            seq.measure([True, True], local, True)
            self.assertTrue(seq.can_move(first))
            self.assertTrue(seq.held[other])

    def test_interrupted_confirmation_and_unsafe_combined_load(self):
        from wire_pipeline import init1_task
        from wire_pipeline.power_acquisition import PowerSequence

        seq = PowerSequence("left")
        xyz = np.zeros((2, 3))
        for _ in range(init1_task.DWELL_TICKS + 20):
            seq.measure([True, True], xyz, True)
        seq.measure([False, True], xyz, True)
        seq.measure([False, True], xyz, True)
        self.assertEqual(seq.dwell, [0, 0])
        for _ in range(init1_task.DWELL_TICKS * 3):
            seq.measure([True, True], xyz, False)
        self.assertEqual(seq.held, [True, False])

    def test_policy_and_physics_mask_agree_in_each_phase(self):
        import torch
        from wire_pipeline import init1_task
        from wire_pipeline.power_acquisition import PowerSequence
        from wire_pipeline.supermimic import Teacher

        teacher = Teacher(159, "power_sequential")
        action = np.linspace(-.4, .9, 24, dtype=np.float32)
        action[18:] = 0.
        seq = PowerSequence("right")
        for held, dwell, ready in (([False, False], [0, 0], False), ([False, True], [0, 96], False),
                                   ([False, True], [1, 97], False), ([True, True], [96, 200], True)):
            seq.held, seq.dwell = held, dwell
            obs = torch.zeros(teacher.obs_size)
            obs[-32:-29] = torch.tensor([seq.can_move(0), seq.can_move(1), ready])
            policy = teacher.constrain_action(torch.tensor(action), obs).numpy()
            native = action[init1_task.MUJOCO_FROM_INIT1].copy()
            seq.mask(native, ready)
            np.testing.assert_allclose(policy[init1_task.MUJOCO_FROM_INIT1], native)


class JointTeacherTests(unittest.TestCase):
    def test_shared_schema_phase_controls_and_world_context(self):
        import torch
        from wire_pipeline import init1_task
        from wire_pipeline.env import GRASP_MODES
        from wire_pipeline.supermimic import Teacher, world_state

        widths, states = [], []
        for mode_id, mode in enumerate(GRASP_MODES):
            env = DualDH116WireEnv(grasp_mode=mode, task_profile="joint")
            try:
                obs, info = env.reset(seed=99, options={"first_hand": "right"})
                self.assertEqual(obs[-29:-26].argmax(), mode_id)
                widths.append(obs.size)
                states.append(world_state(env, obs, info).size)
                self.assertTrue(env.carry_reference)
                teacher = Teacher(obs.size, "joint")
                action = torch.ones(24) * teacher.masks[mode_id]
                applied = teacher.constrain_action(action, torch.from_numpy(obs)).numpy()
                native = applied[init1_task.MUJOCO_FROM_INIT1]
                if mode == "pinch":
                    self.assertAlmostEqual(float(np.linalg.norm(native[:3])), 1., places=6)
                    np.testing.assert_equal(native[7:10], 0)
                if mode == "tripod":
                    np.testing.assert_equal(native[[0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 18, 19]], 0)
                if mode == "power":
                    np.testing.assert_equal(native[:10], 0)
                    self.assertGreater(native[12], 0.)
                obs[-32:-29] = [0., 0., 1.]
                transport = teacher.constrain_action(action, torch.from_numpy(obs)).numpy()
                self.assertEqual(np.flatnonzero(transport).tolist(), [14, 17])
                next_obs, _, _, _, info = env.step(applied)
                self.assertEqual(world_state(env, next_obs, info).size, states[-1])
            finally:
                env.close()
        self.assertEqual(len(set(widths)), 1)
        self.assertEqual(len(set(states)), 1)

    def test_replay_is_balanced_per_minibatch(self):
        import torch
        from wire_pipeline.supermimic import Learner, Teacher

        learner = Learner(Teacher(164, "joint"), 200, .995)
        lanes = torch.arange(6).repeat(4, 1)
        learner.replay.append({"mode": lanes % 3, "state": lanes.unsqueeze(-1)})
        chosen = learner.sample(4, 128)["mode"]
        self.assertTrue((chosen == chosen[0]).all())
        self.assertEqual(sorted(chosen[0].bincount().tolist()), [42, 43, 43])


class PalmWrapTests(unittest.TestCase):
    def test_open_vertical_approach_and_palm_gate(self):
        env = DualDH116WireEnv(grasp_mode="power", task_profile="power_wrap")
        try:
            env.reset(seed=116, options={"first_hand": "right"})
            initial = env.current_ctrl.copy()
            action = np.ones(24, np.float32)
            action[17] = -1
            for _ in range(15):
                env.step(action)
            self.assertFalse(any(env.palm_wrap.entered))
            self.assertEqual(np.flatnonzero(initial != env.current_ctrl).tolist(), [12])
            self.assertLess(env.current_ctrl[12], initial[12])
            for _ in range(100):
                before = env.current_ctrl.copy()
                env.step(action)
                if "right_close_s" in env.palm_wrap.events:
                    break
            events = env.palm_wrap.events
            self.assertLessEqual(events["right_palm_s"], events["right_close_s"])
            self.assertLess(events["right_gap_mm"], 8)
            np.testing.assert_array_equal(before[[10, 11, 12, 13]], env.current_ctrl[[10, 11, 12, 13]])
            np.testing.assert_array_equal(initial[:10], env.current_ctrl[:10])
            self.assertTrue((env.current_ctrl[14:] > initial[14:]).all())
        finally:
            env.close()

    def test_policy_wrap_phase_masks(self):
        import torch
        from wire_pipeline.supermimic import Teacher
        for profile in ("power_wrap", "joint_wrap"):
            env = DualDH116WireEnv(grasp_mode="power", task_profile=profile)
            try:
                obs, _ = env.reset(seed=116)
                teacher = Teacher(len(obs), profile)
                action = torch.ones(24)
                action[14] = -1
                before = teacher.constrain_action(action, torch.from_numpy(obs)).detach().numpy()
                self.assertEqual(np.flatnonzero(before).tolist(), [14])
                self.assertAlmostEqual(before[14], -.7)
                env.palm_wrap.entered[0] = True
                after = teacher.constrain_action(action, torch.from_numpy(env.get_privileged_obs())).detach().numpy()
                self.assertEqual(np.flatnonzero(after).tolist(), list(range(6)))
                np.testing.assert_allclose(after[:6], .6)
            finally:
                env.close()


class ParallelPowerTests(unittest.TestCase):
    def test_independent_lock_release_and_shared_lift(self):
        from wire_pipeline import init1_task
        from wire_pipeline.power_acquisition import PowerSequence
        for winner in range(2):
            seq = PowerSequence(None)
            local = np.zeros((2, 3))
            valid = [h == winner for h in range(2)]
            for _ in range(init1_task.DWELL_TICKS - 1):
                seq.measure(valid, local, True)
            self.assertTrue(all(seq.can_move(h) for h in range(2)))
            seq.measure(valid, local, True)
            self.assertEqual(seq.first_held, init1_task.HANDS[winner])
            cmd = np.ones(20)
            seq.mask(cmd, False)
            self.assertFalse(cmd.reshape(2, 10)[winner].any())
            self.assertTrue(cmd.reshape(2, 10)[1-winner].all())
            for _ in range(init1_task.DWELL_TICKS):
                seq.measure([True, True], local, True)
            self.assertEqual(seq.held, [True, True])
            cmd = np.ones(20)
            seq.mask(cmd, True)
            self.assertEqual(np.flatnonzero(cmd).tolist(), [2, 12])
            local[winner, 0] += init1_task.SLIP_LIMIT * 2
            seq.measure([True, True], local, True)
            self.assertTrue(seq.can_move(winner))
            self.assertFalse(seq.can_move(1-winner))
        seq = PowerSequence(None)
        for _ in range(init1_task.DWELL_TICKS):
            seq.measure([True, True], local, False)
        self.assertFalse(any(seq.held))
        for _ in range(init1_task.DWELL_TICKS):
            seq.measure([True, True], local, True)
        self.assertEqual(seq.first_held, "both")

    def test_parallel_teacher_and_demo_control_both_hands(self):
        import torch
        from wire_pipeline.power_acquisition import PowerAcquisition
        from wire_pipeline.supermimic import Teacher
        for profile in ("power_parallel", "joint_parallel"):
            env = DualDH116WireEnv(grasp_mode="power", task_profile=profile)
            try:
                obs, _ = env.reset(seed=116)
                teacher = Teacher(len(obs), profile)
                controller = PowerAcquisition(env)
                action = controller.action({})
                self.assertEqual(np.flatnonzero(action).tolist(), [14, 17])
                with torch.no_grad():
                    result = teacher.constrain_action(torch.tensor(action), torch.tensor(obs)).numpy()
                np.testing.assert_allclose(result, action)
                before = env.current_ctrl.copy()
                _, _, _, _, info = env.step(result)
                self.assertEqual(np.flatnonzero(env.current_ctrl < before).tolist(), [2, 12])
                self.assertEqual(info["power_searching"], ["left", "right"])
                for h in range(2):
                    env.palm_wrap.entered = [i == h for i in range(2)]
                    inp = np.ones(24, np.float32)
                    inp[[14, 17]] = -.7
                    result = teacher.constrain_action(torch.tensor(inp), torch.tensor(env.get_privileged_obs())).numpy()
                    self.assertEqual(np.flatnonzero(result).tolist(), [*range(h*6, h*6+6), 17 if h == 0 else 14])
                    env.power_sequence.held[h] = True
                    result = teacher.constrain_action(torch.tensor(inp), torch.tensor(env.get_privileged_obs())).numpy()
                    self.assertEqual(np.flatnonzero(result).tolist(), [17 if h == 0 else 14])
                    env.power_sequence.held[h] = False
            finally:
                env.close()


class PowerRetentionTests(unittest.TestCase):
    def test_power_hold_uses_geometry_with_force_signals_removed(self):
        from wire_pipeline.power_acquisition import PowerAcquisition
        from wire_pipeline.supermimic import world_state
        env = DualDH116WireEnv(grasp_mode="power", task_profile="joint_retention")
        try:
            obs, info = env.reset(seed=116)
            p = PowerAcquisition(env)
            with patch.object(env, "_detect_grasp_contacts", side_effect=AssertionError("force input")):
                np.testing.assert_allclose(obs, env.get_privileged_obs())
                self.assertTrue(np.isfinite(world_state(env, obs, info)).all())
            # Acquire both hands on the supports without any lifting.
            for _ in range(1200):
                obs, _, done, _, info = env.step(p.action(info))
                if info["carry_ready"]:
                    break
            self.assertTrue(info["carry_ready"])
            self.assertTrue(info["wire_on_supports"])
            self.assertFalse(done)
            self.assertEqual(env.hold_ticks, 0)
            # Move the free cable entirely out of both closed hands. Palm-entry
            # history and closed servo targets alone must never keep a grasp valid.
            env.data.qpos[env.wire_free_qpos_adr] += .20
            mujoco.mj_forward(env.model, env.data)
            with patch.object(env, "_external_load", return_value=0.):
                env._measure_retention()
            self.assertFalse(any(env.retention.enclosed))
            self.assertFalse(env.carry_ready)
            self.assertEqual(env.hold_ticks, 0)
        finally:
            env.close()

    def test_proximal_shells_collide_with_wire_and_supports(self):
        env = DualDH116WireEnv(grasp_mode="power", task_profile="power_retention")
        try:
            m = env.model
            for hand in (*env.geom_finger.keys(), *env.palm_geoms.keys()):
                for other in env.wire_geom_ids | env.external_geoms:
                    self.assertTrue(m.geom_contype[hand] & m.geom_conaffinity[other]
                                    or m.geom_conaffinity[hand] & m.geom_contype[other])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
