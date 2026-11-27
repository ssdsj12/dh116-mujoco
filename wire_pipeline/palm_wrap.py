"""Geometry and motion limits for an open-hand vertical Power approach."""
import mujoco
import numpy as np

from wire_pipeline import init1_task


class PalmWrap:
    def __init__(self, env):
        self.wires = np.array_split(np.array(sorted(env.wire_geom_ids)), 2)
        self.floor = env.current_ctrl[[2, 12]] - .18
        self.entered = [False, False]
        self.samples = [0, 0]
        self.events = {}
        self.adjust_steps = [0, 0]

    def at_palm(self, env, hand):
        side = init1_task.HANDS[hand]
        model, data = env.model, env.data
        palm = model.body(side + "_base_link").id
        rotation = data.xmat[palm].reshape(3, 3)
        ids = self.wires[hand]
        centers = (data.geom_xpos[ids] - data.xpos[palm]) @ rotation
        tangents = data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2] @ rotation
        target = np.array([0., -.012, .103])
        half = model.geom_size[ids, 1]
        axial = np.clip(((target - centers) * tangents).sum(axis=1), -half, half)
        points = centers + axial[:, None] * tangents
        best = np.linalg.norm(points - target, axis=1).argmin()
        x, y, z = points[best]
        witness = np.zeros(6)
        gap = mujoco.mj_geomDistance(model, data, model.geom(side + "_base_link").id,
                                     int(ids[best]), .08, witness)
        delta = (witness[3:] - witness[:3]) @ rotation
        surface = (witness[:3] - data.xpos[palm]) @ rotation
        facing = delta[1] < -.25 * np.linalg.norm(delta) if gap > 0 else y <= surface[1]
        good = (abs(x) < .024 and -.045 < y < .004 and .074 < z < .120
                and abs(tangents[best, 0]) > .72 and gap < .008 and .068 < surface[2] < .123 and facing)
        return good, gap

    def constrain(self, env, command):
        if env.carry_ready:
            return
        for hand, row in enumerate(command.reshape(2, 10)):
            if env.power_sequence.can_move(hand):
                self.constrain_hand(env, hand, row)

    def constrain_hand(self, env, hand, row):
        row[[0, 1, 3]] = 0
        side = init1_task.HANDS[hand]
        close_key = side + "_close_s"
        if close_key not in self.events:
            good, gap = self.at_palm(env, hand)
            self.samples[hand] = self.samples[hand] + 1 if good else 0
            if not good:
                self.entered[hand] = False
            if self.samples[hand] >= 3 and not self.entered[hand]:
                self.entered[hand] = True
                self.events[side + "_palm_s"] = env.step_count / 60
                self.events[side + "_gap_mm"] = float(gap * 1000)
        if self.entered[hand]:
            row[2] = 0
            current = env.current_ctrl.reshape(2, 10)[hand, 4:]
            remaining = np.maximum(env.finger_goals[hand] - current, 0)
            lower = (np.maximum(-.6, (env.reset_fingers[hand] - current) / env.action_scale[4:10])
                     if env.parallel_power else 0.)
            row[4:] = np.clip(row[4:], lower, np.minimum(.6, remaining / env.action_scale[4:10]))
            if row[4:].any():
                self.events.setdefault(close_key, env.step_count / 60)
        else:
            room = max(0., env.current_ctrl[hand * 10 + 2] - self.floor[hand])
            row[2] = np.clip(row[2], -min(.7, room / env.action_scale[2]), 0)
            row[4:] = 0

    def action(self, env):
        action = np.zeros(24, np.float32)
        for hand in range(2):
            if not env.power_sequence.can_move(hand):
                continue
            if self.entered[hand]:
                command = action[6*hand:6*hand+6]
                command[:] = .6
                if env.parallel_power:
                    # Sweep thumb opposition and finger flexion only on the unconfirmed hand.
                    # Pause adjustments while the current candidate is under load.
                    if env.power_sequence.dwell[hand] > 0:
                        command[:] = 0
                        continue
                    self.adjust_steps[hand] += 1
                    phase = self.adjust_steps[hand] - 150
                    if phase > 0:
                        target = env.finger_goals[hand].copy()
                        wave = (1 - np.cos(phase * np.pi / 54)) * .5
                        target -= wave * np.array([.35, .14, .23, .18, .14, .12])
                        current = env.current_ctrl.reshape(2, 10)[hand, 4:]
                        command[:] = np.clip((target - current) / env.action_scale[4:10], -.6, .6)
            else:
                action[14 + 3*hand] = -.7
        return action


def record_contact(env, row, geom, side, pad, pos, normal, load, correct_side):
    body = env.model.geom_bodyid[geom]
    rotation = env.data.xmat[body].reshape(3, 3)
    local = (pos - env.data.xpos[body]) @ rotation
    axis = 2 if side == "right" and pad == "thumb" else 1
    palmar = .055 < local[2] < .123 if pad == "palm" else geom in env.tip_geom_regions and local[axis] < -.002
    if correct_side and palmar and normal @ rotation[:, axis] < -.25:
        row["wrap_loads"][pad] += load
        row["wrap_normals"][pad] += load * normal
    else:
        row["wrap_foreign"] += load


def loaded_wrap(row, q):
    loads, normals = row["wrap_loads"], row["wrap_normals"]
    fingers = [p for p in ("index", "middle", "ring", "pinky") if loads[p] > .05]
    if (q[1] <= .55 or min(q[2:]) <= 1.05 or loads["palm"] <= .05 or len(fingers) < 2
            or row["wrap_foreign"] > .05 or row["normal_force_n"] >= 40):
        return False
    palm = normals["palm"]
    return any(normals[p] @ palm < -.25 * np.linalg.norm(normals[p]) * np.linalg.norm(palm) for p in fingers)
