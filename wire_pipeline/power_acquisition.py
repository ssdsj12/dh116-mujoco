"""Palm and fingertip acquisition for the privileged Power demonstration."""
import mujoco
import numpy as np

from wire_pipeline import init1_task
from wire_pipeline.scene_builder import FINGERTIP_REGIONS


class PowerSequence:
    """Track each hand independently. A named first hand enables the sequential baseline."""
    def __init__(self, first):
        if first is not None and first not in init1_task.HANDS:
            raise ValueError("first Power hand must be left or right")
        self.first = init1_task.HANDS.index(first) if first is not None else None
        self.first_held = None
        self.held = [False, False]
        self.dwell = [0, 0]
        self.anchor = [None, None]
        self.solo_ticks = [0, 0]
        self.best_solo = [0, 0]
        self.losses = [0, 0]

    def searching(self):
        if all(self.held):
            return None
        if self.held[0]:
            return 1
        if self.held[1]:
            return 0
        return self.first

    def can_move(self, h):
        if self.first is None:
            return not self.held[h]
        return self.searching() == h and self.dwell[h] == 0

    def measure(self, valid, local, pair_safe):
        active = self.searching() if self.first is not None else None
        previous = self.held.copy()
        for h in range(2):
            eligible = self.first is None or previous[h] or h == active
            good = eligible and valid[h]
            if not previous[h] and previous[1-h]:
                good = good and pair_safe
            if good and local is not None and self.anchor[h] is None:
                self.anchor[h] = local[h].copy()
            if good and local is not None:
                good = np.linalg.norm(local[h] - self.anchor[h]) <= init1_task.SLIP_LIMIT
            if good:
                self.dwell[h] += 1
                self.held[h] = self.dwell[h] >= init1_task.DWELL_TICKS
            else:
                self.losses[h] += int(previous[h])
                self.held[h] = False
                self.dwell[h] = 0
                self.anchor[h] = None
        if all(self.held) and not pair_safe:
            # Keep the longer-established grip while the other hand adjusts.
            if self.dwell[0] != self.dwell[1]:
                release = (self.dwell.index(min(self.dwell)),)
            else:
                release = (0, 1) if self.first is None else (1-self.first,)
            for h in release:
                self.held[h] = False
                self.losses[h] += int(previous[h] or self.first is not None)
                self.dwell[h] = 0
                self.anchor[h] = None
        if self.first_held is None and any(self.held):
            self.first_held = "both" if all(self.held) else init1_task.HANDS[self.held.index(True)]
        for h in range(2):
            self.solo_ticks[h] = self.solo_ticks[h] + 1 if self.held[h] and not self.held[1-h] else 0
            self.best_solo[h] = max(self.best_solo[h], self.solo_ticks[h])

    def mask(self, command, ready):
        hands = command.reshape(2, 10)
        if ready:
            dz = max(0., hands[:, 2].mean())
            hands[:] = 0
            hands[:, 2] = dz
        else:
            for h in range(2):
                if not self.can_move(h):
                    hands[h] = 0


class PowerAcquisition:
    def __init__(self, env):
        self.env = env
        self.origin = env.current_ctrl.copy()
        self.wire = np.array(sorted(env.wire_geom_ids))
        self.coupled = []
        m = env.model
        for k in range(m.neq):
            if m.eq_type[k] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[k] >= 0:
                self.coupled.append((m.eq_obj1id[k], m.eq_obj2id[k], m.eq_data[k, :5].copy()))

    def action(self, info):
        e = self.env
        if e.palm_wrap_task:
            return e.palm_wrap.action(e)
        m, d = e.model, e.data
        action = np.zeros(24, np.float32)
        for hand, side in enumerate(init1_task.HANDS):
            if not e.power_sequence.can_move(hand) or e.step_count < 15:
                continue
            start = hand * 10
            cols = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9]) + start
            dofs = e.act_qvel_adr[cols]
            blocks, goals = [], []
            loads = info[f"{side}_pad_loads_n"]
            for finger, load in loads.items():
                site = e.sites[side][finger]
                body = m.site_bodyid[site]
                point = d.site_xpos[site]
                key = f"thumb_{side}" if finger == "thumb" else finger
                axis = 1 if finger == "palm" else FINGERTIP_REGIONS[key][-1]
                inward = -d.xmat[body].reshape(3, 3)[:, axis]
                # Project to the nearest cable axis segment in this hand's half.
                half = self.wire[:len(self.wire)//2] if hand == 0 else self.wire[len(self.wire)//2:]
                tangents = d.geom_xmat[half].reshape(-1, 3, 3)[:, :, 2]
                offsets = point - d.geom_xpos[half]
                t = np.clip((offsets * tangents).sum(axis=1), -m.geom_size[half, 1], m.geom_size[half, 1])
                centers = d.geom_xpos[half] + t[:, None] * tangents
                i = np.linalg.norm(centers - point, axis=1).argmin()
                tangent = tangents[i]
                projection = np.eye(3) - np.outer(tangent, tangent)
                normal = projection @ inward
                normal /= max(np.linalg.norm(normal), .1)
                # The registered site is slightly below the palmar rubber surface.
                error = centers[i] - (m.geom_size[half[i], 0] + .003) * normal - point
                if load > init1_task.MIN_PAD_LOAD:
                    error = normal * np.clip((.22 - load) * .0008, -.0015, .0004)
                jac = np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, jac, None, point, body)
                for dep, driver, coeff in self.coupled:
                    q = d.qpos[m.jnt_qposadr[driver]]
                    deriv = np.polynomial.polynomial.polyval(q, np.arange(1, 5) * coeff[1:])
                    jac[:, m.jnt_dofadr[driver]] += deriv * jac[:, m.jnt_dofadr[dep]]
                weight = 2. if finger == "palm" or load > .05 else 1.
                blocks.append(weight * projection @ jac[:, dofs])
                goals.append(weight * projection @ error)
            # Solve in normalized action space so wrist and joint slew limits use physical units.
            A = np.vstack(blocks) * e.action_scale[cols]
            b = np.concatenate(goals) * .10
            u = np.linalg.solve(A.T @ A + 5e-7 * np.eye(len(cols)), A.T @ b)
            vel = np.clip(u, -.28, .28) * e.action_scale[cols]
            limit = np.r_[[.018, .014, .009], np.full(6, .24)]
            cmd = np.clip(e.current_ctrl[cols] + vel, self.origin[cols] - limit, self.origin[cols] + limit)
            indices = [12 + hand*3 + j for j in range(3)] + list(range(hand*6, hand*6 + 6))
            action[indices] = np.clip((cmd - e.current_ctrl[cols]) / e.action_scale[cols], -1., 1.)
        return action
