"""Solid collision surfaces and geometric retention for the parallel Power task."""
import numpy as np

from wire_pipeline import init1_task

PENETRATION_LIMIT = .0005


def configure_scene(spec):
    # Provide clearance below the cable for a full finger sweep above the table.
    rise = .075
    spec.body("wire_root").pos[2] += rise
    for side in ("left", "right"):
        spec.camera(f"stereo_{side}").pos[2] += rise
    digit_bits = sum(1 << (j + 2) for j in range(5))
    for geom in spec.geoms:
        name = geom.name or ""
        if "_finger" in name:
            digit, link = map(int, name.split("_finger")[1][:2])
            bit = 1 << (digit + 1)
            distal = link >= (3 if digit == 1 else 2)
            geom.contype = bit
            # Do not collide the overlapping hinge housings of the same finger.
            geom.conaffinity = 1 | (digit_bits ^ bit) | (2 if distal else 0)
        elif name in ("left_base_link", "right_base_link"):
            geom.contype, geom.conaffinity = 2, 1
        elif geom.parent.name.startswith("B_") or name == "table" or name.startswith("support_"):
            geom.conaffinity |= digit_bits | 2
            if name.startswith("support_"):
                lip = "lip" in name
                geom.pos[2] += rise if lip else rise / 2
                if not lip:
                    geom.size[2] += rise / 2
        else:
            continue
        geom.solref = [.006, 1.]
        geom.solimp = [.95, .995, .0005, .5, 2]
        geom.margin = .0009
    for actuator in spec.actuators:
        if "_act_finger" in actuator.name:
            actuator.forcelimited = True
            actuator.forcerange = [-.6, .6]
            actuator.gainprm[0] = 4.
            actuator.biasprm[1:3] = [-4., -.12]


def inside_loops(points, corners):
    """Even-odd test in each finger's sagittal plane, including concave loops."""
    a = corners
    b = np.roll(a, -1, axis=1)
    y, z = points[:, :1], points[:, 1:]
    dy = b[:, :, 0] - a[:, :, 0]
    dz = b[:, :, 1] - a[:, :, 1]
    crosses = (a[:, :, 1] > z) != (b[:, :, 1] > z)
    intercept = a[:, :, 0] + (z - a[:, :, 1]) * dy / np.where(crosses, dz, 1.)
    return (crosses & (y < intercept)).sum(axis=1) % 2 == 1


class Retention:
    def __init__(self, env):
        self.palms = []
        self.links = []
        self.tips = []
        self.enclosed = [False, False]
        self.finger_geometry = np.zeros((2, 5), dtype=bool)
        self.wire = np.array_split(np.array(sorted(env.wire_geom_ids)), 2)
        self.half = env.model.geom_size[:, 1]
        self.side = np.full(env.model.ngeom, -1, dtype=int)
        for h, side in enumerate(init1_task.HANDS):
            self.palms.append(env.model.body(side + "_base_link").id)
            self.links.append(np.array([[env.model.body(f"{side}_finger{j}{l}_link").id for l in (1, 2)]
                                        for j in range(2, 6)]))
            self.tips.append([env.sites[side][f] for f in ("index", "middle", "ring", "pinky")])
            for g in (*env.palm_geoms, *env.geom_finger):
                if env.model.geom(g).name.startswith(side + "_"):
                    self.side[g] = h
        self.wire_mask = np.isin(np.arange(env.model.ngeom), list(env.wire_geom_ids))
        self.external = np.isin(np.arange(env.model.ngeom), list(env.external_geoms))
        self.peak_penetration = 0.
        self.depth = 0.
        self.on_support = True
        self.support_between_checks = False

    def contact_geometry(self, data):
        c = data.contact
        a, b = c.geom.T
        obstacle = (self.wire_mask[a] & self.external[b]) | (self.wire_mask[b] & self.external[a])
        self.on_support = bool(obstacle.any())
        hand = (self.side[a] >= 0) | (self.side[b] >= 0)
        depth = np.maximum(-c.dist, 0.)
        self.depth = float(np.max(depth, where=hand | obstacle, initial=0.))
        self.peak_penetration = max(self.peak_penetration, self.depth)
        deep = depth > PENETRATION_LIMIT
        return [not np.any(deep & ((self.side[a] == h) | (self.side[b] == h))) for h in range(2)]

    def contains(self, env, h, q):
        self.finger_geometry[h] = False
        self.finger_geometry[h, 0] = q[0] >= .35 and q[1] >= .55
        if not env.palm_wrap.entered[h] or q[0] < .35 or q[1] < .55 or min(q[2:]) < .8:
            return False
        d = env.data
        palm = self.palms[h]
        rot = d.xmat[palm].reshape(3, 3)
        base = d.xpos[palm]
        bones = (d.xpos[self.links[h]] - base) @ rot
        tips = (d.site_xpos[self.tips[h]] - base) @ rot
        # Close the measured knuckle/bend/tip outline on the inner palm surface.
        heel = np.tile([-.007, .066], (4, 1, 1))
        loop = np.concatenate((bones[:, :, 1:], tips[:, None, 1:], heel), axis=1)
        wire = self.wire[h]
        centers = (d.geom_xpos[wire] - base) @ rot
        axes = d.geom_xmat[wire].reshape(-1, 3, 3)[:, :, 2] @ rot
        transverse = np.abs(axes[:, 0]) > .65
        t = (bones[:, :1, 0] - centers[:, 0]) / np.where(transverse, axes[:, 0], 1.)
        intersect = (np.abs(t) <= self.half[wire]) & transverse
        # A bent piece can cross a finger plane more than once. Test every crossing.
        rows, segments = np.where(intersect)
        points = centers[segments, 1:] + t[rows, segments, None] * axes[segments, 1:]
        caught = np.unique(rows[inside_loops(points, loop[rows])])
        self.finger_geometry[h, caught + 1] = True
        return len(caught) >= 2
