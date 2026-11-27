"""Pinch contact geometry and disjoint MuJoCo training/evaluation cases."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CableCase:
    name: str
    x_mm: float
    y_mm: float
    yaw_deg: float
    radius_mm: float
    friction: float = 1.5
    stiffness_scale: float = 1.0

    @property
    def rotation(self):
        angle = np.deg2rad(self.yaw_deg)
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    @property
    def origin(self):
        return np.array([self.x_mm, self.y_mm, 0.0]) / 1000

    @property
    def context(self):
        return [self.radius_mm / 5, self.friction / 1.5, self.stiffness_scale]


TRAIN_CASES = (
    CableCase("nominal", 0, 0, 0, 5),
    CableCase("rotated-left", -8, 3, -7, 5),
    CableCase("rotated-right", 9, -5, 8, 5),
    CableCase("thin", 3, -8, -5, 4.5, 1.3, 0.9),
    CableCase("thick", -7, 6, 6, 5.5, 1.7, 1.1),
    CableCase("soft", 10, 5, -10, 5, 1.4, 0.8),
)
HELD_OUT_CASES = (
    CableCase("unseen-placement", 11, -9, 11, 5),
    CableCase("unseen-thin", -10, 9, -12, 4.7, 1.35, 0.85),
    CableCase("unseen-thick", 7, 10, 9, 5.3, 1.65, 1.15),
)

# Nominal MuJoCo calibration relative to a cable capsule's center. These same
# two references are transformed to all cases, including the held-out ones.
PREGRASP = {
    "left": dict(offset=[0.06634, 0.03086, 0.11301],
                 quat=[-0.48642981, -0.28475916, 0.81871891, 0.10953362],
                 pitch=-0.00915, target=[0.36054, 0.41898, 0.74494]),
    "right": dict(offset=[0.08507, 0.01922, 0.11095],
                  quat=[-0.31066369, -0.75215375, 0.37970795, 0.43997123],
                  pitch=-0.00574, target=[0.19251, 0.06152, 0.66276]),
}

MAX_HEIGHT_ERROR = 0.0015
MAX_HEIGHT_FROM_CENTER = 0.002
MAX_AXIAL_RADII = 0.4
MIN_LATERAL_RADII = 0.7
MIN_NORMAL_ALIGNMENT = np.cos(np.deg2rad(25))
MIN_VALID_LOAD_SHARE = 0.9


def contact_sample(point, normal, load, center, tangent, half_length, station):
    """Return a contact relative to its closest point on the physical capsule axis."""
    along = np.clip((point - center) @ tangent, -half_length, half_length)
    offset = point - (center + tangent * along)
    lateral = np.cross(tangent, [0., 0., 1.])
    lateral_norm = np.linalg.norm(lateral)
    # Nearly vertical cable segments lack a well-conditioned horizontal cross-section axis.
    if lateral_norm < 0.1:
        return None
    lateral /= lateral_norm
    return np.array([point[2], offset[2], offset @ lateral, station + along, normal @ lateral, load])


def clean_pinch(thumb, index, radius):
    """Require mostly same-side pad load per finger and opposing loaded contacts."""
    if not thumb or not index:
        return False, 0., 0., 0.
    pads = [np.asarray(thumb), np.asarray(index)]
    # Aggregates below quantify individual loaded contacts, rather than allowing
    # contacts from opposite sides or different heights to cancel in a centroid.
    centers = [np.average(samples[:, :4], axis=0, weights=samples[:, 5]) for samples in pads]
    z, _, _, axial = np.abs(centers[0] - centers[1])
    best = (False, 0., float(z), float(axial))
    for direction in (-1, 1):
        representatives, shares = [], []
        for samples, sign in zip(pads, (direction, -direction), strict=True):
            usable = (
                (sign * samples[:, 2] >= MIN_LATERAL_RADII * radius)
                & (np.abs(samples[:, 1]) <= MAX_HEIGHT_FROM_CENTER)
                & (-sign * samples[:, 4] >= MIN_NORMAL_ALIGNMENT)
            )
            weights = samples[:, 5] * usable
            load = weights.sum()
            shares.append(load / samples[:, 5].sum())
            if not load:
                break
            representatives.append(np.average(samples[:, :4], axis=0, weights=weights))
        if len(representatives) == 2:
            z, _, _, axial = np.abs(representatives[0] - representatives[1])
            # Count only the part of the load within the opposite pad's height and station band.
            matched = []
            for samples, sign, other in zip(pads, (direction, -direction), representatives[::-1], strict=True):
                good = (
                    (sign * samples[:, 2] >= MIN_LATERAL_RADII * radius)
                    & (np.abs(samples[:, 1]) <= MAX_HEIGHT_FROM_CENTER)
                    & (-sign * samples[:, 4] >= MIN_NORMAL_ALIGNMENT)
                    & (np.abs(samples[:, 0] - other[0]) <= MAX_HEIGHT_ERROR)
                    & (np.abs(samples[:, 3] - other[3]) <= MAX_AXIAL_RADII * radius)
                )
                matched.append(samples[good, 5].sum() / samples[:, 5].sum())
            score = min(shares) * np.exp(-z / MAX_HEIGHT_ERROR - axial / (MAX_AXIAL_RADII * radius))
            valid = bool(min(matched) >= MIN_VALID_LOAD_SHARE and z <= MAX_HEIGHT_ERROR and axial <= MAX_AXIAL_RADII * radius)
            if valid or (not best[0] and score > best[1]):
                best = valid, float(score), float(z), float(axial)
    return best
