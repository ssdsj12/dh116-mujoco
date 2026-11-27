"""MuJoCo task constants and contact progress derived from init1."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


REFERENCE_PATH = Path(__file__).resolve().parents[1] / "configs/tasks/init1_reference.json"
HANDS = ("left", "right")
FINGER_JOINTS = ("finger11", "finger12", "finger21", "finger31", "finger41", "finger51")
ACTION_ORDER = (
    [f"{side}.{joint}" for side in HANDS for joint in FINGER_JOINTS]
    + [f"{side}.world_{axis}" for side in HANDS for axis in "xyz"]
    + [f"{side}.intrinsic_{axis}" for side in HANDS for axis in "xyz"]
)
# The local MuJoCo wrist has one pitch joint. The init1 task locks all rotations.
MUJOCO_FROM_INIT1 = [12, 13, 14, 18, *range(6), 15, 16, 17, 21, *range(6, 12)]
MIN_PAD_LOAD = 0.05
MIN_HAND_LOAD = 0.30
SUPPORT_LIMIT = 1e-6
DWELL_TICKS = 96
LIFT_TARGET = 0.030
SLIP_LIMIT = 0.0005
HOLD_TICKS = 2400


def grip_metrics(mode, loads, normals):
    """Reduce measured, correctly sided pad contacts to load and opposition."""
    directions = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
    pairwise = directions @ directions.T
    pad_fraction = np.clip(loads / MIN_PAD_LOAD, 0, 1)
    total = loads.sum()
    if mode == "power":
        opposite = (pairwise[:5, :5] <= -0.25).any() and (pairwise[5, :5] <= -0.25).any()
        balance = 1.0
    else:
        opposite = (pairwise[0, 1:] <= -0.25).all()
        if mode == "tripod":
            axis = directions[0] - directions[1:].mean(axis=0)
            projection = directions @ (axis / max(np.linalg.norm(axis), 1e-12))
            opposite = opposite and projection[0] >= 0.2 and (projection[1:] <= -0.2).all()
        balance = 1 - abs(loads[0] - loads[1:].sum()) / max(total, 1e-12)
        if mode == "tripod":
            balance *= 1 - abs(loads[1] - loads[2]) / max(loads[1:].sum(), 1e-12)
    progress = 0.5 * pad_fraction.mean() + 0.25 * pad_fraction.min() + 0.25 * min(total / MIN_HAND_LOAD, 1)
    clamp = bool(opposite and (loads > MIN_PAD_LOAD).all() and total > MIN_HAND_LOAD)
    return clamp, bool((loads > MIN_PAD_LOAD).any()), progress, balance * pad_fraction.min() * clamp


@dataclass
class GraspCourse:
    """One environment's ordered contact and lift milestones for one grasp."""

    level: int = 0
    streak: int = 0
    ticks: int = 0
    scored: bool = False
    peak: float = 0.0

    def reset(self):
        self.ticks = 0
        self.scored = False
        self.peak = 0.0

    def measure(self, conditions):
        good = conditions[self.level]
        self.ticks = self.ticks + 1 if good else 0
        if not self.scored and self.level < 4 and self.ticks >= (8, 96, 48, 240)[self.level]:
            self.scored = True
            return (1, 2, 4, 8)[self.level]
        return 0

    def finish(self, success):
        if self.level < 4:
            kept = self.ticks >= (8, 96, 48, 240)[self.level]
            self.streak = self.streak + 1 if success or kept else 0
            if self.streak >= 3:
                self.level += 1
                self.streak = 0
