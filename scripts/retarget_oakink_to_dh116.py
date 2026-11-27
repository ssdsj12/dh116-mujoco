#!/usr/bin/env python3
"""
Starter scaffold: Retarget OakInk slender-object grasps (e.g. pen/toothbrush/screwdriver)
to a DH116-V2.0-L or DH116-V2.0-R MuJoCo hand while strictly respecting the 6-active +
5-passive polynomial mimic coupling constraints.

Usage (once OakInk & MANO assets are placed under /data/hexinkun/datasets/):
    MUJOCO_GL=egl python scripts/retarget_oakink_to_dh116.py --side left
"""

import argparse
import pathlib
import numpy as np
import mujoco
from scipy.optimize import minimize

ROOT = pathlib.Path(__file__).resolve().parents[1]
HAND_XMLS = {
    "left": ROOT / "resources/manufacturer/DH116V2.0_URDF_MJCF_Files/DH116-V2.0-L/mjcf/DH116-V2.0-L.xml",
    "right": ROOT / "resources/manufacturer/DH116V2.0_URDF_MJCF_Files/DH116-V2.0-R/mjcf/DH116-V2.0-R.xml",
}

# Active joints -> coupled passive joint polynomial coefficients (from DH116-V2.0 MJCF)
ACTIVE_JOINTS = ["finger11", "finger12", "finger21", "finger31", "finger41", "finger51"]
COUPLED_POLY = {
    "finger13": ("finger12", (-0.015082, 0.9290, -0.045837)),
    "finger22": ("finger21", (0.011072, 0.9206, 0.200535)),
    "finger32": ("finger31", (0.011072, 0.9206, 0.200535)),
    "finger42": ("finger41", (0.011072, 0.9206, 0.200535)),
    "finger52": ("finger51", (0.011072, 0.9206, 0.200535)),
}

# Distal fingertip bodies corresponding to thumb, index, middle, ring, pinky
FINGERTIP_BODIES = [
    "finger14_link",
    "finger23_link",
    "finger33_link",
    "finger43_link",
    "finger53_link",
]


def set_coupled_qpos(model: mujoco.MjModel, data: mujoco.MjData, q_active: np.ndarray) -> None:
    """Apply 6 active joint angles and exact polynomial mimic angles to passive joints."""
    active_map = dict(zip(ACTIVE_JOINTS, q_active))
    for jname, val in active_map.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        data.qpos[model.jnt_qposadr[jid]] = val

    for p_name, (a_name, (c0, c1, c2)) in COUPLED_POLY.items():
        x = active_map[a_name]
        y = c0 + c1 * x + c2 * (x ** 2)
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, p_name)
        lo, hi = model.jnt_range[jid]
        data.qpos[model.jnt_qposadr[jid]] = np.clip(y, lo, hi)
    mujoco.mj_forward(model, data)


def get_fingertip_positions(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    pts = []
    for bname in FINGERTIP_BODIES:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        pts.append(data.xpos[bid].copy())
    return np.asarray(pts)


def retarget_fingertips_to_dh116(
    model: mujoco.MjModel,
    target_tips_hand_frame: np.ndarray,
    weights: np.ndarray = None,
) -> tuple[np.ndarray, float]:
    """
    Solve bounded nonlinear least-squares for DH116 6 active joints to match 5 MANO fingertip
    positions expressed in the DH116 base_link frame while obeying exact mimic coupling.
    """
    if weights is None:
        # Emphasize thumb, index, middle for Pinch / Tripod wire grasps
        weights = np.array([2.0, 2.0, 1.5, 0.5, 0.5], dtype=np.float64)

    bounds = []
    for jname in ACTIVE_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        lo, hi = model.jnt_range[jid]
        bounds.append((float(lo), float(hi)))

    data = mujoco.MjData(model)
    q0 = np.array([0.5 * (lo + hi) for lo, hi in bounds], dtype=np.float64)

    def loss(q):
        set_coupled_qpos(model, data, q)
        tips = get_fingertip_positions(model, data)
        diff = tips - target_tips_hand_frame
        return float(np.sum(weights[:, None] * (diff ** 2)))

    res = minimize(loss, q0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 100})
    return res.x, float(np.sqrt(res.fun / np.sum(weights)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", choices=["left", "right"], default="left")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(HAND_XMLS[args.side]))
    data = mujoco.MjData(model)

    # Demo self-test: synthesize a target pinch grasp, then recover active joints via IK
    q_gt = np.array([1.10, 0.55, 0.65, 0.40, 0.25, 0.20])
    set_coupled_qpos(model, data, q_gt)
    target_tips = get_fingertip_positions(model, data)

    q_est, rmse = retarget_fingertips_to_dh116(model, target_tips)
    print(f"[DH116-{args.side.upper()}] Mimic-constrained retargeting self-test:")
    print(f"  q_gt  : {np.round(q_gt, 4)}")
    print(f"  q_est : {np.round(q_est, 4)}")
    print(f"  Weighted fingertip RMSE: {rmse * 1000:.3f} mm")


if __name__ == "__main__":
    main()
