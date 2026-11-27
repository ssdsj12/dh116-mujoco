"""Run a force-gated MuJoCo lift demonstration for one DH116 grasp."""
import argparse
import json
from pathlib import Path

import numpy as np

from wire_pipeline import init1_task, pinch_geometry
from wire_pipeline.power_acquisition import PowerAcquisition
from wire_pipeline.env import DualDH116WireEnv, GRASP_MODES

LIFT_SPEED = .003
STOP_HEIGHT = .0315


def run(mode, case, seed, noise, demo_path, first_hand=None):
    env = DualDH116WireEnv(grasp_mode=mode, task_profile={"pinch": "pinch_general", "tripod": "init1", "power": "power_wrap" if first_hand else "power_retention"}[mode],
                           cable_case=case if mode == "pinch" else None, carry_reference=True)
    actions, observations = [], []
    best_lift = peak_height = max_hold = 0.
    peak_clamp = 0
    stop = False
    info = {}
    concurrent_motion_steps = 0
    events = {}
    pad_counts = [0, 0]
    peak_load = {s: {} for s in init1_task.HANDS}
    moving_while_held = dict.fromkeys(init1_task.HANDS, 0)
    last_supported = False
    try:
        obs, _ = env.reset(seed=seed, options={"pose_noise": noise, "first_hand": first_hand})
        if env.retention_task:
            env.retention.contact_geometry(env.data)
            last_supported = env.retention.on_support
        else:
            last_supported = env._external_load() > init1_task.SUPPORT_LIMIT
        power = PowerAcquisition(env) if mode == "power" else None
        for k in range(env.max_steps):
            a = np.zeros(24, dtype=np.float32)
            if power and not info.get("carry_ready"):
                a = power.action(info)
            if info.get("carry_ready") and not stop and (env.palm_wrap_task or info["mode_compliant"]):
                a[[14, 17]] = LIFT_SPEED / (60 * env.action_scale[2])
            if demo_path:
                observations.append(obs.copy())
                actions.append(a.copy())
            previous = env.current_ctrl.copy() if power else None
            previous_held = info.get("power_held", {})
            solo = power and sum(previous_held.values()) == 1
            obs, _, done, truncated, info = env.step(a)
            if power:
                changed = (env.current_ctrl != previous).reshape(2, 10).any(axis=1)
                if not any(previous_held.values()) and changed.all():
                    concurrent_motion_steps += 1
                for h, side in enumerate(init1_task.HANDS):
                    if info["power_held"][side]:
                        events.setdefault(side + "_held_s", (k + 1) / 60)
                    if solo and previous_held[side]:
                        if changed[h]:
                            raise RuntimeError("held Power hand received a new servo target")
                        moving_while_held[side] += int(changed[1-h])
                if not info["carry_ready"] or (stop and (info["wire_on_supports"] if env.retention_task else info["lift_cm"] < init1_task.LIFT_TARGET * 100)):
                    stop = False
            lift = info["lift_cm"] / 100
            if info["carry_ready"]:
                events.setdefault("preload_s", (k + 1) / 60)
            if info["carry_retained"]:
                events.setdefault("retained_s", (k + 1) / 60)
                if env.retention_task or lift >= STOP_HEIGHT:
                    stop = True
                    events.setdefault("stopped_s", (k + 1) / 60)
            peak_height = max(peak_height, lift)
            if info["mode_compliant"]:
                best_lift = max(best_lift, lift)
            max_hold = max(max_hold, info["unsupported_hold_seconds"])
            peak_clamp = max(peak_clamp, info["clamp_ticks"])
            for i, s in enumerate(init1_task.HANDS):
                pads = info[f"{s}_pad_loads_n"]
                pad_counts[i] = max(pad_counts[i], sum(v > init1_task.MIN_PAD_LOAD for v in pads.values()))
                for key, v in pads.items():
                    peak_load[s][key] = max(v, peak_load[s].get(key, 0.))
            if done or truncated:
                break
        success = bool(done and info["success"] and last_supported and env.carry_retained)
        if success and demo_path:
            # Exclusive creation keeps an existing demonstration intact.
            demo_path.parent.mkdir(parents=True, exist_ok=True)
            with demo_path.open("xb") as f:
                np.savez_compressed(f, observations=observations, actions=actions, final_observation=obs,
                                    mode=mode, case=case.name, seed=seed, pose_noise=noise,
                                    **({"power_profile": env.requested_profile, "first_hand": first_hand or "auto"} if power else {}))
        sequential = {}
        if power:
            events.update(env.palm_wrap.events)
            if env.retention_task:
                sequential["peak_penetration_mm"] = info["peak_penetration_mm"]
            seq = env.power_sequence
            sequential.update(first_hand=first_hand, first_held=seq.first_held,
                              concurrent_motion_steps=concurrent_motion_steps, longest_solo_hold_s=dict(zip(init1_task.HANDS,
                              [ticks / 480 for ticks in seq.best_solo])), grip_losses=dict(zip(init1_task.HANDS, seq.losses)),
                              other_hand_motion_steps_while_held=moving_while_held)
        return dict(**sequential, mode=mode, case=case.name, seed=seed, pose_noise=noise if mode == "pinch" else None,
                    start_on_support=last_supported, success=success, steps=k + 1, events=events,
                    peak_net_lift_mm=round(peak_height * 1000, 4),
                    peak_compliant_net_lift_mm=round(env.best_carry_lift * 1000, 4),
                    longest_grip_s=round(env.best_carry_grip / 480, 5), longest_hold_s=env.best_carry_hold / 480,
                    peak_simultaneous_pads_per_hand=list(map(int, pad_counts)), peak_pad_loads_n=peak_load,
                    final_slip_mm=info["slip_mm"] if info["slip_valid"] else None,
                    final_support_n=info["support_load_n"])
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grasp", choices=GRASP_MODES, required=True)
    cases = {c.name: c for c in pinch_geometry.TRAIN_CASES + pinch_geometry.HELD_OUT_CASES}
    p.add_argument("--case", choices=cases, default="nominal")
    p.add_argument("--seed", type=int, default=116)
    p.add_argument("--pose-noise", type=float, default=0., help="pinch localization noise multiplier, 0 to 1")
    p.add_argument("--demo", type=Path, help="save a successful training-case trajectory to this new NPZ")
    p.add_argument("--first-hand", choices=init1_task.HANDS, help="use the sequential baseline with this hand first (default: both explore)")
    args = p.parse_args()
    if args.first_hand and args.grasp != "power":
        p.error("--first-hand applies to power")
    if args.grasp != "pinch" and (args.case != "nominal" or args.pose_noise != 0):
        p.error("placement cases and localization noise apply to pinch")
    if args.demo and cases[args.case] in pinch_geometry.HELD_OUT_CASES:
        p.error("held-out scenes are evaluation-only")
    result = run(args.grasp, cases[args.case], args.seed, args.pose_noise, args.demo, args.first_hand)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

