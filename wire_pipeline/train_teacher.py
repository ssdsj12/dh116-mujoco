#!/usr/bin/env python3
"""
Train Multi-Grasp (Pinch / Tripod / Power) Privileged PPO Teacher grounded in real
OakInk-Shape slender-object grasp priors on A100 + multi-core MuJoCo.

Outputs:
  - checkpoints/teacher_3grasp_ppo.zip
  - outputs/teacher_pinch.mp4, teacher_tripod.mp4, teacher_power.mp4 (+ peak PNGs)
"""

import argparse
import os
import pathlib
import time
import numpy as np
import imageio.v2 as imageio
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from wire_pipeline.scene_builder import build_task_xml, TASK_XML
from wire_pipeline.env import DualDH116WireEnv, GRASP_MODES

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT_PATH = ROOT / "checkpoints/teacher_3grasp_ppo.zip"
OUT_DIR = ROOT / "outputs"


def make_env(rank: int, grasp_mode: str = "multi", seed: int = 42):
    def _init():
        env = DualDH116WireEnv(xml_path=TASK_XML, grasp_mode=grasp_mode, enable_renderer=False)
        env.reset(seed=seed + rank)
        return env
    return _init


def evaluate_all_modes(model: PPO, n_episodes_per_mode: int = 6, record_video: bool = True):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = DualDH116WireEnv(xml_path=TASK_XML, grasp_mode="multi", enable_renderer=record_video)

    results = {}
    for mode in GRASP_MODES:
        ep_rewards, ep_lifts, ep_dual_c, ep_nfingers, ep_comp, ep_rp = [], [], [], [], [], []
        frames, peak_frame, best_lift = [], None, -1.0

        for ep in range(n_episodes_per_mode):
            obs, _ = env.reset(seed=1000 + ep, options={"grasp_mode": mode})
            ep_r, max_lift, dual_c, comp_steps = 0.0, 0.0, 0, 0
            max_nf, last_rp = 0.0, 0.0

            for _ in range(env.max_steps):
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(action)
                ep_r += r
                max_lift = max(max_lift, info["lift_cm"])
                max_nf = max(max_nf, 0.5 * (info["left_n_fingers"] + info["right_n_fingers"]))
                last_rp = info["ring_pinky_mean_rad"]
                if info["left_contact"] and info["right_contact"]:
                    dual_c += 1
                if info["mode_compliant"]:
                    comp_steps += 1

                if record_video and ep == 0:
                    frame = env.render_overview()
                    frames.append(frame)
                    if info["lift_cm"] > best_lift:
                        best_lift = info["lift_cm"]
                        peak_frame = frame
                if term or trunc:
                    break

            ep_rewards.append(ep_r)
            ep_lifts.append(max_lift)
            ep_dual_c.append(dual_c / env.max_steps)
            ep_nfingers.append(max_nf)
            ep_comp.append(comp_steps / env.max_steps)
            ep_rp.append(last_rp)

        if record_video and frames:
            vp = OUT_DIR / f"teacher_{mode}.mp4"
            imageio.mimsave(str(vp), frames, fps=30)
            if peak_frame is not None:
                Image.fromarray(peak_frame).save(OUT_DIR / f"teacher_{mode}_peak.png")

        results[mode] = {
            "reward": float(np.mean(ep_rewards)),
            "max_lift_cm": float(np.mean(ep_lifts)),
            "dual_contact_pct": float(np.mean(ep_dual_c) * 100.0),
            "avg_max_fingers_per_hand": float(np.mean(ep_nfingers)),
            "mode_compliant_pct": float(np.mean(ep_comp) * 100.0),
            "ring_pinky_rad": float(np.mean(ep_rp)),
        }
        r = results[mode]
        print(
            f"[Teacher-{mode:6s}] Reward={r['reward']:7.1f} | MaxLift={r['max_lift_cm']:5.2f} cm | "
            f"DualContact={r['dual_contact_pct']:4.1f}% | MaxFingers/Hand={r['avg_max_fingers_per_hand']:.2f} | "
            f"BothHandsCompliant={r['mode_compliant_pct']:4.1f}% | RingPinky={r['ring_pinky_rad']:.2f} rad"
        )

    env.close()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("ppo", "supermimic"))
    parser.add_argument("--total-steps", type=int, help="legacy PPO simulation steps")
    parser.add_argument("--n-envs", type=int)
    parser.add_argument("--device")
    parser.add_argument("--grasp", choices=(*GRASP_MODES, "multi"), default="multi")
    parser.add_argument("--task-profile", choices=("joint_retention", "power_retention", "joint_parallel", "power_parallel", "joint_wrap", "power_wrap", "joint", "init1", "grasp_lift", "pinch_general", "power_sequential"), help="MuJoCo profile used by SuperMimic")
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--windows", type=int, default=32)
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--resume", type=pathlib.Path)
    parser.add_argument("--seed", type=int, default=116)
    args = parser.parse_args()
    algorithm = args.algorithm or ("ppo" if args.total_steps is not None else "supermimic")
    if algorithm == "supermimic":
        import torch
        from wire_pipeline.supermimic import load_teacher, train
        if args.total_steps is not None:
            parser.error("use --updates and --windows for SuperMimic")
        if args.task_profile is None:
            args.task_profile = load_teacher(args.resume)[0].task_profile if args.resume else (
                {"multi": "joint_retention", "pinch": "pinch_general", "power": "power_retention"}.get(args.grasp, "init1")
            )
        if args.task_profile in ("power_sequential", "power_wrap", "power_parallel", "power_retention") and args.grasp != "power":
            parser.error(f"{args.task_profile} requires --grasp power")
        if args.task_profile == "pinch_general" and args.grasp != "pinch":
            parser.error("pinch_general requires --grasp pinch")
        args.n_envs = {"joint_retention": 18, "joint_parallel": 18, "joint_wrap": 18, "joint": 18, "pinch_general": 6}.get(args.task_profile, 3) if args.n_envs is None else args.n_envs
        args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        args.output = args.output or ROOT / "outputs" / f"supermimic-{time.time_ns()}"
        train(args)
        return
    if args.resume or args.output or args.grasp != "multi" or args.task_profile:
        parser.error("the legacy PPO entry uses its original multi-grasp task and checkpoint location")
    args.total_steps = 360448 if args.total_steps is None else args.total_steps
    args.n_envs = 24 if args.n_envs is None else args.n_envs
    args.device = args.device or "cpu"
    if not TASK_XML.exists():
        build_task_xml(TASK_XML)
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Training 3-Grasp (Pinch/Tripod/Power) Privileged Teacher PPO: n_envs={args.n_envs}, steps={args.total_steps}, device={args.device}")
    vec_env = VecMonitor(SubprocVecEnv([make_env(i, "multi") for i in range(args.n_envs)]))

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=512,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        device=args.device,
        verbose=1,
    )

    t0 = time.time()
    model.learn(total_timesteps=args.total_steps, progress_bar=False)
    elapsed = time.time() - t0
    print(f"3-Grasp Teacher PPO finished {args.total_steps} steps in {elapsed:.1f}s ({args.total_steps/elapsed:,.0f} steps/s)")

    model.save(str(CKPT_PATH))
    print(f"Saved 3-Grasp Teacher checkpoint -> {CKPT_PATH}")
    vec_env.close()

    evaluate_all_modes(model, n_episodes_per_mode=6, record_video=True)


if __name__ == "__main__":
    main()
