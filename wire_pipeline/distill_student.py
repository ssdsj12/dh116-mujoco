#!/usr/bin/env python3
"""
Distill 3-Grasp (Pinch / Tripod / Power) Privileged Teacher -> Multi-Mode Stereo-RGB Student
via Offline BC + Online DAgger on A100 (EGL).

Student inputs ONLY:
  - stereo_left RGB (640x480)
  - stereo_right RGB (640x480)
  - proprio (43-dim: 20 joint pos + 20 last action + 3-dim grasp mode one-hot; NO wire truth!)
"""

import argparse
import os
import pathlib
import tempfile
import time
import zlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import imageio.v2 as imageio
from PIL import Image
from stable_baselines3 import PPO

from wire_pipeline.scene_builder import STEREO_WH
from wire_pipeline.env import DualDH116WireEnv, GRASP_MODES
from wire_pipeline.init1_task import DWELL_TICKS
from wire_pipeline.pinch_geometry import TRAIN_CASES, HELD_OUT_CASES

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEACHER_CKPT = ROOT / "checkpoints/teacher_3grasp_ppo.zip"
STUDENT_CKPT = ROOT / "checkpoints/student_3grasp_stereo.pt"
OUT_DIR = ROOT / "outputs"


class StereoVisualEncoder(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(64 * 4, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class StereoStudentPolicy(nn.Module):
    def __init__(self, proprio_dim: int = 43, action_dim: int = 20):
        super().__init__()
        self.encoder = StereoVisualEncoder(out_dim=128)
        self.trunk = nn.Sequential(
            nn.Linear(128 * 2 + proprio_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
        )
        self.action_head = nn.Sequential(
            nn.Linear(256, action_dim),
            nn.Tanh(),
        )
        self.aux_wire_head = nn.Linear(256, 6)

    def forward(self, img_l: torch.Tensor, img_r: torch.Tensor, proprio: torch.Tensor):
        fl = self.encoder(img_l)
        fr = self.encoder(img_r)
        h = self.trunk(torch.cat([fl, fr, proprio], dim=-1))
        return self.action_head(h), self.aux_wire_head(h)


def img_to_chw_uint8(img_hwc: np.ndarray) -> np.ndarray:
    width, height = STEREO_WH
    if img_hwc.shape != (height, width, 3) or img_hwc.dtype != np.uint8:
        raise ValueError(f"expected native {width}x{height} uint8 RGB, got {img_hwc.shape} {img_hwc.dtype}")
    return np.ascontiguousarray(img_hwc.transpose(2, 0, 1))


class StereoRollouts(Dataset):
    """Append lossless RGB pairs to a temporary file shared by BC and DAgger."""
    def __init__(self, stream):
        self.stream = stream
        self.records = []

    def append(self, left, right, proprio, action, aux):
        payload = zlib.compress(np.stack((left, right)), level=1)
        offset = self.stream.tell()
        self.stream.write(payload)
        self.records.append((offset, len(payload), proprio.copy(), action.copy(), aux.copy()))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        offset, size, proprio, action, aux = self.records[index]
        payload = os.pread(self.stream.fileno(), size, offset)
        width, height = STEREO_WH
        pair = np.frombuffer(bytearray(zlib.decompress(payload)), np.uint8).reshape(2, 3, height, width)
        return pair[0], pair[1], proprio, action, aux


def collect_rollouts(
    dataset: StereoRollouts,
    env: DualDH116WireEnv,
    teacher: PPO,
    student: StereoStudentPolicy | None,
    device: torch.device,
    episodes_per_mode: int,
    seed_offset: int,
    student_prob: float = 0.0,
):
    ep_idx = 0
    modes = GRASP_MODES if env.grasp_mode_cfg == "multi" else (env.grasp_mode_cfg,)
    for mode in modes:
        for _ in range(episodes_per_mode):
            options = {"grasp_mode": mode}
            if env.joint_training and mode == "power" and env.requested_profile not in ("joint_parallel", "joint_retention"):
                options["first_hand"] = ("left", "right")[(seed_offset + ep_idx) % 2]
            obs, _ = env.reset(seed=seed_offset + ep_idx, options=options)
            ep_idx += 1
            for _ in range(env.max_steps):
                img_l, img_r = env.render_stereo()
                prop = env.get_proprio()
                aux_w = env.get_aux_wire_target()
                teacher_act, _ = teacher.predict(obs, deterministic=True)

                left = img_to_chw_uint8(img_l)
                right = img_to_chw_uint8(img_r)
                dataset.append(left, right, prop, teacher_act, aux_w)

                if student is not None and np.random.rand() < student_prob:
                    with torch.no_grad():
                        tl = torch.from_numpy(left).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
                        tr = torch.from_numpy(right).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
                        tp = torch.from_numpy(prop).unsqueeze(0).to(device, dtype=torch.float32)
                        exec_act, _ = student(tl, tr, tp)
                        exec_act = exec_act.squeeze(0).cpu().numpy()
                else:
                    exec_act = teacher_act

                obs, _, term, trunc, _ = env.step(exec_act)
                if term or trunc:
                    break

def collect_training_scenes(dataset, env, teacher, student, device, episodes, seed_offset, student_prob):
    if env.joint_training:
        for mode in GRASP_MODES:
            for ep in range(episodes):
                case = TRAIN_CASES[(seed_offset + ep) % len(TRAIN_CASES)] if mode == "pinch" else None
                lane = DualDH116WireEnv(grasp_mode=mode, task_profile=env.requested_profile, cable_case=case, enable_renderer=True)
                try:
                    collect_rollouts(dataset, lane, teacher, student, device, 1, seed_offset + ep, student_prob)
                finally:
                    lane.close()
        return
    if not env.pinch_general:
        return collect_rollouts(dataset, env, teacher, student, device, episodes, seed_offset, student_prob)
    start = seed_offset % len(TRAIN_CASES)
    total, remaining = divmod(episodes, len(TRAIN_CASES))
    for index in range(min(episodes, len(TRAIN_CASES))):
        case = TRAIN_CASES[(start + index) % len(TRAIN_CASES)]
        lane = DualDH116WireEnv(task_profile="pinch_general", cable_case=case, enable_renderer=True)
        try:
            collect_rollouts(dataset, lane, teacher, student, device, total + (index < remaining),
                             seed_offset + index * episodes, student_prob)
        finally:
            lane.close()


def train_student_epochs(student, dataset, device, epochs=25, batch_size=8, lr=1e-3):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    mse = nn.MSELoss()

    student.train()
    last_a, last_w = 0.0, 0.0
    for _ in range(epochs):
        tot_a, tot_w, nb = 0.0, 0.0, 0
        for bl, br, bp, ba, bw in loader:
            bl = bl.to(device, dtype=torch.float32) / 255.0
            br = br.to(device, dtype=torch.float32) / 255.0
            bp = bp.to(device, dtype=torch.float32)
            ba = ba.to(device, dtype=torch.float32)
            bw = bw.to(device, dtype=torch.float32)

            pa, pw = student(bl, br, bp)
            la = mse(pa, ba)
            lw = mse(pw, bw)
            loss = la + 5.0 * lw

            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_a += float(la.item())
            tot_w += float(lw.item())
            nb += 1
        last_a, last_w = tot_a / max(1, nb), tot_w / max(1, nb)
    return last_a, last_w


@torch.no_grad()
def evaluate_student_all_modes(env, student, teacher, device, n_episodes_per_mode=5, tag="Student", record_video=False, output_dir=OUT_DIR):
    student.eval()
    modes = GRASP_MODES if env.grasp_mode_cfg == "multi" else (env.grasp_mode_cfg,)
    for mode in modes:
        ep_r_list, ep_lifts, ep_dual_c, ep_nf, ep_comp, aux_errs, act_mses = [], [], [], [], [], [], []
        successful = clean_dwell = 0
        frames, peak_frame, best_lift = [], None, -1.0

        for ep in range(n_episodes_per_mode):
            options = {"grasp_mode": mode}
            if env.joint_training and mode == "power" and env.requested_profile not in ("joint_parallel", "joint_retention"):
                options["first_hand"] = ("left", "right")[ep % 2]
            obs, _ = env.reset(seed=2000 + ep, options=options)
            ep_r, max_lift, dual_c, comp_s, max_nf = 0.0, 0.0, 0, 0, 0.0
            max_clamp = 0
            for _ in range(env.max_steps):
                img_l, img_r = env.render_stereo()
                prop = env.get_proprio()
                aux_gt = env.get_aux_wire_target()
                teacher_act, _ = teacher.predict(obs, deterministic=True)

                tl = torch.from_numpy(img_to_chw_uint8(img_l)).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
                tr = torch.from_numpy(img_to_chw_uint8(img_r)).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
                tp = torch.from_numpy(prop).unsqueeze(0).to(device, dtype=torch.float32)

                pa, pw = student(tl, tr, tp)
                act = pa.squeeze(0).cpu().numpy()
                pw_np = pw.squeeze(0).cpu().numpy()

                aux_errs.append(float(0.5 * (
                    np.linalg.norm(pw_np[:3] - aux_gt[:3]) + np.linalg.norm(pw_np[3:] - aux_gt[3:])
                ) * 1000.0))
                act_mses.append(float(np.mean((act - teacher_act) ** 2)))

                obs, r, term, trunc, info = env.step(act)
                ep_r += r
                max_lift = max(max_lift, info["lift_cm"])
                max_nf = max(max_nf, 0.5 * (info["left_n_fingers"] + info["right_n_fingers"]))
                if info["left_contact"] and info["right_contact"]:
                    dual_c += 1
                if info["mode_compliant"]:
                    comp_s += 1
                max_clamp = max(max_clamp, info.get("clamp_ticks", 0))

                if record_video and ep == 0:
                    ov = env.render_overview()
                    vis = ov.copy()
                    vis[8:113, 8:148] = np.array(Image.fromarray(img_l).resize((140, 105)))
                    vis[8:113, -148:-8] = np.array(Image.fromarray(img_r).resize((140, 105)))
                    frames.append(vis)
                    if info["lift_cm"] > best_lift:
                        best_lift = info["lift_cm"]
                        peak_frame = vis
                if term or trunc:
                    break

            ep_r_list.append(ep_r)
            ep_lifts.append(max_lift)
            ep_dual_c.append(dual_c / env.max_steps)
            ep_nf.append(max_nf)
            ep_comp.append(comp_s / env.max_steps)
            successful += int(info["success"])
            clean_dwell += int(max_clamp >= DWELL_TICKS)

        if record_video and frames:
            output_dir.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(str(output_dir / f"student_{mode}.mp4"), frames, fps=30)
            if peak_frame is not None:
                Image.fromarray(peak_frame).save(output_dir / f"student_{mode}_peak.png")

        print(
            f"[{tag}-{mode:6s}] Reward={np.mean(ep_r_list):7.1f} | MaxLift={np.mean(ep_lifts):5.2f} cm | "
            f"DualContact={np.mean(ep_dual_c)*100:4.1f}% | MaxFingers={np.mean(ep_nf):.2f} | "
            f"BothHandsCompliant={np.mean(ep_comp)*100:4.1f}% | "
            f"WireLocErr={np.mean(aux_errs):5.1f} mm | ActMSE={np.mean(act_mses):.4f}"
        )
        if env.pinch_general:
            print(f"[{tag}-{mode}] clean bilateral dwell {clean_dwell}/{n_episodes_per_mode}, "
                  f"full grasp {successful}/{n_episodes_per_mode}")


def evaluate_student_scenes(env, student, teacher, device, **kwargs):
    if env.joint_training:
        for mode in GRASP_MODES:
            for case in HELD_OUT_CASES if mode == "pinch" else (None,):
                lane = DualDH116WireEnv(grasp_mode=mode, task_profile=env.requested_profile, cable_case=case, enable_renderer=True)
                try:
                    label = case.name if case else mode
                    settings = {**kwargs, "tag": f"{kwargs.get('tag', 'Student')}-{label}",
                                "output_dir": kwargs.get("output_dir", OUT_DIR) / label}
                    evaluate_student_all_modes(lane, student, teacher, device, **settings)
                finally:
                    lane.close()
        return
    if not env.pinch_general:
        evaluate_student_all_modes(env, student, teacher, device, **kwargs)
        return
    for case in HELD_OUT_CASES:
        lane = DualDH116WireEnv(task_profile="pinch_general", cable_case=case, enable_renderer=True)
        try:
            settings = dict(kwargs)
            settings["tag"] = f"{kwargs.get('tag', 'Student')}-{case.name}"
            settings["output_dir"] = kwargs.get("output_dir", OUT_DIR) / case.name
            evaluate_student_all_modes(lane, student, teacher, device, **settings)
        finally:
            lane.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-eps-per-mode", type=int, default=10)
    parser.add_argument("--dagger-rounds", type=int, default=3)
    parser.add_argument("--dagger-eps-per-mode", type=int, default=5)
    parser.add_argument("--teacher", type=pathlib.Path, default=TEACHER_CKPT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.bc_eps_per_mode < 1 or args.dagger_rounds < 0 or (args.dagger_rounds and args.dagger_eps_per_mode < 1):
        parser.error("require positive rollout episode counts and non-negative DAgger rounds")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.teacher.suffix == ".pt":
        from wire_pipeline.supermimic import load_teacher
        teacher, checkpoint = load_teacher(args.teacher)
        modes = checkpoint["recipe"]["modes"]
        del checkpoint
        mode = modes[0] if len(modes) == 1 or teacher.task_profile in ("joint", "joint_wrap", "joint_parallel", "joint_retention") else "multi"
        env = DualDH116WireEnv(grasp_mode=mode, task_profile=teacher.task_profile, enable_renderer=True)
        output = args.output or args.teacher.parent / "student_stereo.pt"
        video_dir = output.parent
    else:
        teacher = PPO.load(str(args.teacher), device="cpu")
        env = DualDH116WireEnv(grasp_mode="multi", enable_renderer=True)
        output = args.output or STUDENT_CKPT
        video_dir = OUT_DIR

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=output.parent, buffering=0) as stream:
            distill(env, teacher, device, args, output, video_dir, StereoRollouts(stream))
    finally:
        env.close()


def distill(env, teacher, device, args, output, video_dir, dataset):
    student = StereoStudentPolicy(proprio_dim=43, action_dim=env.action_space.shape[0]).to(device)

    print(f"=== Phase 1: Offline BC ({args.bc_eps_per_mode} episodes per grasp) ===")
    t0 = time.time()
    collect_training_scenes(dataset, env, teacher, None, device, args.bc_eps_per_mode, seed_offset=3000, student_prob=0.0)
    print(f"Collected {len(dataset)} stereo frames in {time.time() - t0:.1f}s")
    la, lw = train_student_epochs(student, dataset, device, epochs=30, batch_size=args.batch_size, lr=1e-3)
    print(f"[After BC] action_mse={la:.5f}, aux_wire_mse={lw:.6f}")
    evaluate_student_scenes(env, student, teacher, device, n_episodes_per_mode=4, tag="BC", record_video=False)

    print(f"\n=== Phase 2: Online DAgger ({args.dagger_rounds} rounds x {args.dagger_eps_per_mode} eps/mode) ===")
    for r_idx in range(args.dagger_rounds):
        collect_training_scenes(
            dataset, env, teacher, student, device, args.dagger_eps_per_mode,
            seed_offset=4000 + r_idx * 100, student_prob=1.0
        )
        la, lw = train_student_epochs(student, dataset, device, epochs=22, batch_size=args.batch_size, lr=5e-4)
        print(f"\n--- DAgger Round {r_idx+1} (total_frames={len(dataset)}, act_mse={la:.5f}, aux_mse={lw:.6f}) ---")
        evaluate_student_scenes(
            env, student, teacher, device, n_episodes_per_mode=5,
            tag=f"DAgger-R{r_idx+1}",
            record_video=(r_idx == args.dagger_rounds - 1), output_dir=video_dir,
        )

    torch.save(student.state_dict(), output)
    print(f"Saved stereo Student checkpoint -> {output}")


if __name__ == "__main__":
    main()
