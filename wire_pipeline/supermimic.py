"""Short-horizon differentiable world-model training from MuJoCo transitions."""
from collections import deque
from pathlib import Path
import hashlib
import json
import os
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from wire_pipeline.env import JOINT_PROFILES, PARALLEL_PROFILES, ACTUATOR_ORDER, DualDH116WireEnv, GRASP_MODES, MODE_FINGER_MASK, PRIORS_JSON
from wire_pipeline import init1_task, pinch_geometry
from wire_pipeline.scene_builder import NOMINAL_WIRE_EI, WIRE_LENGTH_M

HORIZON = 4
VERSION = "dh116-mujoco-supermimic-v1"
INIT1_VERSION = "dh116-mujoco-supermimic-init1-v1"
PINCH_GENERAL_VERSION = "dh116-mujoco-supermimic-pinch-general-v1"
VERSIONS = {"joint_retention": "dh116-mujoco-joint-retention-v1", "power_retention": "dh116-mujoco-power-retention-v1", "joint_parallel": "dh116-mujoco-supermimic-joint-parallel-v1",
            "power_parallel": "dh116-mujoco-supermimic-power-parallel-v1", "joint_wrap": "dh116-mujoco-supermimic-joint-wrap-v1",
            "power_wrap": "dh116-mujoco-supermimic-power-wrap-v1", "joint": "dh116-mujoco-supermimic-joint-v1", "grasp_lift": VERSION, "init1": INIT1_VERSION, "pinch_general": PINCH_GENERAL_VERSION,
            "power_sequential": "dh116-mujoco-supermimic-power-sequential-v1"}


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 256), nn.ELU(), nn.Linear(256, 256),
                         nn.ELU(), nn.Linear(256, outputs))


class Learner:
    def __init__(self, teacher, state_size, gamma):
        self.teacher = teacher
        self.device = next(teacher.parameters()).device
        self.gamma = gamma
        self.world = mlp(state_size + teacher.masks.shape[-1], state_size + 2).to(self.device)
        self.value = mlp(state_size, 1).to(self.device)
        self.actor_params = list(teacher.parameters())
        self.world_opt = torch.optim.Adam(self.world.parameters(), lr=3e-4)
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=3e-4)
        self.actor_opt = torch.optim.Adam(self.actor_params, lr=1e-4)
        self.replay = deque(maxlen=8)
        self.center = self.scale = None

    def append(self, block):
        # One block is [time, fixed lane, feature]. Never join adjacent blocks.
        self.replay.append({k: v.detach().cpu() for k, v in block.items()})
        if self.center is None:
            data = torch.cat((block["state"], block["next_state"])).reshape(-1, block["state"].size(-1))
            self.center = data.mean(0).to(self.device)
            self.scale = data.std(0, unbiased=False).clamp_min(0.05).to(self.device)

    def sample(self, length, batch_size):
        block = self.replay[int(torch.randint(len(self.replay), ()))]
        times, lanes = block["state"].shape[:2]
        start = torch.randint(times - length + 1, (batch_size,))
        lane = torch.randint(lanes, (batch_size,))
        if self.teacher.task_profile in JOINT_PROFILES:
            # Collection lanes repeat Pinch / Tripod / Power. Allocate each minibatch
            # evenly, rotating which mode receives the remainder.
            modes = (torch.arange(batch_size) + torch.randint(3, ())) % 3
            lane = 3 * torch.randint(lanes // 3, (batch_size,)) + modes
        t = start[None, :] + torch.arange(length)[:, None]
        return {k: v[t, lane].to(self.device) for k, v in block.items()}

    def normalize(self, state):
        return (state - self.center) / self.scale

    def predict(self, state, action):
        out = self.world(torch.cat((state, action), dim=-1))
        following = state + out[:, :-2]
        if self.teacher.task_profile in JOINT_PROFILES:
            # Mode and cable material are constant along a differentiable rollout.
            end = self.teacher.obs_size
            following = torch.cat((following[:, :end-35], state[:, end-35:end-32],
                                   following[:, end-32:end-29], state[:, end-29:end-26],
                                   following[:, end-26:-3], state[:, -3:]), dim=-1)
        elif self.teacher.task_profile == "pinch_general":
            following = torch.cat((following[:, :-3], state[:, -3:]), dim=-1)
        return following, out[:, -2], out[:, -1]

    @staticmethod
    def step_optimizer(loss, optimizer, params):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()

    def update(self, steps=16, batch_size=128):
        for _ in range(steps):
            seq = self.sample(HORIZON, batch_size)
            state = self.normalize(seq["state"][0])
            alive = torch.ones_like(seq["reward"][0])
            total = count = 0
            for t in range(HORIZON):
                state, reward, terminal = self.predict(state, seq["action"][t])
                target = self.normalize(seq["next_state"][t])
                dynamics = F.smooth_l1_loss(state, target, reduction="none").mean(-1)
                reward_loss = F.smooth_l1_loss(reward, seq["reward"][t], reduction="none")
                end_loss = F.binary_cross_entropy_with_logits(terminal, seq["terminal"][t].float(), reduction="none")
                total = total + ((dynamics + reward_loss + end_loss) * alive).sum()
                count = count + alive.sum()
                alive = alive * (~seq["done"][t])
            world_loss = total / count
            self.step_optimizer(world_loss, self.world_opt, self.world.parameters())

        row = {k: v[0] for k, v in self.sample(1, batch_size).items()}
        start = self.normalize(row["state"])
        with torch.no_grad():
            bootstrap = self.value(self.normalize(row["next_state"])).squeeze(-1)
            target = row["reward"] + self.gamma * (~row["terminal"]) * bootstrap
        value_loss = F.smooth_l1_loss(self.value(start).squeeze(-1), target)
        self.step_optimizer(value_loss, self.value_opt, self.value.parameters())

        # Gradients pass through model inputs while the fitted parameters stay fixed.
        self.world.requires_grad_(False)
        self.value.requires_grad_(False)
        try:
            state = start
            weight = torch.ones_like(target)
            returns = torch.zeros_like(target)
            for _ in range(HORIZON):
                raw = state * self.scale + self.center
                action = self.teacher.constrain_action(self.teacher(raw) * row["mask"], raw)
                state, reward, terminal = self.predict(state, action)
                returns = returns + weight * reward
                weight = weight * self.gamma * torch.sigmoid(-terminal)
            actor_loss = -(returns + weight * self.value(state).squeeze(-1)).mean()
            self.step_optimizer(actor_loss, self.actor_opt, self.actor_params)
        finally:
            self.world.requires_grad_(True)
            self.value.requires_grad_(True)
        return dict(world_loss=world_loss.item(), value_loss=value_loss.item(), actor_loss=actor_loss.item())

    def state_dict(self):
        parts = ("world", "value", "world_opt", "value_opt", "actor_opt")
        return dict(center=self.center, scale=self.scale, replay=list(self.replay),
                    **{key: getattr(self, key).state_dict() for key in parts})

    def load_state_dict(self, state):
        for key in ("world", "value", "world_opt", "value_opt", "actor_opt"):
            getattr(self, key).load_state_dict(state[key])
        self.center, self.scale = (state[k].to(self.device) for k in ("center", "scale"))
        self.replay.extend(state["replay"])


def mode_mask(mode, task_profile="grasp_lift"):
    if task_profile in JOINT_PROFILES:
        if task_profile in ("joint_wrap", "joint_parallel", "joint_retention") and mode == "power":
            return mode_mask(mode, "power_wrap")
        task_profile = {"pinch": "pinch_general", "tripod": "init1", "power": "power_sequential"}[mode]
    if task_profile == "power_sequential":
        return np.concatenate((np.tile(MODE_FINGER_MASK[mode], 2), np.ones(6), np.zeros(6))).astype(np.float32)
    if task_profile == "pinch_general":
        return np.concatenate((np.tile(MODE_FINGER_MASK[mode], 2), np.ones(6), [1, 0, 0, 1, 0, 0])).astype(np.float32)
    if task_profile in ("init1", "power_wrap", "power_parallel", "power_retention"):
        return np.concatenate((np.tile(MODE_FINGER_MASK[mode], 2), [0, 0, 1, 0, 0, 1], np.zeros(6))).astype(np.float32)
    hand = np.concatenate(([0, 0, 1, 0], MODE_FINGER_MASK[mode]))
    return np.tile(hand, 2).astype(np.float32)


class Teacher(nn.Module):
    def __init__(self, obs_size, task_profile="grasp_lift"):
        super().__init__()
        self.obs_size = obs_size
        self.task_profile = task_profile
        masks = np.stack([mode_mask(mode, task_profile) for mode in GRASP_MODES])
        self.actor = mlp(obs_size, masks.shape[-1])
        self.register_buffer("masks", torch.from_numpy(masks))

    def forward(self, state):
        return self.actor(state[..., :self.obs_size]).tanh()

    def constrain_action(self, action, state):
        if self.task_profile in ("power_wrap", "joint_wrap", *PARALLEL_PROFILES):
            end = self.obs_size
            offset = 37 if self.task_profile in JOINT_PROFILES else 34
            closed = state[..., end-offset:end-offset+2] > .5
            ready = state[..., end-30:end-29] > .5
            lower = -.6 if self.task_profile in PARALLEL_PROFILES else 0.
            fingers = [action[..., 6*h:6*h+6].clamp(lower, .6) * closed[..., h:h+1] for h in range(2)]
            wrists = []
            for h, start in enumerate((12, 15)):
                dz = action[..., start+2:start+3]
                wrists.extend([torch.zeros_like(action[..., start:start+2]),
                               torch.where(ready, dz, dz.clamp(-.7, 0) * ~closed[..., h:h+1])])
            wrap_action = torch.cat((*fingers, *wrists, torch.zeros_like(action[..., 18:])), dim=-1)
            action = torch.where(state[..., end-27:end-26] > .5, wrap_action, action)
        if self.task_profile in JOINT_PROFILES:
            end = self.obs_size
            pinch, tripod, power = (state[..., end-29:end-26] > .5).split(1, dim=-1)
            left, right, lift = (state[..., end-32:end-29] > .5).split(1, dim=-1)
            if self.task_profile in ("joint_parallel", "joint_retention"):
                left, right = left & ~(power & lift), right & ~(power & lift)
            else:
                left, right = left & ~(power & (right | lift)), right & ~(power & (left | lift))
            dz = ((action[..., 14:15] + action[..., 17:18]) * .5).clamp_min(0)
            wrists = []
            for start, search in ((12, left), (15, right)):
                translation = torch.cat((action[..., start:start+2] * search,
                    torch.where(lift, dz, action[..., start+2:start+3] * search * ~tripod)), dim=-1)
                norm = torch.linalg.vector_norm(translation, dim=-1, keepdim=True).clamp_min(1)
                wrists.append(torch.where(pinch, translation / norm, translation))
            return torch.cat((action[..., :6] * left, action[..., 6:12] * right, *wrists,
                              action[..., 18:21] * left, action[..., 21:] * right), dim=-1)
        if self.task_profile in ("power_sequential", "power_wrap", "power_parallel", "power_retention"):
            left, right, ready = (state[..., self.obs_size-32:self.obs_size-29] > .5).split(1, dim=-1)
            if self.task_profile in ("power_parallel", "power_retention"):
                left, right = left & ~ready, right & ~ready
            else:
                left, right = left & ~ready & ~right, right & ~ready & ~left
            dz = ((action[..., 14:15] + action[..., 17:18]) * .5).clamp_min(0)
            wrists = []
            for start, search in ((12, left), (15, right)):
                wrists += [action[..., start:start+2] * search, torch.where(ready, dz, action[..., start+2:start+3] * search)]
            return torch.cat((action[..., :6] * left, action[..., 6:12] * right, *wrists,
                              torch.zeros_like(action[..., 18:])), dim=-1)
        if self.task_profile != "pinch_general":
            return action
        searching = (state[..., self.obs_size - 30] < 0.5).unsqueeze(-1)
        enabled = torch.cat((searching.expand(*searching.shape[:-1], 2), torch.ones_like(searching)), dim=-1)
        left, right = action[..., 12:15] * enabled, action[..., 15:18] * enabled
        left = left / torch.linalg.vector_norm(left, dim=-1, keepdim=True).clamp_min(1)
        right = right / torch.linalg.vector_norm(right, dim=-1, keepdim=True).clamp_min(1)
        return torch.cat((action[..., :12], left, right, action[..., 18:] * searching), dim=-1)

    @torch.no_grad()
    def predict(self, observation, deterministic=True):
        obs = torch.as_tensor(observation, device=self.masks.device, dtype=torch.float32)
        if obs.shape[-1] != self.obs_size:
            raise ValueError("MuJoCo Teacher observation schema differs")
        # Last fields in get_privileged_obs are mode(3), prior(6), previous action(20).
        mode = obs[..., -29:-26].argmax(-1)
        action = self(obs)
        if not deterministic:
            action = (action + 0.15 * torch.randn_like(action)).clamp(-1, 1)
        return self.constrain_action(action * self.masks[mode], obs).cpu().numpy(), None


def world_state(env, obs, info):
    if env.retention_task:
        pad_loads = env.retention.finger_geometry.ravel()
        interval = [float("power_enclosed" in info), float(env.retention.on_support),
                    env.hold_ticks / 480., env.retention.depth, env.retention.peak_penetration]
    else:
        contacts = env._detect_grasp_contacts()
        pad_loads = [np.linalg.norm(force) for side in ("left", "right")
                     for force in contacts[side]["tip_normals"].values()]
        fields = ("support_load_n", "unsupported_hold_seconds", "slip_mm", "slip_valid")
        interval = [float("support_load_n" in info)]
        interval.extend(float(info.get(key, 0)) for key in fields)
    extra = (env.current_ctrl, env.data.cvel[env.wire_body_ids].ravel(), pad_loads, interval)
    if env.init1:
        latched = env.latched_fingers if env.latched_fingers is not None else np.zeros((2, 6))
        extra += (latched.ravel(), [env.course.ticks, env.course.peak, float(env.course.scored)])
    if env.joint_training:
        extra += (env.pregrasp_ctrl if env.pinch_general else np.zeros(6),
                  env.cable_case.context if env.pinch_general else [1., 1., 1.])
    elif env.pinch_general:
        extra += (env.pregrasp_ctrl, env.cable_case.context)
    state = np.concatenate((obs, *extra)).astype(np.float32)
    if not np.isfinite(state).all():
        raise ValueError("non-finite MuJoCo observation or contact measurement")
    return state


def save_checkpoint(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(data, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_teacher(path, device="cpu"):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    profile = next((name for name, version in VERSIONS.items() if version == packet.get("version")), None)
    actuators = ACTUATOR_ORDER if profile == "grasp_lift" else init1_task.ACTION_ORDER
    if profile is None or packet["actuators"] != actuators:
        raise ValueError("expected a SuperMimic checkpoint for the MuJoCo DH116 actuator layout")
    teacher = Teacher(packet["obs_size"], profile).to(device)
    teacher.load_state_dict(packet["actor"])
    return teacher.eval(), packet


def evaluate(teacher, modes, episodes, seed, cable_cases=None):
    if teacher.task_profile in JOINT_PROFILES:
        rows = []
        for mode in modes:
            cases = (pinch_geometry.TRAIN_CASES[0], *pinch_geometry.HELD_OUT_CASES) if mode == "pinch" else (None,)
            for case in cases:
                orders = init1_task.HANDS if mode == "power" and teacher.task_profile not in PARALLEL_PROFILES else (None,)
                for first in orders:
                    rows.extend(evaluate_case(teacher, [mode], episodes, seed, case, first))
        return rows
    if cable_cases is None:
        cable_cases = pinch_geometry.HELD_OUT_CASES if teacher.task_profile == "pinch_general" else (None,)
    return [row for case in cable_cases for row in evaluate_case(teacher, modes, episodes, seed, case)]


def evaluate_case(teacher, modes, episodes, seed, cable_case, first=None):
    env = DualDH116WireEnv(grasp_mode=modes[0] if teacher.task_profile in JOINT_PROFILES else "multi",
                           task_profile=teacher.task_profile, cable_case=cable_case)
    rows = []
    try:
        for mode in modes:
            for ep in range(episodes):
                if env.init1:
                    env.courses[mode] = init1_task.GraspCourse()
                options = {"grasp_mode": mode}
                if env.power_reach and not env.parallel_power:
                    options["first_hand"] = first or init1_task.HANDS[ep % 2]
                obs, _ = env.reset(seed=seed + ep, options=options)
                if env.joint_training:
                    if env.retention_task:
                        env.retention.contact_geometry(env.data)
                        start_supported = env.retention.on_support
                    else:
                        start_supported = env._external_load() > init1_task.SUPPORT_LIMIT
                    peak_pads = dict.fromkeys(init1_task.HANDS, 0)
                    exploration = dict.fromkeys(init1_task.HANDS, 0)
                peak = 0.0
                contact_steps = 0
                left_contact_steps = right_contact_steps = clamp_ticks = 0
                left_clean = right_clean = 0
                best_left = best_right = 0.
                peak_clean = 0.
                hold_s = 0.0
                for step in range(1, env.max_steps + 1):
                    action, _ = teacher.predict(obs)
                    if env.joint_training and env.power_reach:
                        held = env.power_sequence.held.copy()
                        before = env.current_ctrl.copy()
                    obs, _, term, trunc, info = env.step(action)
                    if env.joint_training:
                        for h, side in enumerate(init1_task.HANDS):
                            pads = info[f"{side}_pad_loads_n"]
                            peak_pads[side] = max(peak_pads[side], sum(float(n) > init1_task.MIN_PAD_LOAD for n in pads.values()))
                            if env.power_reach and held[h] and not held[1-h]:
                                other = slice(10*(1-h), 10*(2-h))
                                exploration[side] += int(np.any(before[other] != env.current_ctrl[other]))
                    peak = max(peak, info["lift_cm"])
                    contact_steps += info["mode_compliant"]
                    left_contact_steps += info["left_contact"]
                    right_contact_steps += info["right_contact"]
                    if env.pinch_general:
                        left_clean += info["left_clean_pinch"]
                        right_clean += info["right_clean_pinch"]
                        best_left = max(best_left, info["left_pinch_geometry"]["score"])
                        best_right = max(best_right, info["right_pinch_geometry"]["score"])
                        if info["clamp_ticks"] >= init1_task.DWELL_TICKS and not info["wire_on_supports"]:
                            peak_clean = max(peak_clean, info["lift_cm"])
                    clamp_ticks = max(clamp_ticks, info.get("clamp_ticks", 0))
                    hold_s = max(hold_s, info["unsupported_hold_seconds"])
                    if term or trunc:
                        break
                rows.append(dict(grasp=mode, seed=seed + ep, steps=step, success=bool(info["success"]),
                                 mode_compliant_steps=int(contact_steps), max_lift_cm=peak,
                                 left_loaded_steps=int(left_contact_steps), right_loaded_steps=int(right_contact_steps),
                                 max_clamp_ticks=clamp_ticks, max_unsupported_hold_s=hold_s))
                if env.joint_training:
                    rows[-1].update(start_on_support=start_supported, success=bool(start_supported and info["success"]),
                                    peak_simultaneous_pads=peak_pads, max_compliant_net_lift_cm=100 * env.best_carry_lift,
                                    max_clamp_ticks=env.best_carry_grip,
                                    max_unsupported_hold_s=env.best_carry_hold / 480)
                if env.power_reach:
                    seq = env.power_sequence
                    if env.joint_training:
                        rows[-1]["other_hand_motion_steps_while_held"] = exploration
                    rows[-1].update(first_hand=options.get("first_hand"), first_held=seq.first_held,
                                    longest_solo_hold_s=dict(zip(init1_task.HANDS, [n / 480 for n in seq.best_solo])),
                                    grip_losses=dict(zip(init1_task.HANDS, seq.losses)))
                if env.pinch_general:
                    rows[-1].update(cable_case=cable_case.name, left_clean_steps=left_clean, right_clean_steps=right_clean,
                                    left_best_geometry=best_left, right_best_geometry=best_right,
                                    clean_bilateral_dwell=clamp_ticks >= init1_task.DWELL_TICKS, max_clean_lift_cm=peak_clean)
    finally:
        env.close()
    return rows


def train(args):
    if min(args.updates, args.n_envs, args.eval_episodes) < 1 or args.windows < HORIZON:
        raise ValueError("positive updates, environments and evaluation episodes; at least four windows")
    modes = list(GRASP_MODES) if args.grasp == "multi" else [args.grasp]
    joint = args.task_profile in JOINT_PROFILES
    if joint and (args.grasp != "multi" or args.n_envs % 3):
        raise ValueError("joint training uses --grasp multi and equal lane counts per grasp (3, 6, 9, ... total)")
    in_init1 = args.task_profile != "grasp_lift"
    in_pinch_general = args.task_profile == "pinch_general"
    if in_pinch_general and args.grasp != "pinch":
        raise ValueError("pinch_general requires --grasp pinch")
    version = VERSIONS[args.task_profile]
    actuators = init1_task.ACTION_ORDER if in_init1 else ACTUATOR_ORDER
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    envs = []
    torch.manual_seed(args.seed)
    episode = [0] * args.n_envs

    def restart(i, update):
        serial = i + args.n_envs * episode[i]
        mode = envs[i].grasp_mode_cfg if joint else modes[serial % len(modes)]
        visit = i // 3 + episode[i]
        if joint and mode == "pinch":
            case = pinch_geometry.TRAIN_CASES[visit % len(pinch_geometry.TRAIN_CASES)]
            if envs[i].cable_case != case:
                replacement = DualDH116WireEnv(task_profile=args.task_profile, grasp_mode=mode, cable_case=case)
                replacement.courses = envs[i].courses
                envs[i].close()
                envs[i] = replacement
        episode[i] += 1
        options = {"grasp_mode": mode}
        if joint and mode == "power" and not envs[i].parallel_power:
            options["first_hand"] = init1_task.HANDS[visit % 2]
        elif args.task_profile in ("power_sequential", "power_wrap"):
            options["first_hand"] = init1_task.HANDS[serial % 2]
        if envs[i].pinch_general:
            options["pose_noise"] = min(1., 0.15 + update * 0.017)
        return envs[i].reset(seed=args.seed + serial, options=options)

    try:
        for index in range(args.n_envs):
            case = pinch_geometry.TRAIN_CASES[index % len(pinch_geometry.TRAIN_CASES)] if in_pinch_general else None
            mode = GRASP_MODES[index % 3] if joint else "multi"
            if joint and mode == "pinch":
                case = pinch_geometry.TRAIN_CASES[(index // 3) % len(pinch_geometry.TRAIN_CASES)]
            envs.append(DualDH116WireEnv(grasp_mode=mode, task_profile=args.task_profile, cable_case=case))
        obs_size = envs[0].observation_space.shape[0]
        # Bind the checkpoint to the compiled physical model, including meshes, and the prior.
        import mujoco
        def model_sha(env):
            binary = np.zeros(mujoco.mj_sizeModel(env.model), dtype=np.uint8)
            mujoco.mj_saveModel(env.model, None, binary)
            return hashlib.sha256(binary).hexdigest()

        recipe = dict(modes=modes, windows=args.windows, n_envs=len(envs), seed=args.seed,
                      mujoco=mujoco.__version__, physics_hz=480, control_hz=60,
                      model_sha256=model_sha(envs[0]),
                      priors_sha256=hashlib.sha256(PRIORS_JSON.read_bytes()).hexdigest())
        if args.task_profile in ("joint_retention", "power_retention"):
            from wire_pipeline import power_retention
            recipe["power_physics_hz"] = 1920
            recipe["retention_sha256"] = hashlib.sha256(Path(power_retention.__file__).read_bytes()).hexdigest()
        if in_init1:
            recipe.update(task_profile=args.task_profile, nominal_wire_ei=NOMINAL_WIRE_EI, wire_length_m=WIRE_LENGTH_M,
                          reference_sha256=hashlib.sha256(init1_task.REFERENCE_PATH.read_bytes()).hexdigest())
        if joint:
            carry_path = init1_task.REFERENCE_PATH.with_name("carry113_mujoco.json")
            recipe.update(carry_sha256=hashlib.sha256(carry_path.read_bytes()).hexdigest(),
                          pinch_geometry_sha256=hashlib.sha256(Path(pinch_geometry.__file__).read_bytes()).hexdigest(),
                          lane_modes=[e.grasp_mode_cfg for e in envs], lane_models=[model_sha(e) for e in envs])
        if args.task_profile in ("power_sequential", "power_wrap"):
            carry_path = init1_task.REFERENCE_PATH.with_name("carry113_mujoco.json")
            recipe["power_pose_sha256"] = hashlib.sha256(json.dumps(
                json.loads(carry_path.read_text())["grasps"]["power"], sort_keys=True).encode()).hexdigest()
        if args.task_profile in ("power_wrap", "joint_wrap", *PARALLEL_PROFILES):
            recipe["palm_wrap_sha256"] = hashlib.sha256(
                init1_task.REFERENCE_PATH.with_name("power_palm_wrap.json").read_bytes()).hexdigest()
        if in_pinch_general:
            recipe.update(cable_cases=[env.cable_case.name for env in envs], cable_model_sha256=[model_sha(env) for env in envs],
                          pinch_geometry_sha256=hashlib.sha256(Path(pinch_geometry.__file__).read_bytes()).hexdigest())
        teacher = Teacher(obs_size, args.task_profile).to(args.device)
        completed = 0
        if args.resume:
            teacher, packet = load_teacher(args.resume, args.device)
            if packet["recipe"] != recipe or not 0 < packet["updates"] < args.updates:
                raise ValueError("resume requires the same task, seed, sampling settings and a larger update target")
            completed = packet["updates"]
            episode = list(packet["next_episode"])
            if in_init1:
                for env, courses in zip(envs, packet["courses"], strict=True):
                    env.courses = {mode: init1_task.GraspCourse(level=level, streak=streak)
                                   for mode, (level, streak) in courses.items()}
        current = [restart(i, completed) for i in range(len(envs))]
        width = len(world_state(envs[0], *current[0]))
        learner = Learner(teacher, width, 0.995)
        if args.resume:
            learner.load_state_dict(packet["learner"])
            torch.set_rng_state(packet["cpu_rng"])
            if teacher.masks.is_cuda and packet["cuda_rng"] is not None:
                torch.cuda.set_rng_state(packet["cuda_rng"], teacher.masks.device)
        for update in range(completed + 1, args.updates + 1):
            samples = []
            for _ in range(args.windows):
                observations = np.stack([obs for obs, _ in current])
                actions, _ = teacher.predict(observations, deterministic=False)
                lanes = []
                for i, env in enumerate(envs):
                    state = world_state(env, *current[i])
                    mask = mode_mask(env.active_mode, args.task_profile)
                    obs, reward, term, trunc, info = env.step(actions[i])
                    next_state = world_state(env, obs, info)
                    lanes.append(dict(state=state, action=actions[i], mask=mask, next_state=next_state,
                                      reward=np.float32(reward), terminal=term, done=term or trunc))
                    current[i] = restart(i, update) if term or trunc else (obs, info)
                samples.append({k: np.stack([lane[k] for lane in lanes]) for k in lanes[0]})
            block = {k: torch.from_numpy(np.stack([row[k] for row in samples])) for k in samples[0]}
            learner.append(block)
            metrics = dict(update=update, native_transitions=args.windows * len(envs),
                           native_mean_reward=float(block["reward"].mean()), **learner.update())
            if joint:
                metrics["transitions_by_grasp"] = {mode: args.windows * (args.n_envs // 3) for mode in modes}
            courses = {}
            if in_init1:
                courses["courses"] = [{mode: (c.level, c.streak) for mode, c in env.courses.items()} for env in envs]
                metrics["course_levels"] = [env.course.level + 1 for env in envs]
            print(json.dumps(metrics, allow_nan=False), flush=True)
            with (out / "training.jsonl").open("a") as log:
                log.write(json.dumps(metrics, allow_nan=False) + "\n")
            save_checkpoint(out / "latest.pt", dict(
                version=version, actuators=actuators, obs_size=obs_size, actor=teacher.state_dict(),
                learner=learner.state_dict(), recipe=recipe, updates=update, next_episode=episode,
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(teacher.masks.device) if teacher.masks.is_cuda else None,
                **courses,
            ))
        results = evaluate(teacher, modes, args.eval_episodes, args.seed + 1000000)
        (out / "evaluation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        if joint:
            summary = {mode: dict(successes=sum(r["success"] for r in results if r["grasp"] == mode),
                                  episodes=sum(r["grasp"] == mode for r in results)) for mode in modes}
            (out / "evaluation_by_grasp.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"MuJoCo evaluation: {sum(r['success'] for r in results)} / {len(results)} successes; {out}")
    finally:
        for env in envs:
            env.close()


