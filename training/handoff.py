"""Walking-state capture and mjlab reset. All positions are relative to env origin."""

import argparse
import os
import numpy as np
import torch
from mjlab_microduck import layout
from mjlab_microduck.tasks import mdp

WIDTHS = dict(root=7, velocity=6, q=15, dq=15, last=15, previous=15, foot=2)


def load(path, device):
    with np.load(path, allow_pickle=False) as src:
        if tuple(src["joints"]) != layout.JOINT_NAMES:
            raise ValueError("Wrong servo order")
        n = len(src["root"])
        data = {}
        for key, width in WIDTHS.items():
            x = src[key]
            if not n or x.shape != (n, width) or not np.isfinite(x).all():
                raise ValueError(f"Invalid handoff bank field {key}")
            data[key] = torch.tensor(x, device=device, dtype=torch.float32)
        if not torch.allclose(
            data["root"][:, 3:].norm(dim=1), torch.ones(n, device=device), atol=0.001
        ):
            raise ValueError("Invalid root orientation")
        return data


class Handoff:
    def __init__(self, cfg, env):
        self.env = env
        self.bank = load(
            os.environ.get("DUCK_BANK", "training/banks/walk.npz"), env.device
        )
        self.pending = None
        # Forward speed of each bank row in its own heading frame.
        w, x, y, z = self.bank["root"][:, 3:].T
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        vx, vy = self.bank["velocity"][:, 0], self.bank["velocity"][:, 1]
        self.forward = vx * yaw.cos() + vy * yaw.sin()

    def __call__(
        self, env, env_ids, force_mid_stride=False, fast_fraction=0.0, fast_speed=0.25
    ):
        # force_mid_stride is for training.evaluate only. Training keeps the reset mix.
        mix = min(0.9, 0.7 + 0.2 * env.common_step_counter / 100000)
        draw = torch.rand(len(env_ids), device=env.device)  # drawn even if forced
        ids = env_ids if force_mid_stride else env_ids[draw < mix]
        rows = torch.randint(len(self.bank["root"]), (len(ids),), device=env.device)
        if fast_fraction:
            if not 0.0 <= fast_fraction <= 1.0:
                raise ValueError("fast_fraction must be between 0 and 1")
            fast = torch.nonzero(self.forward > fast_speed).flatten()
            if not len(fast):
                raise ValueError(f"No handoff bank rows exceed fast_speed={fast_speed}")
            again = fast[torch.randint(len(fast), (len(ids),), device=env.device)]
            swap = torch.rand(len(ids), device=env.device) < fast_fraction
            rows = torch.where(swap, again, rows)
        bank = {k: v[rows] for k, v in self.bank.items()}
        self.pending = ids, bank
        if not hasattr(env, "handoff_row"):  # bank row per env, -1 = not from the bank
            env.handoff_row = torch.full((env.num_envs,), -1, device=env.device)
        env.handoff_row[env_ids] = -1
        env.handoff_row[ids] = rows
        if not len(ids):
            return
        robot = env.scene["robot"]
        root = bank["root"].clone()
        root[:, :3] += env.scene.env_origins[ids]
        robot.write_root_link_pose_to_sim(root, ids)
        robot.write_root_link_velocity_to_sim(bank["velocity"], ids)
        robot.write_joint_state_to_sim(bank["q"], bank["dq"], env_ids=ids)

    def reset(self, env_ids=None):
        # EventManager.reset follows ActionManager.reset and the normal ball reset.
        if self.pending is None:
            return
        ids, b = self.pending
        self.pending = None
        if not len(ids):
            return
        env = self.env
        env.action_manager.action[ids] = b["last"]
        env.action_manager.prev_action[ids] = b["previous"]
        mdp.reset_action_history(env, ids)
        # Rate caches take the bank previous action, so the first rate delta is last - previous.
        for name, joints in (("_prev_leg_actions", layout.LEGS), ("_prev_neck_actions", layout.NECK)):
            if not hasattr(env, name):
                setattr(env, name, env.action_manager.action[:, list(joints)].clone())
            getattr(env, name)[ids] = b["previous"][:, list(joints)]
        if "ball" in env.scene.entities:
            direction = mdp._ball_kick_dir(env)[ids, :2]
            pose = torch.zeros(len(ids), 7, device=env.device)
            pose[:, :3] = env.scene.env_origins[ids]
            pose[:, :2] += (
                b["foot"]
                + direction * 0.09
                + 0.01 * (2 * torch.rand_like(direction) - 1)
            )
            pose[:, 2] += 0.035
            pose[:, 3] = 1
            env.scene["ball"].write_root_link_pose_to_sim(pose, ids)


def teacher(path):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (inp,) = session.get_inputs()
    out = session.get_outputs()[0]
    dims = inp.shape[-1], out.shape[-1]
    if dims not in ((61, 14), (65, 15)):
        raise ValueError(f"Unsupported teacher layout {dims}")

    def act(obs):
        x = obs.detach().cpu().numpy()
        if dims[0] == 61:
            x = x[:, layout.legacy_obs_index()]

        def infer(batch):
            return session.run([out.name], {inp.name: batch})[0]

        a = (
            np.concatenate([infer(row[None]) for row in x])
            if inp.shape[0] == 1
            else infer(x)
        )
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite action")
        if dims[1] == 14:
            a = np.insert(a, layout.MOUTH, 0.0, axis=1)
        return torch.as_tensor(a, device=obs.device, dtype=torch.float32)

    return act


def capture(model, path, count, device):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab_microduck.tasks import make_microduck_velocity_env_cfg

    act = teacher(model)
    cfg = make_microduck_velocity_env_cfg(play=True)
    cfg.scene.num_envs = 16
    cmd = cfg.commands["twist"]
    cmd.ranges.lin_vel_x = (0.08, 0.32)
    cmd.ranges.lin_vel_y = (-0.04, 0.04)
    cmd.ranges.ang_vel_z = (-0.35, 0.35)
    cmd.rel_heading_envs = cmd.rel_turn_in_place_envs = cmd.rel_standing_envs = 0.0
    env = ManagerBasedRlEnv(cfg, device=device)
    chunks = {k: [] for k in WIDTHS}
    try:
        robot = env.scene["robot"]
        mdp._servo_joint_ids(env, robot)
        foot = robot.site_names.index("right_foot")
        obs, _ = env.reset()
        total = 0
        for _ in range(max(500, count * 2)):
            obs, _, done, timeout, _ = env.step(act(obs["actor"]))
            d = robot.data
            ok = (
                ~(done | timeout)
                & (env.episode_length_buf > 25)
                & (d.projected_gravity_b[:, 2] < -0.94)
                & (d.root_link_lin_vel_b[:, 0] > 0.04)
            )
            if not ok.any():
                continue
            root = d.root_link_pose_w.clone()
            root[:, :3] -= env.scene.env_origins
            state = dict(
                root=root,
                velocity=d.root_link_vel_w,
                q=d.joint_pos,
                dq=d.joint_vel,
                last=env.action_manager.action,
                previous=env.action_manager.prev_action,
                foot=(d.site_pos_w[:, foot] - env.scene.env_origins)[:, :2],
            )
            for key, x in state.items():
                chunks[key].append(x[ok].cpu().numpy())
            total += int(ok.sum())
            if total >= count:
                break
        if total < count:
            raise RuntimeError(f"Only {total} stable walking frames, check teacher")
        np.savez_compressed(
            path,
            joints=layout.JOINT_NAMES,
            **{k: np.concatenate(v)[:count] for k, v in chunks.items()},
        )
        load(path, "cpu")
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("path")
    p.add_argument("--count", type=int, default=20000)
    p.add_argument("--device", default="cpu")
    capture(**vars(p.parse_args()))
