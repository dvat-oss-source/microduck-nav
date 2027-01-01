"""CPU physics and ONNX contract checks without any training updates."""

import sys
import torch
from mjlab.envs import ManagerBasedRlEnv
from .tasks import SKILLS, build, register
from mjlab_microduck import layout


def check(skill):
    cfg, _ = build(skill)
    cfg.scene.num_envs = 3
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (3, 65)
        assert env.action_manager.total_action_dim == 15
        if skill.endswith("_from_walk"):
            lo, hi = layout.OBS["last_action"]
            for _ in range(10):
                if env.action_manager.action.abs().sum() > 0:
                    break
                obs, _ = env.reset()
            assert env.action_manager.action.abs().sum() > 0
            torch.testing.assert_close(
                obs["actor"][:, lo:hi], env.action_manager.action
            )
        if skill == "carry_walk":
            assert (
                (env._mouth_payload_kg >= 0.01) & (env._mouth_payload_kg <= 0.04)
            ).all()
        if skill.startswith("grasp"):
            assert "mouth_payload_force" not in cfg.rewards
            assert env.grasp_index.shape == (3,)
            m = env.sim.mj_model
            mouth = [g for g in range(m.ngeom) if "/mouth_" in m.geom(g).name]
            assert 0 < len(mouth) <= 20
            assert all(m.geom_contype[g] and m.geom_conaffinity[g] for g in mouth)
        for _ in range(20):
            obs, r, *_ = env.step(torch.zeros(3, 15))
            assert torch.isfinite(r).all() and torch.isfinite(obs["actor"]).all()
        print("PASS", skill, flush=True)
    finally:
        env.close()


def check_student():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from .distill import ORDER, Student, export

    with TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "fixture.pt"
        torch.save(dict(order=ORDER, model=Student().state_dict()), checkpoint)
        export(checkpoint, Path(tmp) / "fixture.onnx")
    print("PASS multi_skill_distilled export", flush=True)


if __name__ == "__main__":
    register()
    for name in sys.argv[1:] or (*SKILLS, "multi_skill_distilled"):
        if name == "multi_skill_distilled":
            check_student()
        else:
            check(name)
