"""Tests for training.distill on synthetic demonstrations and a tiny CPU student.

Only the collect tests touch the real teacher ONNX files. They step the simulator on CPU: 20 steps of
walking, a few steps of the from-walk skills and one short walk -> deep_squat -> walk episode.

    python -m training.test_distill
"""

import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
from mjlab_microduck import layout
from . import handoff
from .distill import (
    EXCLUDED,
    ORDER,
    Student,
    check_onnx,
    collect,
    collect_changes,
    export,
    export_skill,
    fit,
    make_teacher,
    relabel,
    restore,
    save,
    select_skills,
    _load_transition,
    _sampling_pools,
    _sample_indices,
)
from .evaluate import MOUTH_IDLE, OnnxPolicy
from .handoff import teacher

TEACHER = Path(__file__).resolve().parents[1] / "models/locked/runs/finished_atlantis/walking/policy.onnx"
EXPORTS = Path(__file__).resolve().parent / "runs" / "exports"
KICK = EXPORTS / "kick_from_walk/c03_model_1998/kick_from_walk.onnx"
SQUAT = EXPORTS / "deep_squat/c10_model_1998/deep_squat.onnx"
THREE = ("walk", "kick_from_walk", "deep_squat")
ROWS = 128


def _refused(fn, *words, error=ValueError):
    """fn must raise error, and the message must hold every word."""
    try:
        fn()
    except error as exc:
        for word in words:
            assert word in str(exc), f"{word!r} is not in {exc}"
        return
    raise AssertionError("no error")


def make_datasets(root, seed=0):
    """Synthetic train and held-out files from one fixed random linear teacher."""
    rng = np.random.default_rng(1234)
    weights = rng.normal(0, 0.05, size=(65, 15))
    bias = rng.normal(0, 0.05, size=15)
    for split, offset in (("train", seed), ("heldout", seed + 500)):
        (root / split).mkdir(parents=True, exist_ok=True)
        for index, skill in enumerate(ORDER):
            r = np.random.default_rng(offset * 100 + index)
            scale = r.uniform(0.5, 4.0, size=65)
            obs = (r.normal(size=(ROWS, 65)) * scale + r.normal(size=65)).astype(np.float32)
            action = (obs @ weights + bias).astype(np.float32)
            np.savez(root / split / f"{skill}.npz", skill=np.array(skill), obs=obs, action=action)
    return root / "train", root / "heldout"


def test_order_excludes_grasp(tmp):
    assert len(ORDER) == 9 and ORDER[0] == "walk"
    assert not set(EXCLUDED) & set(ORDER)


def test_hidden_size_comes_from_the_checkpoint(tmp):
    net = Student(hidden=(32, 24, 16))
    path = tmp / "wide.pt"
    torch.save(dict(order=ORDER, model=net.state_dict()), path)
    other = Student()
    restore(path, other)
    x, c = torch.randn(4, 65), torch.eye(len(ORDER))[:4]
    assert torch.equal(net(x, c), other(x, c))


def test_normalizer_survives_save_and_restore(tmp):
    net = Student()
    with torch.no_grad():
        net.obs_mean.uniform_(-1, 1)
        net.obs_std.uniform_(0.5, 2)
    opt = torch.optim.AdamW(net.parameters())
    path = tmp / "norm.pt"
    save(path, net, opt, 2, 0.5)
    other = Student()
    restore(path, other)
    assert torch.equal(other.obs_mean, net.obs_mean)
    assert torch.equal(other.obs_std, net.obs_std)
    x, c = torch.randn(5, 65), torch.eye(len(ORDER))[:5]
    torch.testing.assert_close(other(x, c), net(x, c))


def test_resume_continues_epoch_count(tmp):
    train, held = make_datasets(tmp)
    ckpt = tmp / "run" / "student.pt"
    fit(train, ckpt, held, epochs=1, device="cpu", resume=False)
    first = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert first["epoch"] == 1
    fit(train, ckpt, held, epochs=2, device="cpu", resume=True)
    second = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert second["epoch"] == 2
    assert torch.equal(second["model"]["obs_mean"], first["model"]["obs_mean"])
    assert torch.equal(second["model"]["obs_std"], first["model"]["obs_std"])
    report = json.loads((ckpt.parent / "distill_report.json").read_text())
    assert report["epoch"] == 2 and len(report["history"]) == 1


def test_transition_frames_are_weighted_and_legacy_data_stays_uniform(tmp):
    flags = torch.tensor([True, True, False, False])
    pools = _sampling_pools(flags, 5.0)
    assert pools[2] == 5 / 6
    sampled = _sample_indices(pools, 12000)
    assert (flags[sampled].float().mean() - 5 / 6).abs() < 0.02
    legacy = _sampling_pools(torch.zeros(4, dtype=torch.bool), 5.0)
    old_rows = _sample_indices(legacy, 12000)
    assert set(old_rows.tolist()) == {0, 1, 2, 3}
    try:
        _sampling_pools(flags, 0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("transition weight below 1 was accepted")
    path = tmp / "old.npz"
    np.savez(path, skill="walk", obs=np.zeros((4, 65), np.float32), action=np.zeros((4, 15), np.float32))
    assert not _load_transition(path, "walk", 4).any()


def test_report_has_all_skills(tmp):
    train, held = make_datasets(tmp)
    ckpt = tmp / "run" / "student.pt"
    fit(train, ckpt, held, epochs=1, device="cpu", resume=False)
    report = json.loads((ckpt.parent / "distill_report.json").read_text())
    assert set(report["heldout_error"]) == set(ORDER) and len(ORDER) == 9
    assert set(report["train_error"]) == set(ORDER)
    assert all(np.isfinite(v) for v in report["heldout_error"].values())
    assert np.isfinite(report["train_loss"])


def test_exports_match_pytorch(tmp):
    net = Student()
    with torch.no_grad():
        net.obs_mean.uniform_(-1, 1)
        net.obs_std.uniform_(0.5, 2)
    ckpt = tmp / "student.pt"
    save(ckpt, net, torch.optim.AdamW(net.parameters()), 1, None)
    two = tmp / "two_input.onnx"
    export(ckpt, two)
    session = ort.InferenceSession(str(two), providers=["CPUExecutionProvider"])
    x = torch.randn(7, 65) * 3 + 1
    for index, skill in enumerate(ORDER):
        code = torch.eye(len(ORDER))[index].expand(7, -1)
        expected = net(x, code).detach().numpy()
        got_two = session.run(None, {"obs": x.numpy(), "skill": code.numpy()})[0]
        one = tmp / f"{skill}.onnx"
        export_skill(ckpt, skill, one)
        got_one = OnnxPolicy(one)(x.numpy())
        assert np.abs(got_two - expected).max() <= 1e-4, skill
        assert np.abs(got_one - expected).max() <= 1e-4, skill


def test_duplicate_heldout_refused(tmp):
    train, held = make_datasets(tmp / "a")
    with np.load(train / "walk.npz") as src:
        np.savez(held / "walk.npz", skill=src["skill"], obs=src["obs"], action=src["action"])
    ckpt = tmp / "a" / "run" / "student.pt"
    try:
        fit(train, ckpt, held, epochs=1, device="cpu", resume=False)
    except ValueError:
        pass
    else:
        raise AssertionError("equal content in train and held-out was accepted")
    assert not ckpt.exists()
    train, held = make_datasets(tmp / "b")
    shutil.copyfile(train / "turn_fast.npz", held / "turn_fast.npz")
    try:
        fit(train, tmp / "b" / "run" / "student.pt", held, epochs=1, device="cpu", resume=False)
    except ValueError:
        return
    raise AssertionError("byte-identical train and held-out file was accepted")


def test_collect_labels_are_clean_teacher_actions(tmp):
    out = tmp / "walk.npz"
    info = collect("walk", TEACHER, out, steps=20, device="cpu", seed=0, noise=0.05)
    with np.load(out) as src:
        assert str(src["skill"]) == "walk"
        obs, action = src["obs"], src["action"]
    assert obs.shape[0] + info["dropped"] == 20 * 16
    assert obs.shape[1] == 65 and action.shape == (len(obs), 15)
    clean = teacher(TEACHER)(torch.from_numpy(obs)).numpy()
    clean[:, layout.MOUTH] = MOUTH_IDLE  # the walker has no mouth; the daemon holds it closed
    np.testing.assert_allclose(action, clean, atol=1e-5)

    # Refusals happen before the simulator starts.
    try:
        collect("walk", TEACHER, out, steps=1, device="cpu")
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing file overwritten without --append")
    other = tmp / "turn.npz"
    np.savez(other, skill=np.array("turn_fast"), obs=obs, action=action)
    try:
        collect("walk", TEACHER, other, steps=1, device="cpu", append=True)
    except ValueError:
        pass
    else:
        raise AssertionError("append accepted a file of another skill")

    # DAgger round: a student drives, the teacher labels, the frames are appended.
    student = Student()
    ckpt = tmp / "student.pt"
    save(ckpt, student, torch.optim.AdamW(student.parameters()), 1, None)
    before = len(obs)
    np.savez(out, skill="walk", obs=obs, action=action, transition=np.arange(before) == 0)
    info2 = collect(
        "walk", TEACHER, out, steps=20, device="cpu", seed=1, noise=0.05,
        student=ckpt, append=True,
    )
    with np.load(out) as src:
        obs2, action2 = src["obs"], src["action"]
        np.testing.assert_array_equal(src["transition"], np.arange(len(obs2)) == 0)
    assert len(obs2) == before + info2["added"] == info2["total"]
    np.testing.assert_allclose(obs2[:before], obs)
    clean2 = make_teacher("walk", TEACHER)(torch.from_numpy(obs2)).numpy()
    np.testing.assert_allclose(action2, clean2, atol=1e-5)


def test_skill_selection(tmp):
    assert Student().skills == ORDER and Student().net[0].in_features == 65 + len(ORDER)
    assert select_skills("walk, kick_from_walk,deep_squat") == THREE
    assert Student(THREE).net[0].in_features == 68
    for bad in ("walk", "walk,walk", "walk,grasp_v2", ""):
        _refused(lambda: select_skills(bad), "Invalid skills")

    train, held = make_datasets(tmp)
    ckpt = tmp / "run" / "student.pt"
    fit(train, ckpt, held, epochs=1, device="cpu", resume=False, skills=THREE)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert tuple(state["order"]) == THREE
    report = json.loads((ckpt.parent / "distill_report.json").read_text())
    assert tuple(report["skills"]) == THREE and tuple(report["heldout_error"]) == THREE

    two = tmp / "two.onnx"
    export(ckpt, two, THREE)
    assert check_onnx(two, THREE)["skills"] == ",".join(THREE)
    one = tmp / "squat.onnx"
    export_skill(ckpt, "deep_squat", one, THREE)
    meta = check_onnx(one, THREE)
    assert meta["skills"] == ",".join(THREE) and meta["task_id"] == "deep_squat"
    net = Student(THREE).eval()
    restore(ckpt, net)
    x = torch.randn(5, 65)
    expected = net(x, torch.eye(3)[2].expand(5, -1)).detach().numpy()
    assert np.abs(OnnxPolicy(one)(x.numpy()) - expected).max() <= 1e-4

    # A load with another order, the same names or not, fails and says what to pass.
    other = ("walk", "deep_squat", "kick_from_walk")
    words = ("Incompatible skill mapping", ",".join(THREE), "--skills")
    for wanted in (other, ORDER):
        _refused(lambda: restore(ckpt, Student(wanted)), *words)
        _refused(lambda: export(ckpt, tmp / "no.onnx", wanted), *words)
        _refused(lambda: export_skill(ckpt, "walk", tmp / "no.onnx", wanted), *words)
        _refused(lambda: check_onnx(one, wanted), *words)
        _refused(
            lambda: fit(train, ckpt, held, epochs=2, device="cpu", resume=True, skills=wanted), *words
        )
    assert not (tmp / "no.onnx").exists()
    _refused(lambda: export_skill(ckpt, "bow_deep", tmp / "no.onnx", THREE), "not in the selected")


def _weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _run(tmp, name, train, held, epochs=2, resume=False, **switches):
    ckpt = tmp / name / "student.pt"
    torch.manual_seed(0)
    fit(train, ckpt, held, epochs=epochs, device="cpu", resume=resume, skills=THREE, **switches)
    return ckpt, json.loads((ckpt.parent / "distill_report.json").read_text())


def test_switches_off_change_nothing(tmp):
    train, held = make_datasets(tmp)
    plain, _ = _run(tmp, "plain", train, held)
    off, report = _run(tmp, "off", train, held, fused=False, fp16=False)
    a, b = _weights(plain), _weights(off)
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert torch.equal(a["rng"], b["rng"]) and a["loss"] == b["loss"]
    assert not report["fused"] and not report["fp16"]
    assert "scaler" not in a and a["optimizer"]["param_groups"][0]["fused"] is None


def test_fused_and_fp16(tmp):
    train, held = make_datasets(tmp)
    norms = {}
    clip = torch.nn.utils.clip_grad_norm_
    try:
        for name, fp16 in (("fp32", False), ("fp16", True)):
            seen = norms[name] = []
            torch.nn.utils.clip_grad_norm_ = lambda p, m, seen=seen: seen.append(float(clip(p, m)))
            _run(tmp, name, train, held, epochs=1, fp16=fp16)
    finally:
        torch.nn.utils.clip_grad_norm_ = clip
    # The clip sees unscaled gradients: a scaled one would be 65536 times larger.
    assert abs(norms["fp16"][0] / norms["fp32"][0] - 1) < 0.05, (norms["fp16"][0], norms["fp32"][0])

    ckpt, report = _run(tmp, "both", train, held, fused=True, fp16=True)
    state = _weights(ckpt)
    assert report["fused"] and report["fp16"] and np.isfinite(report["train_loss"])
    assert all(v.dtype == torch.float32 for v in state["model"].values())
    assert state["optimizer"]["param_groups"][0]["fused"] and "scaler" in state
    # A resume uses the switches of the run that resumes.
    ckpt, report = _run(tmp, "both", train, held, epochs=3, resume=True)
    assert report["epoch"] == 3 and not report["fp16"]
    assert _weights(ckpt)["optimizer"]["param_groups"][0]["fused"] is None


def test_from_walk_demonstrations_start_from_the_bank(tmp):
    seen = []
    original = handoff.Handoff.__call__

    def spy(self, env, env_ids, force_mid_stride=False):
        original(self, env, env_ids, force_mid_stride)
        seen.append((force_mid_stride, len(env_ids), int((env.handoff_row[env_ids] >= 0).sum())))

    handoff.Handoff.__call__ = spy
    try:
        for skill in ("kick_from_walk", "pick_from_walk"):
            model = KICK  # any 65 -> 15 policy: only the start states matter here
            collect(skill, model, tmp / f"{skill}.npz", steps=2, device="cpu", envs=32)
    finally:
        handoff.Handoff.__call__ = original
    assert seen and all(force and n == banked for force, n, banked in seen), seen
    _refused(
        lambda: collect("walk", TEACHER, tmp / "w.npz", steps=1, device="cpu", seed=2000), "reserved"
    )


def test_relabel_gives_the_walker_answer_for_skill_states(tmp):
    rng = np.random.default_rng(0)
    for name, n in (("walk", 30), ("kick_from_walk", 50)):
        np.savez(tmp / f"{name}.npz", skill=name, obs=rng.standard_normal((n, 65)).astype(np.float32),
                 action=np.zeros((n, 15), np.float32), transition=np.arange(n) == 1)
    kick = np.load(tmp / "kick_from_walk.npz")["obs"]
    relabel("kick_from_walk", TEACHER, tmp, frames=40, seed=1)
    with np.load(tmp / "walk.npz") as d:
        x, y = d["obs"][30:], d["action"][30:]
        np.testing.assert_array_equal(d["transition"], np.arange(70) == 1)
    assert len(x) == 40 and not np.load(tmp / "walk.npz")["action"][:30].any()
    state = slice(0, layout.OBS["last_action"][1])  # the state stays, only the commands change
    assert all((kick[:, state] == row[state]).all(1).any() for row in x)
    assert (x[:, slice(*layout.OBS["mouth"])] == np.float32(MOUTH_IDLE)).all()
    want = make_teacher("walk", TEACHER)(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(y, want, atol=1e-5)
    still = ~x[:, slice(*layout.OBS["twist"])].any(1)
    assert 5 < still.sum() < 35


def test_change_demonstrations(tmp):
    skills = ("walk", "deep_squat")
    info = collect_changes("deep_squat", TEACHER, SQUAT, tmp, skills=skills, envs=4, noise=0.0)
    assert info["episodes"] == 4
    # The first steps after both changes are in the files (1 s = 50 steps for each env).
    assert info["first_steps_walk_to_skill"] >= 100 and info["first_steps_skill_to_walk"] >= 100, info
    data = {}
    for name, model in (("walk", TEACHER), ("deep_squat", SQUAT)):
        with np.load(tmp / f"{name}.npz") as src:
            assert str(src["skill"]) == name
            data[name] = obs, action = src["obs"], src["action"]
            transition = src["transition"]
            assert transition.shape == (len(obs),) and transition.any(), name
        assert len(obs) == info[f"{name}_added"] == info[f"{name}_total"] > 0
        clean = make_teacher(name, model)(torch.from_numpy(obs)).numpy()
        np.testing.assert_allclose(action, clean, atol=1e-5)
    lo, hi = layout.OBS["twist"]
    squat, walk = data["deep_squat"][0][:, lo:hi], data["walk"][0][:, lo:hi]
    np.testing.assert_allclose(np.hypot(squat[:, 0], squat[:, 1]), 1.0, atol=1e-5)  # a phase
    moving = walk[:, 0] > 0  # a velocity command, or zero while the walker settles
    assert moving.any() and (~moving).any()
    assert walk[moving, 0].min() >= 0.25 - 1e-6 and walk[moving, 0].max() <= 0.40 + 1e-6
    np.testing.assert_allclose(walk[~moving], 0.0)

    _refused(
        lambda: collect_changes("deep_squat", TEACHER, SQUAT, tmp, skills=skills),
        "--append", error=FileExistsError,
    )


TESTS = [value for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]


if __name__ == "__main__":
    failed = 0
    for fn in TESTS:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                fn(Path(tmp))
                print("PASS", fn.__name__, flush=True)
            except Exception:
                failed += 1
                print("FAIL", fn.__name__, flush=True)
                traceback.print_exc()
    print("all passed" if not failed else f"{failed} failed", flush=True)
    sys.exit(1 if failed else 0)
