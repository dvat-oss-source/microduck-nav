"""CPU tests for FastPPO. Run with pytest or "python -m training.test_fast_ppo"."""

import copy
import os
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from .fast_ppo import SWITCHES, FastPPO

ENVS, STEPS, OBS, ACTIONS = 8, 6, 12, 4
GROUPS = {"actor": ["actor"], "critic": ["critic"]}


@contextmanager
def env(*on):
    names = [f"DUCK_PPO_{name}" for name in SWITCHES]
    old = {name: os.environ.pop(name, None) for name in names}
    os.environ.update({f"DUCK_PPO_{name}": "1" for name in on})
    try:
        yield
    finally:
        for name, value in old.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


def observations(n=ENVS):
    return TensorDict({"actor": torch.randn(n, OBS), "critic": torch.randn(n, OBS)}, batch_size=[n])


def make(cls, *on, seed=0, **kwargs):
    torch.manual_seed(seed)
    obs = observations()
    actor = MLPModel(
        obs, GROUPS, "actor", ACTIONS, hidden_dims=[32, 32], obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0},
    )
    critic = MLPModel(obs, GROUPS, "critic", 1, hidden_dims=[32, 32], obs_normalization=True)
    storage = RolloutStorage("rl", ENVS, STEPS, obs, [ACTIONS], "cpu")
    with env(*on):
        return cls(actor, critic, storage, num_learning_epochs=2, num_mini_batches=3, **kwargs)


def rollout(alg, seed=1):
    torch.manual_seed(seed)
    obs = observations()
    with torch.inference_mode():
        for _ in range(STEPS):
            alg.act(obs)
            obs = observations()
            dones = torch.rand(ENVS) < 0.1
            alg.process_env_step(obs, torch.randn(ENVS), dones, {"time_outs": dones.float()})
        alg.compute_returns(obs)


def train(alg, seed=1):
    rollout(alg, seed)
    return alg.update()


def weights(alg):
    return [t.clone() for m in (alg.actor, alg.critic) for t in m.state_dict().values()]


def assert_same(a, b, tol=0.0):
    for x, y in zip(weights(a), weights(b), strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=tol)


def test_off_is_bitwise_equal():
    base, fast = make(PPO), make(FastPPO)
    for seed in (1, 2):
        assert train(base, seed) == train(fast, seed)
        assert_same(base, fast)
    assert base.learning_rate == fast.learning_rate


def test_only_the_value_1_is_on():
    from .fast_ppo import switches

    with env():
        assert not any(switches().values())
        for value in ("0", "true", "", "2", "1"):
            os.environ["DUCK_PPO_FUSED"] = value
            assert switches()["FUSED"] == (value == "1")


def test_fused_matches_base():
    base, fast = make(PPO), make(FastPPO, "FUSED")
    assert fast.optimizer.defaults["fused"] is True
    for key in ("lr", "betas", "eps", "weight_decay"):
        assert fast.optimizer.defaults[key] == base.optimizer.defaults[key]
    train(base)
    train(fast)
    assert_same(base, fast, tol=1e-5)


@contextmanager
def tf32_new_api(precision):
    """Set the CUDA flags as mjlab's configure_torch_backends() does, then restore them. Needs no GPU."""
    get, put = torch._C._get_fp32_precision_getter, torch._C._set_fp32_precision_setter
    legacy = torch._C._get_cublas_allow_tf32()
    old = {op: get("cuda", op) for op in ("all", "conv", "rnn", "matmul")}
    try:
        put("cuda", "matmul", precision)
        put("cuda", "all", precision)
        yield
    finally:
        torch._C._set_cublas_allow_tf32(legacy)
        for op, value in old.items():  # "all" first: it also sets the other three
            put("cuda", op, value)


def tf32_flags():
    """The settings that reach the GPU, and the old cuBLAS flag (None if torch refuses to read it)."""
    get = torch._C._get_fp32_precision_getter
    flags = {f"{b}.{op}": get(b, op) for b in ("cuda", "mkldnn") for op in ("all", "conv", "matmul")}
    flags["generic"] = get("generic", "all")
    try:
        flags["legacy"] = torch._C._get_cublas_allow_tf32()
    except RuntimeError as error:
        assert "mix of the legacy and new APIs" in str(error)
        flags["legacy"] = None
    return flags


def pad_key():
    """The inductor function that failed on the CUDA PC. This path needs no match object."""
    from torch._inductor.fx_passes.pad_mm import should_pad_bench_key

    a = torch.zeros(2, 2)
    return should_pad_bench_key(None, a, a, torch.ops.aten.mm, is_base_time_key=True)


def test_compile_reconciles_tf32_apis():
    fresh = tf32_flags()
    with tf32_new_api("tf32"):
        before = tf32_flags()
        assert before["legacy"] is None
        try:
            pad_key()
        except RuntimeError as error:
            assert "allow_tf32_new" in str(error)
        else:
            raise AssertionError("the crash does not reproduce")
        alg = make(FastPPO, "COMPILE")
        # Only the old flag changes, so TF32 stays on and no GPU setting moves.
        assert tf32_flags() == {**before, "legacy": True}
        assert pad_key().endswith("True)")
        assert torch.get_float32_matmul_precision() == "high"
        train(alg)
        # mjlab and dynamo can write the new setting again.
        torch._C._set_fp32_precision_setter("cuda", "matmul", "tf32")
        assert tf32_flags()["legacy"] is True
    assert tf32_flags() == fresh


def test_compile_off_leaves_tf32_flags():
    with tf32_new_api("tf32"):
        before = tf32_flags()
        for on in ((), ("FUSED",), ("FP16",), ("FUSED", "FP16")):
            make(FastPPO, *on)
            assert tf32_flags() == before, on


def test_compile_keeps_tf32_off():
    for precision in ("none", "ieee"):
        with tf32_new_api(precision):
            before = tf32_flags()
            make(FastPPO, "COMPILE")
            assert tf32_flags() == before, precision


def test_compile_keys_copy_and_export():
    base, fast = make(PPO), make(FastPPO, "COMPILE")
    assert fast.actor.mlp._compiled_call_impl and fast.critic.mlp._compiled_call_impl
    train(base)
    train(fast)  # runs the real CPU compile backend
    assert_same(base, fast, tol=1e-5)
    for name in ("actor", "critic"):
        assert list(getattr(fast, name).state_dict()) == list(getattr(base, name).state_dict())
    x = torch.randn(1, OBS)
    mlp = copy.deepcopy(fast.actor.mlp)
    assert mlp._compiled_call_impl is None
    torch.testing.assert_close(mlp(x), fast.actor.mlp(x))
    model = fast.actor.as_onnx(verbose=False).eval()
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        path = Path(tmp) / "policy.onnx"
        # The same arguments as MjlabOnPolicyRunner.export_policy_to_onnx.
        torch.onnx.export(
            model, model.get_dummy_inputs(), path, export_params=True, opset_version=18,
            input_names=model.input_names, output_names=model.output_names, dynamic_axes={}, dynamo=False,
        )
        assert path.stat().st_size > 0


def test_fp16_dtypes():
    alg = make(FastPPO, "FP16")
    inside, outputs = [], []
    for model in (alg.actor, alg.critic):
        model.mlp[0].register_forward_hook(lambda m, i, o: inside.append(o.dtype))
    forward = alg._forward

    def spy(*args, **kwargs):
        out = forward(*args, **kwargs)
        outputs.append(out.dtype)
        return out

    alg._forward = spy
    rollout(alg)
    # act() runs both networks at each step; compute_returns() runs the critic once.
    assert len(inside) == len(outputs) == 2 * STEPS + 1
    assert alg.storage.values.dtype == alg.storage.returns.dtype == torch.float32
    assert all(p.dtype == torch.float32 for p in alg.storage.distribution_params)
    losses = alg.update()
    assert len(inside) == len(outputs) == 2 * STEPS + 1 + 2 * 2 * 3
    assert set(inside) == {alg.fp16_dtype} and set(outputs) == {torch.float32}
    assert all(p.dtype == torch.float32 for p in alg.actor.output_distribution_params)
    assert alg.actor.output_entropy.dtype == torch.float32
    for model in (alg.actor, alg.critic):
        assert all(t.dtype == torch.float32 for t in model.state_dict().values() if t.is_floating_point())
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())


def test_fp16_calculation_matches_base():
    # With an FP32 stand-in, only the loss scaling differs from the base class.
    for on in (("FP16",), ("FP16", "FUSED")):
        base, fast = make(PPO), make(FastPPO, *on)
        fast.fp16_dtype = torch.float32
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # CPU autocast rejects float32 and turns off
            a, b = train(base), train(fast)
        assert fast.skipped_steps == 0
        assert a.keys() == b.keys() and all(abs(a[k] - b[k]) < 1e-5 for k in a)
        assert_same(base, fast, tol=1e-5)


def test_nonfinite_forward_loss_stops_update():
    for bad in (float("inf"), float("nan")):
        alg = make(FastPPO, "FP16")
        rollout(alg)
        alg.storage.returns.fill_(bad)
        before = weights(alg)
        try:
            alg.update()
        except FloatingPointError as exc:
            assert "Non-finite PPO loss" in str(exc)
        else:
            raise AssertionError("Training continued with non-finite loss")
        assert not alg.optimizer.state
        assert all(torch.equal(x, y) for x, y in zip(before, weights(alg)))


def test_fp16_skipped_step():
    for on in (("FP16",), ("FP16", "FUSED")):
        alg = make(FastPPO, *on)
        rollout(alg)
        # Overflow after scaling one gradient per epoch, with a finite loss.
        calls = iter(range(6))
        handle = next(alg.critic.parameters()).register_hook(
            lambda grad: torch.full_like(grad, float("inf")) if next(calls) % 3 == 0 else grad
        )
        before = weights(alg)
        alg.update()
        handle.remove()
        skipped = alg.skipped_steps
        # Float16 can add calibration skips to the two forced ones.
        assert 2 <= skipped < 6, (on, skipped)
        steps = {int(s["step"]) for s in alg.optimizer.state.values()}
        assert steps == {6 - skipped}, (on, steps, skipped)
        assert all(torch.isfinite(t).all() for t in weights(alg))
        assert any(not torch.equal(x, y) for x, y in zip(before, weights(alg)))
        train(alg, seed=3)
        steps = {int(s["step"]) for s in alg.optimizer.state.values()}
        assert steps == {12 - alg.skipped_steps} and alg.skipped_steps < skipped + 6
        print(f"  {on}: skipped {skipped} then {alg.skipped_steps - skipped}")


def roundtrip(source, target):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint.pt"
        torch.save(source.save(), path)
        loaded = torch.load(path, weights_only=False)
    target.load(loaded, None, True)
    return loaded


def test_checkpoints():
    reference = make(PPO)
    train(reference)
    base_save = reference.save()
    base_groups = base_save["optimizer_state_dict"]["param_groups"]
    for on in ((), ("FUSED",), ("FP16",), ("COMPILE",), SWITCHES):
        source = make(FastPPO, *on)
        train(source)
        saved = source.save()
        assert ("grad_scaler_state_dict" in saved) == ("FP16" in on)
        groups = saved["optimizer_state_dict"]["param_groups"]
        assert [{**g, "lr": 0} for g in groups] == [{**g, "lr": 0} for g in base_groups]
        for state in saved["optimizer_state_dict"]["state"].values():
            assert state["step"].device.type == "cpu" and state["step"].dtype == torch.float32
        if "FUSED" in on:  # save() must not change the live optimizer
            assert all(g["fused"] is True for g in source.optimizer.param_groups)

        base = make(PPO, seed=5)
        roundtrip(source, base)
        assert_same(source, base)
        assert base.optimizer.param_groups[0]["fused"] is None
        train(base, seed=2)

        for origin in (reference, source):
            fast = make(FastPPO, *on, seed=5)
            loaded = roundtrip(origin, fast)
            assert_same(origin, fast)
            assert fast.optimizer.param_groups[0]["fused"] is (True if "FUSED" in on else None)
            if "grad_scaler_state_dict" in loaded:
                assert fast.scaler.state_dict() == loaded["grad_scaler_state_dict"]
            train(fast, seed=2)


def test_missing_scaler_state_gives_new_scaler():
    base = make(PPO)
    train(base)
    alg = make(FastPPO, "FP16")
    # A trained model cannot be loaded here: inference_mode left inference tensors in its normalizer.
    used = alg.scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
    roundtrip(base, alg)
    assert alg.scaler is not used and alg.scaler.get_scale() == 2.0**16


def test_unsupported_paths_raise():
    for kwargs in (
        {"multi_gpu_cfg": {"global_rank": 0, "world_size": 1}},
        {"symmetry_cfg": {"use_data_augmentation": True, "use_mirror_loss": False, "data_augmentation_func": print}},
    ):
        try:
            make(FastPPO, **kwargs)
        except ValueError as error:
            assert "does not support" in str(error)
        else:
            raise AssertionError(kwargs)
    MLPModel.is_recurrent = True
    try:
        make(FastPPO)
    except ValueError as error:
        assert "recurrent" in str(error)
    else:
        raise AssertionError("recurrent")
    finally:
        MLPModel.is_recurrent = False


def test_register_class_name():
    from . import tasks

    saved = tasks.build, tasks.register_mjlab_task, tasks.list_tasks
    names = []
    tasks.build = lambda skill, play=False: (None, tasks.base.MicroduckBallKickRlCfg)
    tasks.register_mjlab_task = lambda skill, cfg, play, agent, runner: names.append(agent.algorithm.class_name)
    tasks.list_tasks = lambda: []
    default = tasks.base.MicroduckBallKickRlCfg.algorithm.class_name
    try:
        for on, expected in [((), default)] + [((s,), "training.fast_ppo:FastPPO") for s in SWITCHES]:
            names.clear()
            with env(*on):
                tasks.register()
            want = ["training.fast_ppo:LieDownPPO" if s == "lie_down" else expected for s in tasks.SKILLS]
            assert names == want, (on, names)
        assert tasks.base.MicroduckBallKickRlCfg.algorithm.class_name == default
    finally:
        tasks.build, tasks.register_mjlab_task, tasks.list_tasks = saved


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("PASS", name, flush=True)
