"""PPO with three speed switches, each set by an environment variable ("1" is on)."""

import math
import os
from itertools import chain

import torch
import torch._inductor.config
from rsl_rl.algorithms import PPO

from .gestures import LIE_SEED_UNITS

SWITCHES = ("FUSED", "FP16", "COMPILE")


def switches():
    return {name: os.environ.get(f"DUCK_PPO_{name}") == "1" for name in SWITCHES}


class FastPPO(PPO):
    fp16_dtype = torch.float16  # the CPU tests replace this if they need to

    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        unsupported = {
            "symmetry": self.symmetry,
            "RND": self.rnd,
            "recurrent models": actor.is_recurrent or critic.is_recurrent,
            "multi-GPU": self.is_multi_gpu,
        }
        if found := [name for name, on in unsupported.items() if on]:
            raise ValueError(f"FastPPO does not support: {', '.join(found)}")
        on = switches()
        self.fused, self.fp16, self.compiled = (on[name] for name in SWITCHES)
        self.device_type = torch.device(self.device).type
        self.skipped_steps = 0
        if self.fused:
            if type(self.optimizer) is not torch.optim.Adam:
                raise ValueError("DUCK_PPO_FUSED supports only the adam optimizer")
            self.optimizer = torch.optim.Adam(
                chain(self.actor.parameters(), self.critic.parameters()),
                **{**self.optimizer.defaults, "fused": True},
            )
        if self.fp16:
            self.scaler = torch.amp.GradScaler(self.device_type)
        if self.compiled:
            # mjlab turns TF32 on with the new API only, so the old cuBLAS flag still says off. torch raises
            # if the two differ when Inductor reads the old one, so set it too. TF32 itself does not change.
            if torch.backends.cuda.matmul.fp32_precision == "tf32":
                torch.backends.cuda.matmul.allow_tf32 = True
            # Two small networks do not need a pool of compile workers (0.4 GB of RAM for each CPU thread).
            torch._inductor.config.compile_threads = 1
            # In place, so state_dict keys do not change and deepcopy drops the compiled call.
            self.actor.mlp.compile()
            self.critic.mlp.compile()
        print("FastPPO: " + " ".join(f"{k}={'on' if v else 'off'}" for k, v in on.items()))

    def _forward(self, model, obs, stochastic=False):
        """MLPModel.forward with autocast around the network only."""
        latent = model.get_latent(obs)
        with torch.autocast(self.device_type, dtype=self.fp16_dtype):
            out = model.mlp(latent)
        out = out.float()
        if model.distribution is None:
            return out
        if stochastic:
            model.distribution.update(out)
            return model.distribution.sample()
        return model.distribution.deterministic_output(out)

    def act(self, obs):
        if not self.fp16:
            return super().act(obs)
        t = self.transition
        t.hidden_states = (None, None)
        t.actions = self._forward(self.actor, obs, stochastic=True).detach()
        t.values = self._forward(self.critic, obs).detach()
        t.actions_log_prob = self.actor.get_output_log_prob(t.actions).detach()
        t.distribution_params = tuple(p.detach() for p in self.actor.output_distribution_params)
        t.observations = obs
        return t.actions

    def compute_returns(self, obs):
        if not self.fp16:
            return super().compute_returns(obs)
        # The base method uses self.critic only for the last value.
        critic = self.critic
        self.critic = lambda o: self._forward(critic, o)
        try:
            super().compute_returns(obs)
        finally:
            self.critic = critic

    def update(self):
        if not self.fp16:
            return super().update()
        # PPO.update() without the unsupported paths, with loss scaling.
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            self._forward(self.actor, batch.observations, stochastic=True)
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self._forward(self.critic, batch.observations)
            distribution_params = self.actor.output_distribution_params
            entropy = self.actor.output_entropy

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                    kl_mean = torch.mean(kl)
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
            surrogate = -torch.squeeze(batch.advantages) * ratio
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
            # GradScaler handles overflow in scaled gradients. A non-finite
            # forward loss is already invalid, before scaling or stepping.
            if not math.isfinite(loss.detach().item()):
                raise FloatingPointError("Non-finite PPO loss before optimizer step")

            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            # The scale goes down only when the step was skipped.
            self.skipped_steps += self.scaler.get_scale() < scale

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        self.storage.clear()
        return {
            "value": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
        }

    def save(self):
        saved = super().save()
        if self.fused:
            # Write the base layout: fused unset and the step counters on the CPU.
            optimizer = saved["optimizer_state_dict"]
            optimizer["param_groups"] = [{**g, "fused": None} for g in optimizer["param_groups"]]
            optimizer["state"] = {k: {**s, "step": s["step"].cpu()} for k, s in optimizer["state"].items()}
        if self.fp16:
            saved["grad_scaler_state_dict"] = self.scaler.state_dict()
        return saved

    def load(self, loaded_dict, load_cfg, strict):
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        # The optimizer takes its param_groups from the checkpoint, so set fused again.
        for group in self.optimizer.param_groups:
            group["fused"] = True if self.fused else None
            if not self.fused:
                continue
            for p in group["params"]:
                if state := self.optimizer.state.get(p):
                    state["step"] = state["step"].to(p.device, torch.float32)
        if self.fp16:
            self.scaler = torch.amp.GradScaler(self.device_type)
            if "grad_scaler_state_dict" in loaded_dict:
                self.scaler.load_state_dict(loaded_dict["grad_scaler_state_dict"])
        return load_iteration


class LieDownPPO(FastPPO):
    """Keep the lie_seed.py reference fixed. PPO trains the other units as a residual.

    Without this, 20 updates at 2048 environments moved an idle joint target 0.43 rad.
    """

    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        n = LIE_SEED_UNITS
        layers = [m for m in self.actor.mlp if isinstance(m, torch.nn.Linear)]
        for i, layer in enumerate(layers):
            weight, bias = torch.ones_like(layer.weight), torch.ones_like(layer.bias)
            if i:  # outgoing weights of the reference units
                weight[:, :n] = 0
            if i < len(layers) - 1:  # their incoming weights
                weight[:n] = 0
                bias[:n] = 0
            else:  # the output bias holds part of the reference
                bias[:] = 0
            # A zero gradient from the first step also keeps Adam from moving them.
            layer.weight.register_hook(lambda g, mask=weight: g * mask)
            layer.bias.register_hook(lambda g, mask=bias: g * mask)
