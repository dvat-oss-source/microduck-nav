# PC training speed (RTX 3070 Ti, WSL Ubuntu-24.04)

Measured 2026-12-26 with training/pc/bench.py on turn_fast. Simulation training speed only.

## Final choice

- 1 model at a time, 4096 environments, FP16 autocast on (DUCK_PPO_FP16=1). Fused Adam off. torch.compile off.
- 40,148 steps/s (mean of 2 runs). This is 1.88 times one Kaggle T4 (21,400 steps/s) and 2.2% above the same PC without FP16.
- The switches stay off by default. The PC jobs set them.

## Method

Each speed run has 100 iterations. The first 20 are ignored. The window is iterations 20-100 of the last model that starts.
Free VRAM is the value of nvidia-smi (total - used - 175 MiB that the driver reserves). The free values in result.json files
from before 16:45 on 2026-12-26 do not subtract the 175 MiB. The table below does.
Shared GPU memory is sampled with the Windows performance counters. Normal growth is 80-140 MiB.

## 1 model: environment count

| environments | FP16 | steps/s | against T4 | collect s | learn s | peak VRAM MiB | free MiB | result |
|---|---|---|---|---|---|---|---|---|
| 2048 | off | 26,664 | 1.25 | 1.68 | 0.126 | 2465 | 5552 | slower (short compile tests ran at the same time) |
| 4096 | off | 39,204 / 39,176 / 39,360 | 1.83 | 2.30 | 0.181 | 4376 | 3641 | original setup |
| 4096 | on | 40,448 / 39,847 | 1.88 | 2.29 | 0.131 | 4183 | 3835 | **chosen** |
| 6144 | off | 43,748 / 43,294 / 43,527 | 2.03 | 3.11 | 0.251 | 6595 | 1422 | baseline of the switch tests |
| 6144 | on | 45,008 / 44,455 / 45,141 | 2.10 | 3.10 | 0.159 | 6386 | 1632 | rejected: learns worse |
| 7168 | on | 45,218 | 2.11 | 3.60 | 0.177 | 7613 | 405 | replaced by 7296 |
| 7296 | on | 45,399 / 45,394 / 45,551 | 2.12 | 3.65 | 0.177 | 7856 | 162 | largest count without a spill; rejected: learns worse |
| 7424 | on | about 3,300 | 0.15 | - | - | 7821 | 197 | rejected: spills into shared memory |

## PPO switches (6144 environments, against the 43,523 mean without switches)

| switch | steps/s | gain | decision |
|---|---|---|---|
| fused Adam | 43,403 | -0.3% | rejected |
| FP16 | 45,008 / 44,455 | +2.8% (3.4% and 2.1%) | kept; +2.2% at 4096 |
| torch.compile | 43,840 | +0.7% | rejected |
| all three | 45,220 / 44,584 | +3.2% | rejected: only 0.4% above FP16 alone |

The PPO update takes about 7% of an iteration on this GPU, so no PyTorch change can save more than that.
torch.compile first failed because WSL has no C compiler, then because mjlab sets TF32 with the new PyTorch API only.
Both causes are corrected (training/pc/env.sh, training/fast_ppo.py).

## Parallel models (FP16 on)

| setup | total steps/s | each model | peak VRAM MiB | GPU use | against 1 x 6144 |
|---|---|---|---|---|---|
| 2 x 2048 | 24,457 | 12,182 / 12,274 | 4269 | 98% | -45% |
| 2 x 3072 | 29,959 | 14,976 / 14,983 | 5900 | 98% | -33% |
| 3 x 2048 | stopped by user decision | - | 6151 | 99% | - |
| 2 x 4096 | not run, user decision | - | - | - | - |

Decision: train 1 model at a time. 2 x 3072 is also 25% slower than 1 x 4096.

## Quality: turn_fast from scratch, 300 iterations

Mean reward of the last 10 iterations at the same number of environment steps:

| steps (million) | 4096 off, seed 1 / 2 | 4096 FP16, seed 1 / 2 | 6144 FP16, seed 1 | 7296 FP16, seed 1 / 2 |
|---|---|---|---|---|
| 10 | 88.8 / 71.5 | 71.8 / 75.0 | 21.7 | 16.0 / 16.6 |
| 20 | 204.6 / 204.0 | 200.0 / 201.9 | 156.5 | 142.5 / 143.6 |
| 29.4 | 236.5 / 236.6 | 236.7 / 239.8 | 213.4 | 189.4 / 194.0 |

- FP16 does not change the learning result. The larger environment count does: with a fixed rollout of 24 steps, a larger
  count gives fewer policy updates for the same number of steps.
- It is also slower in time: 7296 needs about 900 s to reach the reward that 4096 reaches in about 740 s.
- One seed only for 6144. The deficit (23) is much larger than the seed difference (0.1 to 3).

## Checkpoint check on the Mac

training/runs/pc/q_4096fp16_s1/model_299.pt (SHA-256 71126aea...) loads, has no "_orig_mod." names, exports to ONNX and
passes training.verify_export (max_abs_diff 9.5e-07). ONNX SHA-256 d53dc36dd25b0d9ec1d3f1b4ff1e35af055f2bd8b0453003ab4257a7a96834da.

## Host memory

The setup of N environments needs a short peak of normal RAM: about 4 GB for 4096, 9 GB for 6144 and 13 GB for 7296.
%USERPROFILE%\\.wslconfig was created with memory=10GB, then 11GB. Without this file WSL has 7.6 GB, which is enough for 4096.

GPU time used for Step 0: 3.72 of 5 hours.

## Distillation (training.distill fit, 3 epochs, 3 skills)

| setup | seconds, run 1 / run 2 | held-out error walk / kick / squat | decision |
|---|---|---|---|
| no switches | 40.8 / 45.3 | 0.0307 / 0.0202 / 0.0143 | baseline |
| fused AdamW | 38.7 / 41.8 | 0.0309 / 0.0204 / 0.0149 | kept: about 6% faster, the error is inside the difference between runs |
| FP16 | 62.9 | 0.0304 / 0.0191 / 0.0151 | rejected: 46% slower |
| both | 60.7 | 0.0298 / 0.0201 / 0.0150 | rejected |
