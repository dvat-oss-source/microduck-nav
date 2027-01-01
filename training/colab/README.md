# Colab relay (free T4)

Runs a `training/kaggle/SPEC.md` job (one slot, GPU 0, no distill) on Colab, driven from the Mac.
`col` is the Mac half (session scratchpad), `relay.py` packs the inputs on the PC, `vm.py` runs on the VM.

    col push WORKTREE SPEC    # PC paths; the label must be new
    col status LABEL          # copies new files, gives the state
    col fetch LABEL           # copies the outputs to training/runs/LABEL/v1 and stops the session

A watcher on the Mac copies checkpoints every 60 s and stops the session when the job ends.
The job runs detached and continued with no CLI connected (4 min test). The Mac must stay awake.
`col` starts only with a balance of 0.00 and a usage rate of 1.4/hr or less. It never buys units.

## Recommended: free T4, one model, 4096 envs
VM: Tesla T4 15,360 MiB, 2 CPUs, 12,975 MiB RAM. Measured 2027-01-01 with `bench.py`, `turn_fast`,
FUSED and COMPILE on, FP16 off. One short run each (6-8 updates, median without the first two).

| models x envs | total steps/s | s/update | peak VRAM MiB | peak RAM used MiB |
|---|---|---|---|---|
| 1 x 4096 | 21,061 | 4.7 | 3,787 | 3,869 |
| 1 x 4096, switches off | 21,620 | 4.5 | 3,819 | 4,131 |
| 1 x 6144 | 20,821 | 7.1 | 6,053 | 7,385 |
| 1 x 7168 | 19,784 | 8.7 | 7,255 | 9,936 |
| 1 x 8192 | out of RAM | | | 11,117 when killed |
| 2 x 4096 | 18,531 | 10.6 | 7,451 | 7,323 |
| 2 x 6144 | one of the two killed (RAM) | | 5,979 | 11,316 |

RAM is the limit: VRAM stayed at 48% or less. Two models give less in total than one.
The switches showed no gain here; compile raised the first update from 7 s to 21 s.
Nominal rate 1.32/hr: 57 million steps per compute unit (the zero balance did not change).
A session needs about 5 min before training (upload, `uv sync`, environment start).

## Known problems
- The first `colab exec` on a new VM can hang; `col` tries three times.
- A single 18 MB upload timed out, so `col` sends 1 MiB parts.
- `colab usage` can show a stopped session for a few minutes. `colab sessions` is current.
- While a job runs, logs are not copied (checkpoints are).
