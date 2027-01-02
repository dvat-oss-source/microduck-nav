# Environment for every MicroDuck process on the RTX 3070 Ti PC (WSL). Source it.
export DUCK=/root/microduck
export NAV="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PY=$DUCK/microduck_rl/.venv/bin/python
export PYTHONPATH=$NAV DUCK_BANK=$NAV/training/banks/walk.npz
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_GL=egl PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=$DUCK/cache/xdg WARP_CACHE_PATH=$DUCK/cache/warp MPLCONFIGDIR=$DUCK/cache/mpl
# torch.compile needs a C compiler; the PC has none, so a private zig wrapper is used.
export CC=$DUCK/tools/cc TORCHINDUCTOR_CACHE_DIR=$DUCK/cache/inductor TRITON_CACHE_DIR=$DUCK/cache/triton
# WSL has 7.8 GB of RAM. If it runs out, stop a test before a training run (train.sh sets -500).
export MALLOC_ARENA_MAX=2
echo 500 >/proc/self/oom_score_adj 2>/dev/null || true
