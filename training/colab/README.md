# Colab relay

Runs a `training/kaggle/SPEC.md` job (one slot, GPU 0, no distill) on a Colab T4, driven from the Mac.
`col` is the Mac half (session scratchpad), `relay.py` packs the inputs on the PC, `vm.py` runs on the VM.

    col push WORKTREE SPEC    # PC paths; the label must be new
    col status LABEL          # copies new files, gives the state
    col fetch LABEL           # copies the outputs to training/runs/LABEL/v1 and stops the session

A watcher on the Mac copies new checkpoints every 60 s and stops the session when the job ends.
The job runs detached on the VM, but the Mac must stay awake for the copies and the stop.
Tests: `training/test_colab_relay.py`.

## State on 2027-01-01: NOT validated on Colab
- The relay passed only a dry run: a stand-in CLI, the PC as the "VM", an empty step list.
  No bundle upload to Colab, `uv sync` on the VM or training step has run there. So it is still `col.new`.
- Balance: 0.00 compute units. A free T4 was granted, with a usage rate of 1.32/hr. The session
  was stopped at once. `col` stops any session with a rate above `MAX_RATE` (0.0).
- No benchmark: steps/s, peak VRAM/RAM, steps per unit and the best setup are not known.
- Next: decide if a 1.32/hr rate at zero balance is acceptable; if so set `MAX_RATE = 1.4`, run a
  short `turn_fast` spec with a `bench` step, then rename `col.new` to `col`.
