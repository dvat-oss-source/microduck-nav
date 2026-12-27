"""Tests for training.pc.bench with a fake trainer and a fake nvidia-smi (no GPU)."""

import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from training.pc import bench

# The task name picks the behaviour. The log blocks copy rsl_rl's Logger.log().
FAKE_TRAIN = r'''
import os, signal, subprocess, sys, time

argv = sys.argv[1:]
task = argv[argv.index("training.launch") + 1]
opt = lambda name: int(argv[argv.index(name) + 1])
envs, total = opt("--env.scene.num-envs"), opt("--agent.max-iterations")
pids = os.environ["FAKE_DIR"]
if task == "stubborn":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
grandchild = subprocess.Popen(["sleep", "120"])
for pid in (os.getpid(), grandchild.pid):
    open(os.path.join(pids, "pid-%d" % pid), "w").close()
vram = {"hungry": 7900, "critical": 8100}.get(task, 1000)
with open(os.path.join(pids, "vram-%d" % os.getpid()), "w") as handle:
    handle.write(str(vram))
assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and os.environ["MUJOCO_GL"] == "egl"
print("fused=" + os.environ["DUCK_PPO_FUSED"], flush=True)
pad, width = 40, 80
for it in range(total):
    time.sleep(float(os.environ.get("FAKE_ITER_S", "0.05")))
    if it == 3 and task == "oom":
        print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", flush=True)
        sys.exit(1)
    if it == 3 and task == "crash":
        sys.exit(0)
    reward = float("nan") if it == 3 and task == "nan" else it * 0.5
    log = "#" * width + "\n"
    log += "\033[1m" + (" Learning iteration %d/%d " % (it, total)).center(width) + "\033[0m \n\n"
    log += (f"""{"Total steps:":>{pad}} {(it + 1) * envs * 24} \n"""
            f"""{"Steps per second:":>{pad}} 999 \n"""
            f"""{"Collection time:":>{pad}} {0.04:.3f}s \n"""
            f"""{"Learning time:":>{pad}} {0.01:.3f}s \n""")
    log += f"""{"Mean value loss:":>{pad}} {0.5:.4f}\n"""
    log += f"""{"Mean reward:":>{pad}} {reward:.2f}\n"""
    log += f"""{"Mean episode length:":>{pad}} {100.0:.2f}\n"""
    log += f"""{"Mean action std:":>{pad}} {1.0:.2f}\n"""
    log += "-" * width + "\n" + f"""{"Iteration time:":>{pad}} {0.05:.2f}s\n"""
    log += f"""{"Time elapsed:":>{pad}} 00:00:01\n{"ETA:":>{pad}} 00:00:01\n"""
    print(log, flush=True)
'''

FAKE_SMI = r'''
import glob, os
used = int(os.environ.get("FAKE_BASE_MIB", "300"))
for path in glob.glob(os.path.join(os.environ["FAKE_DIR"], "vram-*")):
    try:
        os.kill(int(path.rsplit("-", 1)[1]), 0)
        used += int(open(path).read() or 0)
    except (OSError, ValueError):
        pass
print("%d, %d, 90, 60, 200.5, 1800" % (used, 8192 - used))
'''

FAKE_POWERSHELL = r'''
import glob, os, time
while True:
    running = glob.glob(os.path.join(os.environ["FAKE_DIR"], "vram-*"))
    print("SHARED %d" % ((100 + 400 * len(running)) << 20), flush=True)
    time.sleep(0.05)
'''


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return bool(state.strip()) and not state.strip().startswith("Z")


class BenchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.pids = os.path.join(self.tmp, "pids")
        self.out = os.path.join(self.tmp, "out")
        os.mkdir(self.pids)
        for name, source in (("python", FAKE_TRAIN), ("smi", FAKE_SMI), ("powershell", FAKE_POWERSHELL)):
            path = os.path.join(self.tmp, name)
            with open(path, "w") as handle:
                handle.write("#!%s\n%s" % (sys.executable, source))
            os.chmod(path, 0o755)
        saved = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(saved)))
        os.environ["FAKE_DIR"] = self.pids

    def argv(self, *models, label="run", extra=()):
        argv = ["--label", label, "--out", self.out, "--iters", "20", "--warmup", "5",
                "--python", os.path.join(self.tmp, "python"),
                "--nvidia-smi", os.path.join(self.tmp, "smi"), "--powershell", "none",
                "--meminfo", os.path.join(self.tmp, "meminfo"),
                "--sample-s", "0.1", "--settle-s", "0.5", "--grace-s", "3", "--max-seconds", "30"]
        for model in models:
            argv += ["--model", "task=%s,envs=64" % model]
        return argv + list(extra)

    def run_bench(self, *models, label="run", extra=()):
        code = bench.main(self.argv(*models, label=label, extra=extra))
        with open(os.path.join(self.out, label, "result.json")) as handle:
            return code, json.load(handle)

    def read_csv(self, *parts):
        with open(os.path.join(self.out, *parts), newline="") as handle:
            return list(csv.DictReader(handle))

    def assert_no_children(self):
        pids = [int(n.split("-")[1]) for n in os.listdir(self.pids) if n.startswith("pid-")]
        self.assertTrue(pids)
        deadline = time.time() + 5
        while any(map(alive, pids)) and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual([p for p in pids if alive(p)], [])

    def test_window_known_numbers(self):
        # Last model: one iteration per 2 s from t=100. First model: one per 1 s from t=0.5.
        last = [{"t": 100.0 + 2 * i, "collect_s": 1.5, "learn_s": 0.5, "iter_s": 2.0} for i in range(10)]
        first = [{"t": 0.5 + i, "collect_s": float(i), "learn_s": 0.1, "iter_s": 1.0} for i in range(200)]
        start, end = bench.measurement_window(last, warmup=3, iters=8)
        self.assertEqual((start, end), (104.0, 114.0))
        b = bench.window_stats(last, 4096, start, end)
        self.assertEqual((b["iterations"], b["seconds"]), (5, 10.0))
        self.assertAlmostEqual(b["steps_per_s"], 5 * 4096 * 24 / 10.0)
        self.assertEqual(b["median_collection_s"], 1.5)
        a = bench.window_stats(first, 1000, start, end)  # completions 104.5 .. 113.5
        self.assertEqual((a["iterations"], a["seconds"]), (9, 9.0))
        self.assertAlmostEqual(a["steps_per_s"], 24000.0)
        self.assertEqual(a["median_collection_s"], 109.0)
        self.assertEqual(bench.measurement_window(last, 3, 11), (104.0, None))

    def test_one_model(self):
        code, result = self.run_bench("ok")
        self.assertEqual((code, result["ok"], result["reason"]), (0, True, None))
        model = result["models"][0]
        self.assertEqual(model["window"]["iterations"], 15)
        self.assertEqual(model["window"]["median_collection_s"], 0.04)
        self.assertEqual(result["total_steps_per_s"], model["window"]["steps_per_s"])
        self.assertIn("1000000", model["command"])
        self.assertEqual(result["peak"]["vram_used_mib"], 1300)
        self.assertIsNone(result["peak"]["shared_mib"])
        curve = self.read_csv("run", "curve_0.csv")
        self.assertGreaterEqual(len(curve), 20)
        self.assertEqual((curve[4]["iteration"], curve[4]["total_steps"], curve[4]["reward"],
                          curve[4]["episode_length"]), ("4", str(5 * 64 * 24), "2.0", "100.0"))
        self.assertTrue(self.read_csv("run", "samples.csv"))
        self.assertEqual(self.read_csv("gpu_hours.csv")[0]["label"], "run")
        self.assert_no_children()

    def test_two_models_start_one_after_the_other(self):
        code, result = self.run_bench("ok", "stubborn", extra=["--grace-s", "1"])
        self.assertEqual((code, result["ok"]), (0, True), result["reason"])
        first, second = result["models"]
        rows = self.read_csv("run", "curve_0.csv")
        self.assertGreater(second["started_at"], float(rows[4]["time"]))  # 5 iterations done
        self.assertGreater(second["started_at"] - float(rows[0]["time"]), 0.4)  # VRAM settled
        self.assertAlmostEqual(result["total_steps_per_s"],
                               first["window"]["steps_per_s"] + second["window"]["steps_per_s"])
        self.assertNotEqual(first["cwd"], second["cwd"])
        self.assertEqual(second["final_exit_code"], -signal.SIGKILL)  # it ignores SIGINT
        self.assert_no_children()

    def test_train_to_end(self):
        code, result = self.run_bench("ok", "ok", extra=["--train-to-end", "--save-interval", "7"])
        self.assertEqual((code, result["ok"]), (0, True), result["reason"])
        for model in result["models"]:
            self.assertEqual((model["iterations_completed"], model["exit_code_while_running"]), (20, 0))
            command = model["command"]
            self.assertEqual(command[command.index("--agent.max-iterations") + 1], "20")
            self.assertEqual(command[command.index("--agent.save-interval") + 1], "7")
        self.assertEqual(result["window"]["models_finished_inside_window"], [0])
        self.assert_no_children()

    def test_out_of_memory(self):
        code, result = self.run_bench("oom")
        self.assertEqual((code, result["ok"]), (1, False))
        self.assertIn("CUDA out of memory", result["reason"])
        self.assert_no_children()

    def test_early_exit_and_nan(self):
        _, result = self.run_bench("crash", label="crash")
        self.assertIn("exited with code 0 before the window ended", result["reason"])
        _, result = self.run_bench("nan", label="nan")
        self.assertIn("non-finite", result["reason"])
        self.assert_no_children()

    def test_low_vram_rejects_and_critical_vram_stops(self):
        code, result = self.run_bench("hungry", label="low")  # 8200 of 8192: below 512 and 256
        self.assertEqual(code, 1)
        self.assertIn("free VRAM below 512", result["reason"])
        os.environ["FAKE_BASE_MIB"] = "0"  # 7900 used: 292 free, rejected but not stopped
        _, result = self.run_bench("hungry", label="soft")
        self.assertEqual((result["ok"], result["stopped_by"]), (False, None))
        self.assertEqual(result["reasons"], ["free VRAM below 512 MiB"])
        self.assertIsNotNone(result["total_steps_per_s"])
        _, result = self.run_bench("critical", label="critical")
        self.assertEqual(result["stopped_by"], "vram_critical")
        self.assert_no_children()

    def test_shared_memory_and_low_ram(self):
        _, result = self.run_bench("ok", label="shared",
                                   extra=["--powershell", os.path.join(self.tmp, "powershell")])
        self.assertIn("shared GPU memory grew", result["reason"])
        self.assertEqual(result["peak"]["shared_growth_mib"], 400)
        with open(os.path.join(self.tmp, "meminfo"), "w") as handle:
            handle.write("MemTotal: 7800000 kB\nMemAvailable: 100000 kB\n"
                         "SwapTotal: 2000000 kB\nSwapFree: 100000 kB\n")
        _, result = self.run_bench("ok", label="ram")
        self.assertEqual(result["stopped_by"], "ram_critical")
        self.assert_no_children()

    def test_start_refusals(self):
        os.makedirs(self.out)
        with open(os.path.join(self.out, "gpu_hours.csv"), "w") as handle:
            handle.write("label,start,end,seconds\nold,a,b,3550\n")
        code, result = self.run_bench("ok", label="budget", extra=["--budget-hours", "1", "--max-seconds", "60"])
        self.assertEqual((code, result["ok"]), (2, False))
        self.assertIn("budget", result["reason"])
        os.environ["FAKE_BASE_MIB"] = "1600"
        code, result = self.run_bench("ok", label="busy")
        self.assertEqual(code, 2)
        self.assertIn("already uses 1600 MiB", result["reason"])
        self.assertEqual(os.listdir(self.pids), [])  # nothing was started
        self.assertEqual(len(self.read_csv("gpu_hours.csv")), 1)

    def test_max_seconds(self):
        os.environ["FAKE_ITER_S"] = "0.5"
        _, result = self.run_bench("ok", extra=["--max-seconds", "1.5"])
        self.assertEqual(result["stopped_by"], "max_seconds")
        self.assert_no_children()

    def signal_harness(self, number):
        os.environ["FAKE_ITER_S"] = "0.5"
        proc = subprocess.Popen([sys.executable, "-m", "training.pc.bench", *self.argv("ok")],
                                cwd=bench.NAV_ROOT, stdout=subprocess.DEVNULL)
        deadline = time.time() + 10
        while len([n for n in os.listdir(self.pids) if n.startswith("vram-")]) < 1 and time.time() < deadline:
            time.sleep(0.05)
        proc.send_signal(number)
        return proc.wait(timeout=20)

    def test_sigterm_and_ctrl_c(self):
        for number in (signal.SIGTERM, signal.SIGINT):
            shutil.rmtree(self.out, True)
            shutil.rmtree(self.pids)
            os.mkdir(self.pids)
            self.assertEqual(self.signal_harness(number), 1)
            with open(os.path.join(self.out, "run", "result.json")) as handle:
                self.assertIn(number.name, json.load(handle)["reason"])
            self.assert_no_children()

    def test_harness_killed(self):
        self.assertEqual(self.signal_harness(signal.SIGKILL), -signal.SIGKILL)
        self.assert_no_children()


if __name__ == "__main__":
    unittest.main()
