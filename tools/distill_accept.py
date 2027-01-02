"""Acceptance of the distilled student (multi_skill_distilled) against its teachers.

    python -m tools.distill_accept CHECKPOINT --skills walk,kick_from_walk,deep_squat \
        [--seeds 1000-1009] [--trials-per-seed 16] [--teacher NAME=ONNX] [--out-dir D]
        [--sims mjlab,navsim] [--dynamics both] [--final] [--reuse-teacher] [--overwrite]

It exports one ONNX per selected skill from the checkpoint and writes D/report.json with
  skills   each skill in mjlab (training.evaluate) and in nav.sim (tools.nav_accept), student and
           teacher on the same seeds;
  walk     the walk test below, because walk has no evaluator;
  changes  walk -> skill and skill -> walk with the student on both sides, in mjlab
           (training.distill.Chain) and in nav.sim (the trials of tools.nav_accept). The teachers
           run the same episodes for comparison.

Limits (training/reports/pass_marks.md, row multi_skill_distilled), for 160 trials:
  skill    student successes >= 95% of the teacher's, lost <= teacher + 2, and the mean limits of
           the teacher's row. The per-trial limits are inside "success".
  change   successes >= 152 and lost <= 2.
"pass" is true only for a complete run of 160 trials. "criteria_met" ignores the trial count.

A change succeeds when it happens without a loss and, for a settled change, without a timeout.
A loss before the change back is counted for walk -> skill, a later one for skill -> walk. A trial
lost before a change is a failed trial of that change too.

Walk test (NOT one of the approved limits; a proposal to approve before the final run): the fixed
velocity commands of WALK_COMMANDS, 8 s each, one per trial. A teacher trial succeeds when it
is not lost. A student trial succeeds when it is not lost and its mean velocity error (after the
first second) is not above the error of the teacher's trial with the same seed and number by more
than WALK_MARGIN. Then the skill rule above applies.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np

from nav import policies as pol
from nav import sim as simmod
from nav.stats import wilson_ci
from tools import nav_accept as na
from training import baselines as bl
from training import distill
from training import evaluate as ev
from training import marks

NAV = Path(__file__).resolve().parents[1]
OUT_DIR = NAV / "reports" / "eval" / "distill"
EXPORTS = NAV / "training" / "runs" / "exports"
# The teachers that have passed. Give every other one with --teacher NAME=ONNX.
TEACHERS = dict(
    kick_from_walk=EXPORTS / "kick_from_walk/c03_model_1998/kick_from_walk.onnx",
    deep_squat=EXPORTS / "deep_squat/c10_model_1998/deep_squat.onnx",
)

TRIALS = marks.TRIALS_REQUIRED
MIN_CHANGE_PASSES, MAX_CHANGE_LOST = marks.MIN_PASSES, 2
TEACHER_SHARE, EXTRA_LOST = 0.95, 2
CHANGES = ("walk_to_skill", "skill_to_walk")
# The locked walker stands still below about 0.22 m/s and for pure sideways, backward or 1 rad/s
# turn commands. At that edge a trial is a coin toss, so every command here is one it follows.
WALK_COMMANDS = ((0.35, 0.0, 0.0), (0.45, 0.0, 0.0), (0.30, 0.20, 0.0), (0.30, -0.20, 0.0),
                 (0.0, 0.0, 1.5), (0.0, 0.0, -1.5), (0.35, 0.0, 0.5), (0.35, 0.0, -0.5))
WALK_S, WALK_SKIP_S = 8.0, 1.0
# 99th percentile of the walker against itself with 1e-3 rad of action noise (seeds 1000-1009,
# mjlab): reports/eval/distill/walk_control.json. Smaller margins fail the walker itself.
WALK_MARGIN = dict(velocity_error_m_s=0.05, yaw_error_rad_s=0.17)


# ---------------------------------------------------------------- judging


def score(passes: int, trials: int, **extra) -> dict:
    return dict(passes=passes, trials=trials, wilson95=list(wilson_ci(passes, trials)), **extra)


def judge_skill(teacher: dict, student: dict) -> dict:
    """teacher, student: dicts with passes, trials, lost and failed_mean_limits."""
    ratio = student["passes"] / teacher["passes"] if teacher["passes"] else None
    need = math.ceil(TEACHER_SHARE * teacher["passes"] - 1e-9)
    criteria = dict(
        successes=teacher["passes"] > 0 and student["passes"] >= need,
        lost=student["lost"] <= teacher["lost"] + EXTRA_LOST,
        mean_limits=not student["failed_mean_limits"],
    )
    same_n = teacher["trials"] == student["trials"]
    met = same_n and all(criteria.values())
    return dict(teacher=teacher, student=student, ratio_to_teacher=ratio, min_passes=need,
                max_lost=teacher["lost"] + EXTRA_LOST, criteria=criteria, criteria_met=met,
                **{"pass": met and student["trials"] == TRIALS})


def judge_change(rows: list[dict]) -> dict:
    """rows: one dict(passed, lost) per trial."""
    passes, lost = sum(r["passed"] for r in rows), sum(r["lost"] for r in rows)
    met = bool(rows) and passes >= math.ceil(MIN_CHANGE_PASSES / TRIALS * len(rows) - 1e-9) \
        and lost <= MAX_CHANGE_LOST
    return score(passes, len(rows), lost=lost, criteria_met=met,
                 **{"pass": met and len(rows) == TRIALS})


def navsim_changes(trials: list[dict]) -> dict:
    """The two changes of each trial of tools.nav_accept."""
    out = {name: [] for name in CHANGES}
    for t in trials:
        part, results = t["fall_part"], {k: v["result"] for k, v in t["changes"].items()}
        to_lost = part in ("walk_before", "change_to_skill", "skill")
        out["walk_to_skill"].append(dict(
            passed=results["walk_to_skill"] == "ok" and not to_lost, lost=to_lost))
        out["skill_to_walk"].append(dict(
            passed=results["skill_to_walk"] == "ok" and t["lost"] is None,
            lost=part in ("change_back", "stand_hold", "walk_after")))
    return out


def walk_scores(teacher: list[dict], student: list[dict]) -> tuple[dict, dict]:
    """teacher, student: trials dict(seed, env, command, lost, velocity_error_m_s,
    yaw_error_rad_s) of the walk test, in the same order."""
    if [(t["seed"], t["env"]) for t in teacher] != [(t["seed"], t["env"]) for t in student]:
        raise ValueError("teacher and student did not run the same walk trials")

    def mean(trials, key):
        x = [t[key] for t in trials if t[key] is not None]
        return float(np.mean(x)) if x else None

    reference = {}  # for a teacher trial without an error: the teacher's mean for that command
    for key in WALK_MARGIN:
        for t in teacher:
            same = [u for u in teacher if u["command"] == t["command"]]
            reference[key, t["seed"], t["env"]] = t[key] if t[key] is not None else mean(same, key)

    def passed(t):
        for key, margin in WALK_MARGIN.items():
            limit = reference[key, t["seed"], t["env"]]
            if t[key] is None or limit is None or t[key] > limit + margin:
                return False
        return t["lost"] is None

    out = []
    for trials, good in ((teacher, lambda t: t["lost"] is None), (student, passed)):
        out.append(score(
            sum(good(t) for t in trials), len(trials),
            lost=sum(t["lost"] is not None for t in trials), failed_mean_limits=[],
            **{f"mean_{key}": mean(trials, key) for key in WALK_MARGIN}))
    return out[0], out[1]


# ---------------------------------------------------------------- walk test


class WalkDriver:
    """A driver of training.evaluate.rollout: one fixed velocity command per env."""

    def __init__(self, policy):
        self.policy = policy

    def begin(self, env, ball_xy):
        n = env.num_envs
        self.skill_start = np.zeros(n, dtype=np.int64)
        self.ball_start, self.notes = ball_xy.copy(), [{} for _ in range(n)]
        self.cmd = np.array([WALK_COMMANDS[i % len(WALK_COMMANDS)] for i in range(n)], np.float32)

    def __call__(self, env, k, x):
        x = x.copy()
        for name in ("head_pose", "body_pose"):
            x[:, slice(*distill.layout.OBS[name])] = 0.0
        x[:, slice(*distill.layout.OBS["mouth"])] = ev.MOUTH_IDLE
        x[:, slice(*distill.layout.OBS["twist"])] = self.cmd
        return self.policy(x)


def walk_record(seed, env, command, lost, lin, yaw) -> dict:
    return dict(seed=seed, env=env, command=list(command), lost=lost,
                velocity_error_m_s=float(np.mean(lin)) if len(lin) else None,
                yaw_error_rad_s=float(np.mean(yaw)) if len(yaw) else None)


def mjlab_walk(policy, seeds, envs) -> list[dict]:
    out = []
    for seed in seeds:
        gc.collect()
        driver = WalkDriver(policy)
        R = distill.rollout_env("walk", seed, envs, WALK_S, driver)
        dt = R["dt"]
        first = round(WALK_SKIP_S / dt)
        for i in range(envs):
            ok, cmd = R["ok"][first:, i], driver.cmd[i]
            lin = np.linalg.norm(R["vxy_b"][first:, i][ok] - cmd[:2], axis=1)
            yaw = np.abs(R["yaw_b"][first:, i][ok] - cmd[2])
            out.append(walk_record(seed, i, [float(v) for v in cmd],
                                   ev.lost_reason(R, i, dt), lin, yaw))
    return out


def navsim_walk(key: str, dynamics: str, seeds, n) -> list[dict]:
    s = simmod.Sim("flat", key, robot="walk", record=False, dynamics=dynamics)
    out = []
    for seed in seeds:
        for draw in na.draw_trials(seed, n):
            s.reset(draw["sim_seed"], start_pose=(0.0, 0.0, 0.0),
                    extra={k: draw[k] for k in ("vin", "vin_drop_gain")})
            cmd = np.array(WALK_COMMANDS[draw["env"] % len(WALK_COMMANDS)])
            lin, yaw, lost = [], [], None
            for k in range(round(WALK_S / simmod.CONTROL_DT)):
                gt, _ = s.step(cmd)
                q = gt.quat / np.linalg.norm(gt.quat)
                g = s._quat_rotate_inverse(q, np.array([0.0, 0.0, -1.0]))
                if not (np.isfinite(s.data.qpos).all() and np.isfinite(s.data.qvel).all()):
                    lost = "non-finite state"
                elif gt.fallen or g[2] > ev.FALL_GRAVITY_Z:
                    lost = "fall"
                if lost:
                    lost = f"{lost} at {(k + 1) * simmod.CONTROL_DT:.2f} s"
                    break
                if k >= round(WALK_SKIP_S / simmod.CONTROL_DT):
                    lin.append(np.linalg.norm(gt.lin_vel_body[:2] - cmd[:2]))
                    yaw.append(abs(s.data.qvel[s.fj_vadr + 5] - cmd[2]))
            out.append(walk_record(seed, draw["env"], cmd.tolist(), lost, lin, yaw))
    return out


# ---------------------------------------------------------------- skills


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ev._clean(data), indent=1) + "\n")


def _reused(path: Path, reuse: bool, **same) -> dict | None:
    """An earlier teacher or baseline report made with the same files and settings."""
    if not (reuse and path.is_file()):
        return None
    report = json.loads(path.read_text())
    if any(report.get(k) != v for k, v in same.items()):
        return None
    print(f"reusing {path}", flush=True)
    return report


def _failed_means(acceptance: dict) -> list[str]:
    means = acceptance["mean_limits"]
    if "loads" in acceptance:  # carry_walk: one set of mean limits for each load
        return [f"{load} {k}" for load, m in means.items() for k, v in m.items() if not v["passed"]]
    return [k for k, v in means.items() if not v["passed"]]


def _mjlab_call(args, fn, *values):
    """Release native simulator allocations between batches on small WSL hosts."""
    if not getattr(args, "isolate_mjlab", False):
        return fn(*values)
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        return pool.submit(fn, *values).result()


def _walk_or_change(task, walker, skill, seeds, envs, teacher):
    walk = distill._numpy(distill.make_teacher("walk", walker)) if teacher else ev.OnnxPolicy(walker)
    if task == "walk":
        return mjlab_walk(walk, seeds, envs)
    return mjlab_changes(task, walk, ev.OnnxPolicy(skill), seeds, envs)


def _evaluate_skill(task, onnx, seeds, envs, seconds, path, base_path):
    return ev.evaluate(task, ev.Driver(onnx), seeds, envs, seconds, path,
                       baseline=base_path, overwrite=True)


def mjlab_skill(task, teacher: Path, student: Path, args, out: Path) -> dict:
    envs = args.trials_per_seed * (3 if task == "carry_walk" else 1)  # trials for each load
    seconds = ev.SECONDS[task]
    same = dict(task=task, seeds=args.seed_list, envs_per_seed=envs, seconds=seconds,
                start_mode="mid-stride" if task in ev.FROM_WALK else None)
    base_path = None
    if task in bl.BASELINES and not args.no_baseline:
        base_path = out / f"base_{task}.json"
        if _reused(base_path, args.reuse_teacher, **same) is None:
            _mjlab_call(args, bl.main, [task, "--seeds", ",".join(map(str, args.seed_list)), "--envs", str(envs),
                     "--out", str(base_path), "--overwrite"])
    reports = {}
    for who, onnx in (("teacher", teacher), ("student", student)):
        path = out / f"{task}_{who}.json"
        report = None
        if who == "teacher":
            record = ev.file_record(base_path) if base_path else None
            report = _reused(path, args.reuse_teacher, onnx_sha256=ev.file_record(onnx)["sha256"],
                             **same)
            if report and report.get("baseline_report") != record:
                report = None
        if report is None:
            report = _mjlab_call(args, _evaluate_skill, task, onnx, args.seed_list, envs,
                                 seconds, path, base_path)
            ev.write_report(path, report)
        reports[who] = report, path

    def summary(who):
        report, path = reports[who]
        acc = report["acceptance"]
        return score(acc["passes"], acc["trials"], lost=acc["lost"],
                     failed_mean_limits=_failed_means(acc), onnx_sha256=report["onnx_sha256"],
                     report=str(path), command=report["command"])

    out_row = judge_skill(summary("teacher"), summary("student"))
    starts = [[t["start_sha1"] for t in reports[w][0]["trials"]] for w in ("teacher", "student")]
    out_row["same_start_states"] = starts[0] == starts[1]
    return out_row


def navsim_skill(task, mode, teacher: Path, student: Path, walker: Path, args, out: Path):
    """(skill row, change rows of the student, change rows of the teacher). The student runs with
    its own walk export as the walker, the teacher with the locked walker."""
    seeds, n = args.seed_list, args.trials_per_seed
    common = dict(final=args.final)
    base = None
    if task in na.BASELINES and not args.no_baseline:
        base_path = out / f"base_{task}_{mode}.json"
        base = na.run(task, mode, seeds, n, baseline=True, walker="walk", **common)
        _write(base_path, base)
    reports = {}
    for who, onnx, walk in (("teacher", teacher, "walk"), ("student", student, str(walker))):
        path = out / f"{task}_{who}_{mode}.json"
        report = None
        if who == "teacher":
            report = _reused(path, args.reuse_teacher and base is None,
                             onnx_sha256=ev.file_record(onnx)["sha256"], seeds=seeds,
                             trials_per_seed=n, dynamics=mode,
                             code_sha256={p: na._sha(NAV / p) for p in (
                                 "nav/sim.py", "tools/nav_accept.py", "training/evaluate.py",
                                 "training/marks.py")})
        if report is None:
            report = na.run(task, mode, seeds, n, onnx=onnx, walker=walk, **common)
            if base is not None:  # the time limits compare with the baseline, seed by seed
                acc = marks.acceptance(task, report["trials"], {}, {}, base["trials"])
                report.update(acceptance=acc, accepted=acc["pass"],
                              failed_limits=na.failed_limits(report["trials"], acc),
                              baseline_onnx_sha256=base["onnx_sha256"])
            _write(path, report)
        reports[who] = report, path

    def summary(who):
        report, path = reports[who]
        acc = report["acceptance"]
        return score(acc["passes"], acc["trials"], lost=acc["lost"],
                     failed_mean_limits=_failed_means(acc), onnx_sha256=report["onnx_sha256"],
                     walker_sha256=report["walker"]["sha256"], report=str(path),
                     command=report["command"])

    changes = {w: navsim_changes(reports[w][0]["trials"]) for w in reports}
    return judge_skill(summary("teacher"), summary("student")), changes


def mjlab_changes(task, walk, skill, seeds, envs) -> dict:
    """walk, skill: numpy obs [B,65] -> action [B,15]."""
    rows = {name: [] for name in CHANGES}
    for seed in seeds:
        gc.collect()
        chain = distill.Chain(task, walk, skill, seed=seed)
        R = distill.chain_rollout(chain, envs)
        for trial in chain.trials(R):
            for name in CHANGES:
                rows[name].append(trial[name])
    return rows


def change_report(student: dict, teacher: dict) -> dict:
    out = {}
    for name in CHANGES:
        row = judge_change(student[name])
        ref = judge_change(teacher[name])
        row["teacher"] = {k: ref[k] for k in ("passes", "trials", "wilson95", "lost")}
        row["ratio_to_teacher"] = row["passes"] / ref["passes"] if ref["passes"] else None
        out[name] = row
    return out


# ---------------------------------------------------------------- driver


def teacher_paths(skills, given: list[str]) -> dict[str, Path]:
    paths = dict(TEACHERS)
    for item in given:
        name, sep, path = item.partition("=")
        if not sep or name not in distill.ORDER:
            raise SystemExit(f"error: --teacher takes NAME=ONNX, got {item!r}")
        paths[name] = Path(path)
    if "walk" not in paths:
        paths["walk"] = pol.resolve(pol.verified_entry("walk"))
    missing = [s for s in skills if s not in paths or not Path(paths[s]).is_file()]
    if missing:
        raise SystemExit(f"error: no teacher ONNX for {', '.join(missing)}; "
                         "pass --teacher NAME=ONNX")
    return {s: Path(paths[s]).resolve() for s in skills}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Acceptance of the distilled student.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--skills", type=distill.select_skills, default=distill.ORDER)
    p.add_argument("--teacher", action="append", default=[], metavar="NAME=ONNX")
    p.add_argument("--seeds", default="1000-1009")
    p.add_argument("--trials-per-seed", type=int, default=16)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--sims", default="mjlab,navsim")
    p.add_argument("--dynamics", choices=("training", "infer", "both"), default="both")
    p.add_argument("--final", action="store_true", help="permit seeds 4000-4009")
    p.add_argument("--reuse-teacher", action="store_true",
                   help="read teacher reports of --out-dir that match, do not run them again")
    p.add_argument("--isolate-mjlab", action="store_true",
                   help="use a fresh CPU process per mjlab trial batch to bound memory use")
    p.add_argument("--no-baseline", action="store_true",
                   help="skip the baselines; the time limits of kick and pick then fail")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    args.seed_list = ev.parse_seeds(args.seeds)
    na.check_seeds(args.seed_list, args.final)
    skills, sims = args.skills, tuple(args.sims.split(","))
    if not set(sims) <= {"mjlab", "navsim"}:
        raise SystemExit(f"error: --sims takes mjlab,navsim; got {args.sims!r}")
    if "walk" not in skills:
        raise SystemExit("error: the changes need walk in --skills")
    modes = ("training", "infer") if args.dynamics == "both" else (args.dynamics,)
    out = args.out_dir.resolve()
    report_path = out / "report.json"
    if report_path.exists() and not args.overwrite:
        raise SystemExit(f"error: {report_path} exists. Use --overwrite to replace it.")
    teachers = teacher_paths(skills, args.teacher)

    students = {}
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    for skill in skills:  # a checkpoint with another skill order stops here
        students[skill] = out / "onnx" / f"{skill}.onnx"
        distill.export_skill(args.checkpoint, skill, students[skill], skills)
        distill.check_onnx(students[skill], skills)

    report = dict(
        command=na.command_line(),
        checkpoint=ev.file_record(args.checkpoint),
        skill_order=list(skills),
        seeds=args.seed_list, trials_per_seed=args.trials_per_seed,
        trials=len(args.seed_list) * args.trials_per_seed, trials_required=TRIALS,
        final_seeds=tuple(args.seed_list) == ev.FINAL_SEEDS,
        sims=list(sims), dynamics=list(modes),
        onnx=dict(student={s: ev.file_record(q) for s, q in students.items()},
                  teacher={s: ev.file_record(q) for s, q in teachers.items()}),
        code_sha256={c: na._sha(NAV / c) for c in (
            "training/distill.py", "tools/distill_accept.py", "training/evaluate.py",
            "training/marks.py", "tools/nav_accept.py", "nav/sim.py")},
        mjlab_change_imu_lag_max=distill.WALK_IMU_LAG,
        walk_test=dict(status="proposed limit, not approved", commands=WALK_COMMANDS,
                       seconds=WALK_S, skipped_s=WALK_SKIP_S, margin=WALK_MARGIN),
        skills={s: {} for s in skills}, changes={s: {} for s in skills if s != "walk"},
        not_evaluated=[],
    )


    def walk_row(teacher_trials, student_trials, name):
        row = judge_skill(*walk_scores(teacher_trials, student_trials))
        path = out / f"walk_{name}.json"
        _write(path, dict(command=report["command"], teacher=teacher_trials,
                          student=student_trials))
        row["report"] = str(path)
        return row

    if "mjlab" in sims:
        envs = args.trials_per_seed
        report["skills"]["walk"]["mjlab"] = walk_row(
            _mjlab_call(args, _walk_or_change, "walk", teachers["walk"], None, args.seed_list, envs, True),
            _mjlab_call(args, _walk_or_change, "walk", students["walk"], None, args.seed_list, envs, False),
            "mjlab")
        for task in skills[:]:
            if task == "walk":
                continue
            report["skills"][task]["mjlab"] = mjlab_skill(
                task, teachers[task], students[task], args, out / "mjlab")
            report["changes"][task]["mjlab"] = change_report(
                _mjlab_call(args, _walk_or_change, task, students["walk"], students[task],
                            args.seed_list, envs, False),
                _mjlab_call(args, _walk_or_change, task, teachers["walk"], teachers[task],
                            args.seed_list, envs, True))
    if "navsim" in sims:
        for mode in modes:
            key = f"navsim_{mode}"
            report["skills"]["walk"][key] = walk_row(
                navsim_walk("walk", mode, args.seed_list, args.trials_per_seed),
                navsim_walk(str(students["walk"]), mode, args.seed_list, args.trials_per_seed),
                key)
            for task in skills:
                if task == "walk":
                    continue
                if task not in na.TASKS:
                    report["not_evaluated"].append(
                        f"{task} {key}: tools/nav_accept.py has no {task}")
                    continue
                row, changes = navsim_skill(task, mode, teachers[task], students[task],
                                            students["walk"], args, out / "navsim")
                report["skills"][task][key] = row
                report["changes"][task][key] = change_report(changes["student"], changes["teacher"])

    rows = [(f"{s} {sim}", r) for s, by in report["skills"].items() for sim, r in by.items()]
    rows += [(f"{s} {sim} {name}", r) for s, by in report["changes"].items()
             for sim, c in by.items() for name, r in c.items()]
    complete = (set(sims) == {"mjlab", "navsim"} and not report["not_evaluated"])
    report["criteria_met"] = complete and all(r["criteria_met"] for _, r in rows)
    report["pass"] = complete and all(r["pass"] for _, r in rows)
    _write(report_path, report)

    for name, r in rows:
        if "student" in r:
            t, s = r["teacher"], r["student"]
            print(f"{name}: student {s['passes']}/{s['trials']} lost {s['lost']}, teacher "
                  f"{t['passes']}/{t['trials']} lost {t['lost']}, criteria met {r['criteria_met']}")
        else:
            print(f"{name}: student {r['passes']}/{r['trials']} lost {r['lost']}, teacher "
                  f"{r['teacher']['passes']}, criteria met {r['criteria_met']}")
    print(f"pass {report['pass']}; wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
