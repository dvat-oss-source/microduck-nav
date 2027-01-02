"""Every action the microduck can physically perform, how it is implemented, and how it chains.

The robot: ~25 cm biped, 15 Dynamixel XL330 servos at 50 Hz policy rate
    legs  (x2)  hip_yaw, hip_roll, hip_pitch, knee, ankle
    head        neck_pitch, head_pitch, head_yaw, head_roll, mouth (jaw motor, mouth-v1 models)
No arms, IMU in the trunk, ~7.4 V battery (6.5-8.2).
XL330 stall torque is ~0.6 N.m, so ballistic actions (jumping, running) are out of reach.

impl:
    learned      an existing ONNX policy in policies.lock.json
    heuristic    a closed-loop controller over a learned base policy's command channels (behaviors.py)
    nav          planner / follower / FSM driven (nav/fsm.py)
    composite    a fixed chain of the above
    new_policy   a new learned policy, defined as a training task in training/microduck_nav_tasks
    hardware     needs a hardware variant (roller skates) the nav Sim does not model
    infeasible   ruled out by the hardware; kept so nobody re-proposes it without new hardware

pre / eff are declarative so the task planner (task_planner.py) can chain actions:
    posture     standing | sitting | fallen
    at          a place name or None;  near: an object name or None
    facts       set of strings, e.g. "kicked:ball", "scanned"
Values "$place" / "$object" are bound to the action's grounded parameter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from .. import mission as M
from . import behaviors as B
from . import skills as S


@dataclass
class ActionSpec:
    name: str
    category: str
    impl: str
    summary: str
    policies: tuple = ()
    params: tuple = ()                 # planner-grounded types: "place" | "object"
    pre: dict = field(default_factory=dict)
    eff: dict = field(default_factory=dict)
    cost_s: float = 2.0                # expected duration, used as planner cost
    factory: Callable | None = None    # (**params) -> Skill
    training_task: str | None = None   # mjlab task id that trains it (existing or new)
    status: str = "implemented"        # verified | implemented | experimental | spec
    notes: str = ""

    def refusal(self, lock: dict | None, allow_experimental: bool) -> str | None:
        """Why this action cannot run, or None."""
        if not self.available(lock):
            if self.impl == "infeasible":
                return f"{self.name}: infeasible ({self.notes})"
            if self.impl == "hardware":
                return f"{self.name}: needs other hardware ({self.notes})"
            missing = [p for p in self.policies if lock is not None and p not in lock]
            return f"{self.name}: " + (f"no trained policy {missing[0]}" if missing else "no factory")
        if not allow_experimental and self.status_in(lock) == "experimental":
            return f"{self.name}: experimental (needs allow_experimental)"
        return None

    def status_in(self, lock: dict | None = None) -> str:
        """The status with the lock's word on the policies: a learned skill follows its lock entry, so that a new
        file and lock entry are enough to change it."""
        lock = lock or {}
        marks = [lock[p]["status"] for p in self.policies if "status" in lock.get(p, {})]
        if "experimental" in marks:
            return "experimental"
        if marks and self.impl in ("learned", "new_policy") and self.status != "spec":
            return "verified"
        return self.status

    def available(self, lock: dict | None = None) -> bool:
        if self.factory is None or self.impl in ("infeasible", "hardware"):
            return False
        if lock is None:
            return True
        return all(p in lock for p in self.policies)


STAND = {"posture": "standing"}
UPRIGHT = {"posture": ("standing", "sitting")}


def _bs(behavior_cls, policy="velstand"):
    return lambda **kw: S.BehaviorSkill(behavior_cls(**kw), policy=policy)


CATALOG: list[ActionSpec] = [
    # ------------------------------------------------------------------ locomotion
    ActionSpec("goto", "locomotion", "nav", "Plan a lattice path and track it with the MPPI/RPP follower.",
               ("velstand",), ("place",), STAND, {"at": "$place", "near": None}, 12.0,
               lambda place: S.GotoSkill(place), "Mjlab-VelStand-Rough-Backlash-MicroDuck", "verified"),
    ActionSpec("approach", "locomotion", "nav", "Goto a pose 0.25 m in front of an object, facing it.",
               ("velstand",), ("object",), STAND, {"near": "$object", "at": None}, 10.0,
               lambda object, **kw: S.ApproachSkill(object, **kw), status="verified"),
    ActionSpec("walk_velocity", "locomotion", "heuristic", "Constant body-frame twist for a duration.",
               ("velstand",), (), STAND, {"add": ["walked"], "at": None, "near": None}, 2.0,
               lambda vx=0.25, policy="velstand", **kw: S.BehaviorSkill(B.WalkVelocity(vx=vx, **kw), policy=policy),
               status="verified", notes="policy=KEY drives another walker"),
    ActionSpec("walk_distance", "locomotion", "heuristic", "Walk N metres forward/sideways/back, heading held.",
               ("velstand",), (), STAND, {"add": ["walked"], "at": None, "near": None}, 4.0,
               lambda distance=0.3, speed=0.25, policy="velstand", **kw: S.BehaviorSkill(
                   B.WalkDistance(distance, speed=speed, **kw), policy=policy),
               status="verified",
               notes="policy=KEY drives another walker; on the jaw model velstand often does not start below 0.25"),
    ActionSpec("strafe", "locomotion", "heuristic", "Side-step left/right.",
               ("velstand",), (), STAND, {"add": ["sidestepped"], "at": None, "near": None}, 3.0,
               lambda distance=0.2, **kw: S.BehaviorSkill(B.Strafe(distance, **kw)), status="verified"),
    ActionSpec("back_up", "locomotion", "heuristic", "Walk backwards.",
               ("velstand",), (), STAND, {"add": ["backed_up"], "at": None, "near": None}, 3.0,
               lambda distance=0.15, **kw: S.BehaviorSkill(B.BackUp(distance, **kw)), status="experimental",
               notes="on the jaw model velstand often does not start backwards from rest"),
    ActionSpec("turn_in_place", "locomotion", "heuristic", "Rotate by an angle / to a heading, closed loop on yaw.",
               ("velstand",), (), STAND, {"add": ["turned"]}, 3.0,
               lambda angle=None, heading=None, **kw: S.BehaviorSkill(B.TurnInPlace(
                   angle=math.pi / 2 if angle is None and heading is None else angle, heading=heading, **kw),
                   policy="velstand"), status="verified"),
    ActionSpec("turn_toward", "locomotion", "heuristic", "Face an object.",
               ("velstand",), ("object",), STAND, {"add": ["facing:$object"]}, 2.0,
               lambda object: S.BehaviorSkill(B.TurnToward(object)), status="verified"),
    ActionSpec("orbit", "locomotion", "heuristic", "Circle an object while facing it (inspect, line up).",
               ("velstand",), ("object",), STAND, {"near": "$object", "at": None}, 8.0,
               lambda object, **kw: S.BehaviorSkill(B.Orbit(object, **kw)), status="verified"),
    ActionSpec("follow", "locomotion", "heuristic", "Keep a set distance behind a moving object/person.",
               ("velstand",), ("object",), STAND, {"near": "$object", "at": None}, 10.0,
               lambda object, **kw: S.BehaviorSkill(B.FollowTarget(object, **kw)), status="verified"),
    ActionSpec("unstick", "locomotion", "heuristic", "Back off and turn away when blocked.",
               ("velstand",), (), STAND, {"add": ["unstuck"]}, 4.0, _bs(B.Unstick),
               notes="velstand sometimes does not start the back-off (dev seed 1); not verified"),
    ActionSpec("patrol", "locomotion", "composite", "Visit a list of places in a loop (goto chain).",
               ("velstand",), (), STAND, {"add": ["patrolled"]}, 40.0, lambda **kw: M.patrol(**kw), status="verified",
               notes="nav.mission.patrol(); needs a NavStack"),
    ActionSpec("explore", "locomotion", "composite", "Visit every room of the map, scanning in each.",
               ("velstand",), (), STAND, {"add": ["explored"]}, 90.0, lambda **kw: M.explore(**kw),
               status="verified", notes="nav.mission.explore(); needs a NavStack"),
    ActionSpec("walk_rough", "locomotion", "learned", "Walk over 4 cm steps / 17 deg slopes (HardRough walker).",
               ("velocity_hard",), (), STAND, {"add": ["walked_rough"], "at": None, "near": None}, 10.0,
               lambda distance=0.5, **kw: S.BehaviorSkill(B.WalkDistance(distance, **kw), policy="velocity_hard"),
               "Mjlab-Velocity-HardRough-MicroDuck", "experimental",
               "run on a flat floor only; iter 4750 partial training"),
    ActionSpec("turn_in_place_fast", "locomotion", "new_policy", "Dedicated yaw specialist (+-2.5 rad/s, no drift).",
               ("turn_fast",), (), STAND, {"add": ["turned"]}, 1.5,
               lambda angle=None, heading=None, **kw: S.BehaviorSkill(B.TurnInPlace(
                   angle=math.pi / 2 if angle is None and heading is None else angle, heading=heading,
                   wz_max=2.5, **kw), policy="turn_fast"),
               "Mjlab-TurnInPlace-Flat-MicroDuck", "experimental",
               "not compared with velstand, so turn_in_place keeps velstand"),
    ActionSpec("carry_walk", "locomotion", "new_policy", "Walk while holding a 10-40 g object in the mouth.",
               ("carry_walk",), (), {"posture": "standing", "facts": ["holding"]},
               {"add": ["carried"], "at": None, "near": None}, 12.0, lambda **kw: S.CarryWalk(**kw),
               "Mjlab-CarryWalk-Flat-MicroDuck", "verified",
               "walks straight; accepted with 10-40 g loads as a force, not with a held object"),
    # ------------------------------------------------------------------ posture
    ActionSpec("sit", "posture", "learned", "Sit down (posture-flag sitstand policy).",
               ("sitstand",), (), STAND, {"posture": "sitting"}, 4.0, lambda **kw: S.PostureSkill("sit", **kw),
               "Mjlab-SitStand-Flat-MicroDuck", "verified"),
    ActionSpec("stand", "posture", "learned", "Stand up from sitting.",
               ("sitstand", "velstand"), (), {"posture": "sitting"}, {"posture": "standing"}, 4.0,
               lambda **kw: S.PostureSkill("stand", **kw), "Mjlab-SitStand-Flat-MicroDuck", "verified"),
    ActionSpec("recover", "posture", "learned", "Get up from a fall (front / back).",
               ("velstand", "stand"), (), {"posture": "fallen"}, {"posture": "standing", "at": None, "near": None},
               2.0, lambda **kw: S.RecoverSkill(**kw), "Mjlab-VelStand-Rough-Backlash-MicroDuck", "verified"),
    ActionSpec("lean", "posture", "heuristic", "Tilt the trunk (roll/pitch up to ~10 deg) while standing.",
               ("velstand",), (), STAND, {"add": ["leaned"]}, 1.5, lambda **kw: S.BehaviorSkill(B.Lean(**kw)),
               status="verified"),
    ActionSpec("crouch", "posture", "heuristic", "Lower the trunk ~2 cm (duck under, brace). Needs the jaw model.",
               ("deep_squat",), (), STAND, {"add": ["crouched"]}, 1.5, lambda **kw: S.BehaviorSkill(B.Crouch(**kw)),
               notes="velstand does not follow the height command; holds deep_squat at a partial phase"),
    ActionSpec("lie_down", "posture", "new_policy", "Lie on the belly and get back up (rest pose).",
               ("lie_down",), (), STAND, {"add": ["rested"]}, 13.0, lambda **kw: S.LieDown(**kw),
               "Mjlab-LieDown-Flat-MicroDuck", "experimental", "often fails to get up, mostly in training dynamics"),
    # ------------------------------------------------------------------ perception / gaze
    ActionSpec("look_at", "gaze", "heuristic", "Point the head at an object and track it (also while walking).",
               ("velstand",), ("object",), UPRIGHT, {"add": ["seen:$object"]}, 2.0,
               lambda object, **kw: S.BehaviorSkill(B.LookAt(object, **kw)), status="verified"),
    ActionSpec("look_around", "gaze", "heuristic", "Sweep the head left/right (search, fiducial localisation).",
               ("velstand",), (), UPRIGHT, {"add": ["scanned"]}, 3.0, _bs(B.HeadScan), status="verified"),
    ActionSpec("localize", "gaze", "nav", "Active look until the fiducial localiser converges (NavFSM 'localize').",
               ("velstand",), (), STAND, {"add": ["localized"]}, 6.0, lambda **kw: S.LocalizeSkill(**kw),
               status="verified", notes="NavFSM active look (learned+fiducial localiser); needs a NavStack"),
    ActionSpec("nod", "gaze", "heuristic", "'Yes' nod.", ("velstand",), (), UPRIGHT, {"add": ["nodded"]}, 1.2,
               _bs(B.Nod), status="verified"),
    ActionSpec("shake_head", "gaze", "heuristic", "'No' head shake.", ("velstand",), (), UPRIGHT, {"add": ["shook_head"]}, 1.2,
               _bs(B.ShakeHead), status="verified"),
    ActionSpec("tilt_head", "gaze", "heuristic", "Curious head tilt.", ("velstand",), (), UPRIGHT, {"add": ["tilted_head"]}, 1.0,
               _bs(B.TiltHead), status="verified"),
    # ------------------------------------------------------------------ object interaction
    ActionSpec("kick", "manipulation", "nav", "Approach, stage, run-in and kick a ball in a direction.",
               ("velstand", "kick_right", "kick_left"), ("object",), STAND,
               {"add": ["kicked:$object"], "near": None, "at": None}, 25.0,
               lambda object, **kw: S.KickSkill(object, **kw), "Mjlab-BallKick-Flat-MicroDuck", "verified",
               "contract-gated by NavFSM: needs walk morphology + the benchmark ball (nav.skills.benchmark_ball_sim); "
               "refuses with skill_*_mismatch otherwise"),
    ActionSpec("kick_in_place", "manipulation", "learned", "Kick a ball already at the foot (no approach).",
               ("kick_right",), ("object",), {"posture": "standing", "near": "$object"},
               {"add": ["kicked:$object"]}, 4.0, lambda object=None, **kw: S.kick_in_place(**kw),
               "Mjlab-BallKick-Flat-MicroDuck", "verified"),
    ActionSpec("push_ball", "manipulation", "heuristic", "Dribble a ball to a goal by lining up and walking through it.",
               ("velstand",), ("object",), STAND, {"add": ["delivered:$object"], "near": "$object", "at": None},
               30.0, lambda object, **kw: S.BehaviorSkill(B.PushBallTo(object, **kw)), status="experimental",
               notes="can time out"),
    ActionSpec("ground_pick", "manipulation", "learned", "Crouch to bring the mouth to the floor and rise (scoop).",
               ("pick",), ("object",), {"posture": "standing", "near": "$object"}, {"add": ["picked:$object"]}, 4.5,
               lambda object=None, **kw: S.ground_pick(**kw), "Mjlab-GroundPick-Flat-MicroDuck", "verified",
               "robot postconditions only; this 61/14 policy does not drive the jaw and lifts nothing"),
    ActionSpec("kick_from_walk", "manipulation", "new_policy",
               "Kick trained from the walker's real hand-off states (no settle before the kick).",
               ("kick_from_walk",), ("object",), {"posture": "standing"},    # it lines itself up, from at least 0.5 m
               {"add": ["kicked:$object"], "near": None, "at": None}, 2.5,
               lambda object="ball", **kw: S.KickFromWalk(object, **kw), "Mjlab-KickFromWalk-Flat-MicroDuck",
               "verified", "the run-up uses the true ball position; right foot only"),
    ActionSpec("pick_from_walk", "manipulation", "new_policy", "Ground pick started in mid-stride.",
               ("pick_from_walk", "walk"), ("object",), {"posture": "standing", "near": "$object"},
               {"add": ["picked:$object"], "near": None, "at": None}, 6.0,
               lambda object=None, **kw: S.PickFromWalk(**kw), "Mjlab-PickFromWalk-Flat-MicroDuck", "experimental",
               "blind scoop: it does not steer to the object and lifts nothing"),
    ActionSpec("grasp", "manipulation", "new_policy", "Close the jaw on a small object and lift it (grasp_v2).",
               ("grasp_v2",), ("object",), {"posture": "standing", "near": "$object"},
               {"add": ["holding", "holding:$object"]}, 4.5, lambda object=None, **kw: S.Grasp(**kw),
               "Mjlab-GraspV2-Flat-MicroDuck", "experimental",
               "holds an 11 mm sphere in mjlab (21/32); object must be 12.5 cm ahead; does not hold in nav.sim"),
    ActionSpec("grasp_v3", "manipulation", "new_policy", "Grasp trained on six small shapes.",
               ("grasp_v3",), ("object",), {"posture": "standing", "near": "$object"},
               {"add": ["holding", "holding:$object"]}, 5.0,
               lambda object=None, **kw: S.Grasp("grasp_v3", **kw), "Mjlab-GraspV3-Flat-MicroDuck", "experimental",
               "no accepted score; does not hold in nav.sim"),
    ActionSpec("head_push", "manipulation", "new_policy", "Push a light box with the head while walking.",
               ("head_push",), ("object",), {"posture": "standing", "near": "$object"},
               {"add": ["pushed:$object"]}, 10.0, None, "Mjlab-HeadPush-Flat-MicroDuck (proposed)", "spec",
               "needs a box entity + object-relative obs: breaks the shared 61D layout, separate runtime slot"),
    # ------------------------------------------------------------------ acrobatic
    ActionSpec("roulade", "acrobatic", "learned", "Forward roll over the head, land on the feet.",
               ("roulade",), (), STAND, {"add": ["rolled"]}, 3.5, lambda **kw: S.roulade(**kw),
               "Mjlab-Roulade-Flat-MicroDuck", "verified"),
    ActionSpec("spin_roller", "acrobatic", "hardware", "~1 turn at ~3 rad/s on roller skates.",
               (), (), STAND, {}, 4.0, None, "Mjlab-Spin-Flat-MicroDuck", "spec", "roller hardware variant"),
    ActionSpec("swizzle_roller", "locomotion", "hardware", "Roller-skate swizzle gait.",
               (), (), STAND, {}, 10.0, None, "Mjlab-Velocity-Swizzle-MicroDuck", "spec", "roller hardware variant"),
    ActionSpec("crouch_glide_roller", "acrobatic", "hardware", "Crouch and glide on roller skates.",
               (), (), STAND, {}, 3.5, None, "Mjlab-RollerCrouch-Flat-MicroDuck", "spec", "roller hardware variant"),
    # ------------------------------------------------------------------ expressive / social
    ActionSpec("bow", "expressive", "heuristic", "Greeting bow (trunk pitch + neck fold).",
               ("velstand",), (), STAND, {"add": ["bowed"]}, 2.0, _bs(B.Bow), status="verified"),
    ActionSpec("bow_deep", "expressive", "new_policy", "Whole-body deep bow beyond the body_pose range.",
               ("bow_deep",), (), STAND, {"add": ["bowed"]}, 4.0, lambda **kw: S.BowDeep(**kw),
               "Mjlab-Bow-Flat-MicroDuck", "verified"),
    ActionSpec("wiggle", "expressive", "heuristic", "Side-to-side trunk wiggle.",
               ("velstand",), (), STAND, {"add": ["wiggled"]}, 2.5, lambda **kw: S.BehaviorSkill(B.Wiggle(**kw)),
               status="verified"),
    ActionSpec("dance", "expressive", "heuristic", "Keyframed routine: bob, look, wiggle, spin.",
               ("velstand",), (), STAND, {"add": ["danced"]}, 12.0, lambda **kw: S.BehaviorSkill(B.Dance(**kw)),
               status="verified"),
    ActionSpec("dance_steps", "expressive", "new_policy", "Rhythmic stepping dance (feet leave the ground).",
               ("dance_steps",), (), STAND, {"add": ["danced"]}, 8.0, lambda **kw: S.DanceSteps(**kw),
               "Mjlab-DanceSteps-Flat-MicroDuck", "experimental", "a 2 s stand follows, to protect the next walk"),
    ActionSpec("celebrate", "expressive", "heuristic", "Happy bounce of head and trunk.",
               ("velstand",), (), STAND, {"add": ["celebrated"]}, 1.6, lambda **kw: S.BehaviorSkill(B.Celebrate()),
               status="verified"),
    ActionSpec("greet", "expressive", "heuristic", "Look up, nod, bow.",
               ("velstand",), (), STAND, {"add": ["greeted"]}, 2.6, lambda **kw: S.BehaviorSkill(B.Greet()), status="verified"),
    ActionSpec("deep_squat", "expressive", "new_policy", "Deep squat / hide (trunk ~5 cm lower than HOME).",
               ("deep_squat",), (), STAND, {"add": ["squatted"]}, 4.0, lambda **kw: S.DeepSquat(**kw),
               "Mjlab-DeepSquat-Flat-MicroDuck", "verified"),
    # ------------------------------------------------------------------ ruled out
    ActionSpec("jump", "acrobatic", "infeasible", "Both feet leave the ground ballistically.",
               notes="XL330 ~0.6 N.m stall; body weight ~0.6 kg on ~5 cm levers gives no take-off margin"),
    ActionSpec("run", "locomotion", "infeasible", "Flight-phase gait above ~0.5 m/s.",
               notes="servo speed and torque limits; envelope tops out at vx 0.5 m/s commanded (~0.25 achieved)"),
    ActionSpec("climb_stairs_tall", "locomotion", "infeasible", "Steps taller than ~4 cm.",
               notes="leg length ~10 cm; HardRough trains up to 4 cm"),
]

BY_NAME = {a.name: a for a in CATALOG}


def get(name: str) -> ActionSpec:
    return BY_NAME[name]


def by_impl(impl: str) -> list[ActionSpec]:
    return [a for a in CATALOG if a.impl == impl]


def table_markdown() -> str:
    rows = ["| action | category | impl | status | policies | training task |", "|---|---|---|---|---|---|"]
    for a in CATALOG:
        rows.append(f"| `{a.name}` | {a.category} | {a.impl} | {a.status} | {', '.join(a.policies) or '-'} "
                    f"| {a.training_task or '-'} |")
    return "\n".join(rows)
