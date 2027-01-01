# Pass marks for the MicroDuck policies and heuristics

Status: APPROVED by the user on 2026-12-26, as written. No new scores were calculated before the approval. Do not change a number without a new approval.

Seeds, 2027-01-01: final policy runs now use seeds 4000-4009. Seeds 2000-2009 were used by several final runs, so they no longer give an independent result. No limit changed.

Rules for every row:
- Policies: 160 trials in each simulator (seeds 2000-2009, 16 environments each), mjlab and nav.sim judged separately. Both must pass.
- Heuristics: 10 seeds in nav.sim. Development uses seeds 0-9. Final acceptance uses seeds 2000-2009.
- "Lost" = fall + any other termination + non-finite state. A lost trial is a failed trial and stays in the denominator.
- A trial succeeds only if it meets every per-trial limit in its row. Result = passes / trials with the Wilson 95% interval.
- 152/160 = 95%, Wilson 90.4-97.4%. Upper bound on the true loss rate: 0/160 = 2.3%, 1 = 3.5%, 2 = 4.4%, 4 = 6.3%.
- Tag [new] = evaluate.py or the test needs a small new measurement. Tag [none] = the simulator cannot measure it.
- An empty measurement is a fail. Today evaluate.py reports it as 0.0, which can look like a pass.

## Policies

| policy | max lost | successful trials | per-trial and mean limits | reason for the numbers |
|---|---|---|---|---|
| turn_fast | 2/160 | >= 152/160 [new] | net yaw 0.90-1.10 of the command (0.85-1.10 in the reversal segments); every segment reaches 90 deg; median time to 90 deg <= 1.25 s at 1.57 rad/s and <= 0.85 s at 2.5 rad/s; mean drift <= 2.0 cm per 90 deg; reverse frames <= 15% and no snap-back | 10% and 2 cm are the old proposal. A 0.2 s reversal inside a 1.5 s segment costs 13%, so 0.85. Ideal times are 1.00 and 0.63 s plus 0.2 s lag. The walker drifts 2.6-6 cm per 90 deg. |
| kick_from_walk | 1/160 | >= 152/160 [new] | mid-stride starts only [new]; ball moves >= 0.30 m within 2 s and <= 30 deg off [new]; mean direction error <= 15 deg; mean peak ball speed >= 0.6 m/s; standing at 6 s: tilt < 5 deg, trunk >= 0.105 m [new]; strike at least 0.1 s sooner than stop-then-kick [new] | 0.30 m / 30 deg is the success rule of the existing kick contracts. 15 deg is the old proposal. 0.6 m/s is 75% of the 0.8 m/s task target. 0.1 s is the minimum settle time that the skill removes. |
| carry_walk | 4/160 per load | >= 152/160 per load [new] | for each of 10, 25, 40 g: 10 s mean forward speed >= 0.105 m/s at a 0.15 m/s command; velocity error not above the original walker; mouth excursion < 10 mm [new] | 90% of the original walker (0.117 m/s, 1/36 falls in the 2026-12-21 log). 10 mm is the old proposal. Needs 48 environments per seed. |
| pick_from_walk | 0/160 | >= 152/160 [new] | mid-stride starts only [new]; lowest mouth height <= 27.8 mm; head touches the floor in <= 5% of trials; trunk drift <= 2 cm [new]; standing at the cycle end [new]; lowest point at least 0.1 s sooner than stop-then-pick [new] | Baseline pick median 22.8 mm + the old 5 mm tolerance. The pick contract accepts +-2 cm. The baseline had 0/30 falls. |
| lie_down | 1/160 | >= 152/160 | one continuous hold >= 5.0 s with belly contact, pitch >= 65 deg and no head contact; head contact <= 1% of prone frames; standing at >= 95% of cycle ends; downward speed <= 0.10 m/s [new] | 5 s, belly support and no head support are the old proposal. The planned descent peaks at 0.039 m/s; 0.10 is 2.5 times that. |
| deep_squat | 0/160 | >= 152/160 [new] | lowering 4.0-6.0 cm for >= 1.2 s of the 1.36 s hold in each cycle [new]; standing at >= 95% of cycle ends | 5 +- 1 cm is the old proposal. The present metric is a one-frame maximum, so a hold time is necessary. |
| bow_deep | 0/160 | >= 152/160 [new] | forward pitch 22-28 deg in the hold, roll <= 5 deg [new]; both feet in contact >= 98% of the time; standing at >= 95% of cycle ends | Target 25 deg +- 12%. The heuristic bow reaches about 8 deg. The present metric accepts a backward bow. |
| dance_steps | 1/160 | >= 152/160 [new] | each foot lifts 18-30 mm; 0.75-0.92 lifts/s per foot; >= 1.35 foot changes/s; lifts on the beat >= 90% [new]; both feet in the air <= 2% [new]; drift <= 5 cm in 6 s [new] | 24 mm and 10% rhythm are the old proposal (beat 0.833/s, perfect alternation 1.5/s). |
| multi_skill_distilled | teacher + 2 per skill | >= 95% of the teacher's successes, for each of 9 skills [new] | meets the other limits of that teacher; each of 16 changes (walk to skill, skill to walk): >= 152/160 and <= 2 lost [new]; ONNX parity (rtol 1e-4, atol 1e-5) | 95% is your rule. Teacher and student use the same seeds. |

## Heuristics (nav.sim, 0 falls in every row)

| heuristic | successful trials | per-trial limits | reason for the numbers |
|---|---|---|---|
| approach | >= 9/10 | stops <= 5 cm and <= 10 deg from the pose 0.25 m in front of the object; object moves <= 2 cm | goto tolerance; the checker's disturbance limit |
| follow | >= 9/10 static, >= 9/10 moving at 0.05 m/s | range error from 0.35 m <= 10 cm; bearing error <= 10 deg static, <= 20 deg moving; never closer than 14 cm | 10 cm is the gap to the 0.25 m stand-off; 14 cm is the robot radius |
| unstick | 10/10 open floor, 10/10 at a wall | moves back 9-15 cm; turns 60 +- 8 deg; <= 13 s; no new wall contact | command 12 cm and 60 deg with the controller's own tolerances and timeouts |
| patrol | >= 9/10 missions | 3 places, 2 loops, in order; each arrival <= 5 cm; <= 120 s per leg; no stair hole | goto succeeds in 199/200 legs, so about 97% per mission |
| explore | >= 9/10 missions | all 6 rooms within 0.30 m of the centre; head scan >= 0.70 rad to each side in each room; <= 720 s; no stair hole | "every room"; 70% of the 1.0 rad command, as in the present head test |
| lean | 10/10 pitch, 10/10 roll | trunk angle 6.9 +- 1.7 deg; drift <= 2 cm; tilt <= 5 deg 1 s later | command 0.12 rad = 6.9 deg, 25% error; hand-off limit 5 deg |
| crouch | 10/10 | lowers 15-25 mm; tilt <= 5 deg; drift <= 2 cm; returns to within 5 mm | catalog value 2 cm +- 5 mm |
| localize | >= 9/10 | starts 10 cm and 10 deg wrong; true error <= 5 cm and <= 10 deg when it reports convergence; <= 20 s | the limits in convergence_threshold.json; 20 s is the configured budget |
| tilt_head | 10/10 | head roll >= 0.154 rad for a 0.22 rad command; trunk tilt <= 5 deg; drift <= 2 cm | 70% tracking, as in the present head test |
| kick (nav) | >= 8/10, and 10/10 correct refusals on the wrong robot model | ball moves >= 0.30 m, >= 0.30 m/s, <= 30 deg off; ball moves <= 2 cm before the kick; <= 60 s | contract definition; the best flat baseline is 150/200 (75%) |
| recover (velstand) | 10/10 from the back, front, left and right; 40/40 together | tilt < 15 deg and height >= 9 cm held 0.5 s, complete within 6 s; no fall in the 2 s hand-off to the walker | 40/40 gives a Wilson lower bound of 91.2%; 39/40 gives 87.1% |

## What the simulator cannot measure [none]

- pick_from_walk: a real pickup. carry_walk: holding a free object. The mouth model cannot hold objects, and the payload is only a force.
- follow, approach, kick (nav): object detection. The tests use true positions.
- unstick: detecting that the robot is stuck. No code does this.
- explore: whether the scan saw anything useful. tilt_head: how the gesture looks to a person.
- localize: real camera blur, lighting and delay.
- recover: falls while walking or against furniture. The result applies only to the full-collision robot model. The walking model has no floor contact for the trunk.
- Everything: servo heat, battery sag, and the real robot.

## Numbers that are judgement only (no baseline or physical limit)

All loss limits; dance drift 5 cm, on-beat 90% and flight 2%; lie_down head contact 1% and the 2.5 times descent margin; pick head contact 5%; bow +- 3 deg; the 0.1 s time gain; follow bearing 20 deg; lean 25%.

Evidence for each number (file and line): training/reports/pass_marks_evidence_policies.md and training/reports/pass_marks_evidence_heuristics.md.
