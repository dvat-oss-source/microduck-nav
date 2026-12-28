# MicroDuck simulation policies · December 27, 2026

This snapshot contains the latest PC runs for nine policies. **Only bow_deep and carry_walk passed final simulation acceptance.** The snapshot does not change the runtime policy lock. None of these results establish hardware readiness.

Each single-skill directory contains a PyTorch checkpoint (`model.pt`), an ONNX export (`model.onnx`) and evaluation data (`results.json`). The combined student has a checkpoint and three skill-specific exports. The [manifest](manifest.json) records sizes, SHA-256 hashes and status. The evaluation files retain scores and omit machine-specific paths and launch commands.

| Policy | Checkpoint | Result |
|---|---:|---|
| [bow_deep](bow_deep/) | 4943 | Final pass. 154/160 in mjlab and 160/160 in both nav modes. |
| [carry_walk](carry_walk/) | 10998 | Final pass. 157, 158 and 158 of 160 in mjlab at 10, 25 and 40 g. Both nav modes passed 160/160 at each load. Loads were simulated at the mouth. |
| [dance_steps](dance_steps/) | 4699 | Development failed. 125/160 in mjlab. Foot clearance was the main issue. The earlier 4600 run scored 145/160. |
| [turn_fast](turn_fast/) | 5199 | Development failed. 95/160 in mjlab. Both nav modes passed 160/160. |
| [pick_from_walk](pick_from_walk/) | 6642 | Development failed. 140/160 in mjlab. Both nav modes passed 160/160. |
| [lie_down](lie_down/) | 3493 | Screen failed. 0/32. The robot could hold a prone pose but failed to stand. |
| [grasp_v2](grasp_v2/) | 1148 | Diagnostic only. 0/32 sustained two-second holds without a loss. |
| [grasp_v3](grasp_v3/) | 999 | Diagnostic only. 0/32 sustained two-second holds without a loss. |
| [multi_skill_distilled](multi_skill_distilled/) | student.pt | Final evaluation failed on walking and the transition from walking to deep squat in mjlab. Exports cover walk, kick_from_walk and deep_squat. |

All 11 ONNX exports use the mouth-v1 layout with 65 observations and 15 actions. The grasp exports control the jaw. Export hashes match the PC reports. The ONNX checker and a CPU inference test with a zero observation passed for every export. Those checks establish file integrity and basic execution only.
