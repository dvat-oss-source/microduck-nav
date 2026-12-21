"""Exercise the physical add-on without fetching artifacts or editing the lock."""
import numpy as np
import pytest

from nav import policies
from nav.gripper import Gripper


def test_independent_slide_servos_and_free_object():
    import mujoco as mj
    from nav.gripper import add_block, add_gripper
    spec = mj.MjSpec.from_string("""<mujoco><worldbody>
      <body name="jaw_soft"><site name="mouth_tip"/></body>
    </worldbody></mujoco>""")
    add_gripper(spec)
    add_block(spec)
    m = spec.compile()
    d = mj.MjData(m)
    gripper = Gripper(m, d)
    assert m.neq == 0 and m.joint("payload_free").type[0] == mj.mjtJoint.mjJNT_FREE
    gripper.close(.8)
    assert not gripper.closed
    gripper.close(1.5)
    assert gripper.closed and not gripper.holding('payload')
    np.testing.assert_allclose(m.actuator_forcerange, [[-2, 2], [-2, 2]])
    gripper.release()
    assert not gripper.closed


def test_integrated_pick_carry_and_release():
    from nav.sim import scene_path
    try:
        scene_path("flat")
        for key in ("atlantis_walk", "pick"):
            policies.verified_entry(key)
    except (FileNotFoundError, policies.PolicyLockError) as e:
        pytest.skip(str(e))
    from tools.pickup_demo import trial
    result = trial(0, .15, release=True)
    assert result["states"] == ["follow", "approach", "skill", "settle", "done"], result
    assert result["lift_m"] >= .02 and result["both_pads"] and result["held_steps"] >= 10
    assert result["final_policy"] == "atlantis_walk" and result["drift_m"] < .01
    assert result["released"] and result["released_height_m"] < .015
