"""Optional simulated parallel fingers on the beak. All payload motion is contact-driven."""
import mujoco as mj
import numpy as np


def add_gripper(spec):
    tip = spec.site('mouth_tip')
    for side, sign in [('left', 1), ('right', -1)]:
        name = 'finger_' + side
        finger = spec.body('jaw_soft').add_body(name=name, pos=tip.pos, quat=tip.quat)
        finger.add_joint(name=name, type=mj.mjtJoint.mjJNT_SLIDE, axis=[0,-sign,0],
                         limited=True, range=[0,.042], damping=[3.,0.,0.], armature=.015)
        finger.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, size=[.012,.003,.016],
                        pos=[.009,sign*.049,0], mass=.002, friction=[1.6,.006,.0002],
                        condim=4, priority=2, solref=[.01,1.], solimp=[.97,.99,.001,.5,2.],
                        rgba=[.1,.3,.4,1.])
        servo = spec.add_actuator(name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT,
                                  forcelimited=True, forcerange=[-2.,2.])
        servo.set_to_position(kp=300, kv=0)


def add_block(spec):
    block = spec.worldbody.add_body(name='payload', pos=[.082,.006,.012])
    block.add_freejoint(name='payload_free')
    block.add_geom(name='payload_geom', type=mj.mjtGeom.mjGEOM_BOX,
                   size=[.012]*3, mass=.010, rgba=[1.,.45,0.,1.])


class Gripper:
    """Separate position servos outside the 14-action policy. Targets are slide travel in m."""

    def __init__(self, model, data):
        self.data = data
        names = ('finger_left', 'finger_right')
        self.controls = [model.actuator(name).id for name in names]
        self.pads = {model.geom(name).id for name in names}
        self.model = model

    def close(self, elapsed):
        # GroundPick dwells near the floor at 1–1.6 s. Close over 200 ms.
        self.data.ctrl[self.controls] = np.clip((elapsed - .98) * .195, 0., .039)

    @property
    def closed(self):
        return bool(self.data.ctrl[self.controls].max() > 0)

    def release(self):
        self.data.ctrl[self.controls] = 0.

    def holding(self, body):
        if not body:
            return False
        body_id = self.model.body(body).id
        contacts = set()
        for contact in self.data.contact:
            a, b = contact.geom
            if contact.efc_address < 0:
                continue
            if self.model.geom_bodyid[a] == body_id:
                contacts.add(b)
            if self.model.geom_bodyid[b] == body_id:
                contacts.add(a)
        return self.pads <= contacts
