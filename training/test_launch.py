"""The speed switches are on by default, and an explicit value wins."""

import os
from unittest import mock

from training.fast_ppo import switches
from training.launch import set_fast_defaults


def test_fast_defaults():
    for task, env, off in (("dance_steps", {}, set()), ("turn_fast", {}, {"FP16"}),
                           ("dance_steps", {"DUCK_PPO_COMPILE": "0"}, {"COMPILE"})):
        with mock.patch.dict(os.environ, env, clear=True):
            set_fast_defaults(task)
            assert {name for name, on in switches().items() if not on} == off
