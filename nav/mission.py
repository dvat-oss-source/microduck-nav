"""Composite locomotion actions: chains of the present actions (goto, look_around).

    patrol()    visit a list of places, several loops
    explore()   visit every room of the apartment and sweep the head in each

Both need an Executor with a NavStack (ctx.nav).
"""
from __future__ import annotations

import numpy as np

from .actions.behaviors import HeadScan
from .actions.chain import Sequence
from .actions.skills import BehaviorSkill, GotoSkill

# Three rooms with a free room centre.  Not the kitchen: the kitchen island occupies its centre, so no robot can
# reach that point.
PATROL_PLACES = ("office", "corridor", "bathroom")
ROOMS = ("office", "bathroom", "corridor", "bedroom", "kitchen", "living")


def room_point(gridmap, room):
    """Goal point of a room: its centre. If furniture makes the centre lethal, the nearest point with
    clearance >= r_inflate + 0.05 (the margin GridMap.sample_free uses)."""
    x0, y0, x1, y1 = gridmap.rooms[room]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    if not gridmap.is_lethal(cx, cy):
        return (cx, cy, None)
    X, Y = gridmap.cell_to_world(*np.mgrid[0:gridmap.shape[0], 0:gridmap.shape[1]])
    free = ((~gridmap.lethal) & (gridmap.clearance >= gridmap.params["r_inflate"] + 0.05)
            & (X > x0) & (X < x1) & (Y > y0) & (Y < y1))
    k = int(np.argmin(np.where(free, np.hypot(X - cx, Y - cy), np.inf)))
    return (float(X.flat[k]), float(Y.flat[k]), None)


class GotoRoom(GotoSkill):
    """GotoSkill that also accepts a room name whose centre is occupied (see room_point)."""

    def start(self, ctx):
        if not hasattr(self, "room"):
            self.room = self.place
        if isinstance(self.room, str) and ctx.nav is not None and self.room in ctx.nav.gridmap.rooms:
            self.place = room_point(ctx.nav.gridmap, self.room)
        super().start(ctx)


def patrol(places=PATROL_PLACES, loops=2):
    """goto each place in order, `loops` times."""
    return Sequence(*[GotoRoom(p) for _ in range(int(loops)) for p in places], name="patrol")


def explore(rooms=ROOMS, scan_cycles=1.0):
    """goto each room, then look_around there."""
    legs = []
    for r in rooms:
        legs += [GotoRoom(r), BehaviorSkill(HeadScan(cycles=scan_cycles))]
    return Sequence(*legs, name="explore")
