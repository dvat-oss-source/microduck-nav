"""Feature extraction for the learned proprioceptive odometry net (A3 Stage 1a).

Inputs are only what the robot senses (SensorFrame fields) plus the commanded (vx, vy, wz), body frame.
No ground truth, no absolute yaw: gravity is taken from imu_quat as a body-frame vector (roll/pitch only).

`features_matrix` is the vectorized path used for training/eval; `features_from_frame` is the per-tick runtime path
and calls the same code, so both agree exactly.

Label (training target, used only offline): displacement over the last HORIZON_TICKS ticks (0.1 s), expressed in the
heading frame at the START of the horizon (tick k-5): dx, dy in that frame, dyaw wrapped to (-pi, pi].
"""
from __future__ import annotations

import numpy as np

HZ = 50.0
HORIZON_TICKS = 5          # 0.1 s at 50 Hz
W_DEFAULT = 50             # 1.0 s window at 50 Hz

FEATURE_NAMES = (
    [f"q{i}" for i in range(14)] + [f"qd{i}" for i in range(14)]
    + ["gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z",
       "grav_bx", "grav_by", "grav_bz", "contact_L", "contact_R", "cmd_vx", "cmd_vy", "cmd_wz"]
)
N_FEATURES = len(FEATURE_NAMES)  # 42


def wrap(a):
    return (np.asarray(a, dtype=np.float64) + np.pi) % (2 * np.pi) - np.pi


def quat_to_mat_batch(q):
    """wxyz quaternions (..., 4) -> rotation matrices (..., 3, 3), body-to-world (same convention as MuJoCo)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def features_matrix(q, qd, imu_quat, imu_gyro, imu_accel, foot_contacts, cmd):
    """Vectorized features. Shapes: q,qd (N,14); imu_quat (N,4); imu_gyro,imu_accel (N,3);
    foot_contacts (N,2) bool; cmd (N,3) = (vx, vy, wz). Returns float32 (N, N_FEATURES)."""
    R = quat_to_mat_batch(imu_quat)
    # gravity direction in the body frame: R^T e_z = third row of R. Depends on roll/pitch only (yaw-invariant).
    grav_b = R[..., 2, :]
    out = np.concatenate([
        np.asarray(q, np.float64), np.asarray(qd, np.float64),
        np.asarray(imu_gyro, np.float64), np.asarray(imu_accel, np.float64),
        grav_b,
        np.asarray(foot_contacts, np.float64).reshape(-1, 2),
        np.asarray(cmd, np.float64).reshape(-1, 3),
    ], axis=1)
    assert out.shape[1] == N_FEATURES
    return out.astype(np.float32)


def features_from_frame(frame, cmd):
    """Runtime path: one SensorFrame (robot-sensed fields only) + commanded (vx, vy, wz) -> float32 (N_FEATURES,)."""
    if frame.foot_contacts is None:
        raise ValueError("SensorFrame.foot_contacts is None; the learned model needs the tactile switches")
    row = features_matrix(
        np.asarray(frame.q, np.float64)[None], np.asarray(frame.qd, np.float64)[None],
        np.asarray(frame.imu_quat, np.float64)[None], np.asarray(frame.imu_gyro, np.float64)[None],
        np.asarray(frame.imu_accel, np.float64)[None], np.asarray(frame.foot_contacts, bool)[None],
        np.asarray(cmd, np.float64)[None])
    return row[0]


def previous_cmd(cmd):
    """Runtime alignment: the Localizer updates on frame k before the FSM computes cmd_k, so the only command
    available at tick k is cmd_{k-1} (last sent to sim.step). cmd[-1] := zeros. Input (N,3) -> output (N,3)."""
    cmd = np.asarray(cmd, np.float64).reshape(-1, 3)
    out = np.zeros_like(cmd)
    out[1:] = cmd[:-1]
    return out


def window_rows(k, W=W_DEFAULT):
    """Row indices of the window ending at tick k (oldest first). Before tick W-1 the first row is replicated."""
    return np.clip(np.arange(k - W + 1, k + 1), 0, None)


def normalize(x, mean, std):
    return ((np.asarray(x, np.float32) - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)).astype(np.float32)


def horizon_labels(pose2):
    """pose2 (N,3) = GT trunk (x, y, yaw) world. Returns (N,3) float64 [dx, dy, dyaw] over the last 0.1 s, in the heading
    frame at tick k-5. Rows k < 5 are NaN (no full horizon)."""
    pose2 = np.asarray(pose2, np.float64)
    N = len(pose2)
    lab = np.full((N, 3), np.nan)
    if N <= HORIZON_TICKS:
        return lab
    k = np.arange(HORIZON_TICKS, N)
    j = k - HORIZON_TICKS
    dxw = pose2[k, 0] - pose2[j, 0]
    dyw = pose2[k, 1] - pose2[j, 1]
    c, s = np.cos(pose2[j, 2]), np.sin(pose2[j, 2])
    lab[k, 0] = c * dxw + s * dyw          # R(yaw_j)^T @ d
    lab[k, 1] = -s * dxw + c * dyw
    lab[k, 2] = wrap(pose2[k, 2] - pose2[j, 2])
    return lab
