"""Synthetic constant-velocity tracking data with known noise."""

import numpy as np


def trajectory(T=300, q=0.02, r=1.0, kick=0.0, kick_at=None, seed=0):
    """2D constant-velocity motion: state is [x, y, vx, vy], the
    process noise is q per axis, and a velocity kick at kick_at
    simulates a maneuver. Measurements observe position with noise r."""
    rng = np.random.default_rng(seed)
    F = np.array([[1., 0., 1., 0.],
                  [0., 1., 0., 1.],
                  [0., 0., 1., 0.],
                  [0., 0., 0., 1.]])
    H = np.array([[1., 0., 0., 0.],
                  [0., 1., 0., 0.]])
    G = np.array([[0., 0.], [0., 0.], [1., 0.], [0., 1.]])
    x = np.array([0.0, 0.0, 1.0, 0.5])
    states = []
    for t in range(T):
        if kick_at is not None and t == kick_at:
            x = x + G @ np.array([kick, -kick * 0.6])
        x = F @ x + G @ rng.normal(0.0, np.sqrt(q), size=2)
        states.append(x.copy())
    states = np.array(states)
    obs = states[:, :2] + rng.normal(0.0, np.sqrt(r), size=(T, 2))
    return states, obs, F, H


def process_cov(q=0.02):
    """The correct process covariance for trajectory(): independent
    noise on each velocity axis, zero elsewhere. Easy to get wrong by
    writing Q[2:, 2:] = q, which correlates the two axes and sends a
    Kalman filter quietly blind along the [1, -1] direction."""
    Q = np.zeros((4, 4))
    Q[2, 2] = q
    Q[3, 3] = q
    return Q
