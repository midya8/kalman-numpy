"""Tracking run, EM noise fit and figures. Writes results.json."""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kalman_numpy.data import trajectory, process_cov
from kalman_numpy.kf import KalmanFilter, em
from kalman_numpy.eval import rmse_position, rmse_xy

os.makedirs("assets", exist_ok=True)

# ---- straight run: filter and smoother against the truth ----
states, obs, F, H = trajectory(T=300, q=0.02, r=1.0, seed=7)
Q_true = process_cov(0.02)
R_true = np.eye(2)
kf = KalmanFilter(F, H, Q_true, R_true, x0=states[0], P0=np.eye(4) * 0.5)
means, covs, nis, ll = kf.filter(obs)
sm_means, sm_covs = kf.smooth(means, covs)

def seg(truth, a, b, e):
    return float(np.sqrt(np.mean(np.sum((e[a:b, :2] - truth[a:b, :2]) ** 2, axis=1))))

results = {
    "straight_run": {
        "rmse_raw": rmse_position(obs, states),
        "rmse_filter": rmse_position(means, states),
        "rmse_smoother": rmse_position(sm_means, states),
        "rmse_filter_xy": rmse_xy(means, states),
        "rmse_smoother_xy": rmse_xy(sm_means, states),
        "nis_mean": float(nis.mean()),
        "loglik": ll,
    },
    "maneuver_run": {},
    "em_fit": {},
}

# ---- maneuver run: how a linear filter handles an unknown turn ----
st_m, ob_m, F, H = trajectory(T=300, q=0.02, r=1.0, kick=1.5, kick_at=150, seed=7)
kfm = KalmanFilter(F, H, Q_true, R_true, x0=st_m[0], P0=np.eye(4) * 0.5)
m_m, c_m, nis_m, _ = kfm.filter(ob_m)
s_m, _ = kfm.smooth(m_m, c_m)
results["maneuver_run"] = {
    "rmse_filter_before_kick": seg(st_m, 0, 150, m_m),
    "rmse_filter_after_kick": seg(st_m, 150, 300, m_m),
    "rmse_smoother_after_kick": seg(st_m, 150, 300, s_m),
}

# ---- EM from a deliberately bad start ----
st_s, ob_s, F, H = trajectory(T=300, q=0.02, r=1.0, seed=0)
Q0 = np.eye(4)
R0 = np.eye(2) * 9.0
Qh, Rh, hist, _ = em(ob_s, F, H, Q0, R0, st_s[0], np.eye(4) * 0.5, iters=40)
kf2 = KalmanFilter(F, H, Qh, Rh, x0=st_s[0], P0=np.eye(4) * 0.5)
m2, c2, nis2, _ = kf2.filter(ob_s)
sm2, _ = kf2.smooth(m2, c2)
results["em_fit"] = {
    "iters": len(hist),
    "ll_start": hist[0],
    "ll_end": hist[-1],
    "monotone": all(b >= a - 1e-6 for a, b in zip(hist, hist[1:])),
    "q_learned_vel_diag": [float(Qh[2, 2]), float(Qh[3, 3])],
    "q_true_vel_diag": [0.02, 0.02],
    "r_learned_diag": [float(Rh[0, 0]), float(Rh[1, 1])],
    "r_true": 1.0,
    "rmse_filter_learned": rmse_position(m2, st_s),
    "rmse_smoother_learned": rmse_position(sm2, st_s),
    "nis_mean_learned": float(nis2.mean()),
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

# ---- figures ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.plot(states[:, 0], states[:, 1], "-", color="0.3", lw=1.2, label="truth")
ax.plot(obs[:, 0], obs[:, 1], ".", color="0.75", ms=3, label="measurements")
ax.plot(means[:, 0], means[:, 1], "-", color="tab:red", lw=1.2, label="filter")
ax.plot(sm_means[:, 0], sm_means[:, 1], "--", color="tab:blue", lw=1.2, label="smoother")
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("Constant-velocity tracking, seed 7")
ax.legend(loc="best", fontsize=8)

ax = axes[1]
err_f = np.sqrt(np.sum((means[:, :2] - states[:, :2]) ** 2, axis=1))
err_s = np.sqrt(np.sum((sm_means[:, :2] - states[:, :2]) ** 2, axis=1))
ax.plot(err_f, color="tab:red", lw=1.0, label=f"filter (RMSE {results['straight_run']['rmse_filter']:.2f})")
ax.plot(err_s, color="tab:blue", lw=1.0, label=f"smoother (RMSE {results['straight_run']['rmse_smoother']:.2f})")
ax.plot(np.sqrt(np.sum((obs[:, :2] - states[:, :2]) ** 2, axis=1)), color="0.75", lw=0.8,
        label=f"raw measurements ({results['straight_run']['rmse_raw']:.2f})")
ax.set_xlabel("time step"); ax.set_ylabel("position error")
ax.set_title("Error over time")
ax.legend(loc="best", fontsize=8)
fig.tight_layout()
fig.savefig("assets/fig_tracking.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.plot(hist, color="tab:green", lw=1.4)
ax.set_xlabel("EM iteration"); ax.set_ylabel("log-likelihood")
ax.set_title("EM fit of Q and R from a bad start")
fig.tight_layout()
fig.savefig("assets/fig_em.png", dpi=150)
plt.close(fig)

print(json.dumps(results, indent=2))
