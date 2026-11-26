import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from kalman_numpy.data import trajectory, process_cov
from kalman_numpy.kf import KalmanFilter, em


def joint_state_cov(covs, F):
    """Cov(x_i, x_j) for i <= j from the filter covariances: P_i F^{j-i'}."""
    T = len(covs)
    nx = F.shape[0]
    S = np.zeros((T * nx, T * nx))
    for i in range(T):
        for j in range(i, T):
            Frel = np.linalg.matrix_power(F, j - i)
            S[i * nx:(i + 1) * nx, j * nx:(j + 1) * nx] = covs[i] @ Frel.T
            S[j * nx:(j + 1) * nx, i * nx:(i + 1) * nx] = S[i * nx:(i + 1) * nx, j * nx:(j + 1) * nx].T
    return S


def test_filter_loglik_matches_exact_joint():
    states, obs, F, H = trajectory(T=15, q=0.02, r=1.0, seed=3)
    Q = process_cov(0.02)
    kf = KalmanFilter(F, H, Q, np.eye(2), x0=states[0], P0=np.eye(4) * 0.5)
    _, _, _, ll = kf.filter(obs)
    # exact joint-Gaussian value: cov and mean of (x_0..x_T, y_0..y_T)
    covs0 = [np.eye(4) * 0.5]
    mus = [states[0]]
    P = np.eye(4) * 0.5
    x = states[0]
    for t in range(1, 16):
        x = F @ x
        P = F @ P @ F.T + Q
        mus.append(x)
        covs0.append(P)
    Sxx = joint_state_cov(covs0, F)
    B = np.zeros((16 * 4, 15 * 2))
    for t in range(15):
        B[t * 4:(t + 1) * 4, t * 2:(t + 1) * 2] = H.T
    Sy = B.T @ Sxx @ B + np.kron(np.eye(15), np.eye(2))
    mu_y = B.T @ np.concatenate(mus)
    d = np.concatenate(obs) - mu_y
    sign, logdet = np.linalg.slogdet(Sy)
    ll_exact = -0.5 * (d @ np.linalg.solve(Sy, d) + logdet + 15 * 2 * np.log(2 * np.pi))
    assert abs(ll - ll_exact) < 1e-6 * abs(ll_exact)


def test_nis_is_consistent():
    states, obs, F, H = trajectory(T=300, q=0.02, r=1.0, seed=7)
    kf = KalmanFilter(F, H, process_cov(0.02), np.eye(2), x0=states[0], P0=np.eye(4) * 0.5)
    _, _, nis, _ = kf.filter(obs)
    # with a 2D measurement NIS is chi-square with 2 dof, so mean 2
    assert 1.4 < nis.mean() < 2.6


def test_smoother_beats_filter():
    states, obs, F, H = trajectory(T=300, q=0.02, r=1.0, seed=7)
    kf = KalmanFilter(F, H, process_cov(0.02), np.eye(2), x0=states[0], P0=np.eye(4) * 0.5)
    means, covs, nis, _ = kf.filter(obs)
    sm, _ = kf.smooth(means, covs)
    ef = np.sum((means[:, :2] - states[:, :2]) ** 2)
    es = np.sum((sm[:, :2] - states[:, :2]) ** 2)
    assert es < ef


def test_smoothed_covariance_never_inflates():
    states, obs, F, H = trajectory(T=60, q=0.02, r=1.0, seed=5)
    kf = KalmanFilter(F, H, process_cov(0.02), np.eye(2), x0=states[0], P0=np.eye(4) * 0.5)
    means, covs, nis, _ = kf.filter(obs)
    sm, smc = kf.smooth(means, covs)
    for t in range(60):
        extra = smc[t] - covs[t]
        assert np.linalg.eigvalsh(extra).max() < 1e-9


def test_smoothed_cross_cov_matches_exact():
    states, obs, F, H = trajectory(T=6, q=0.02, r=1.0, seed=2)
    Q = process_cov(0.02)
    kf = KalmanFilter(F, H, Q, np.eye(2), x0=states[0], P0=np.eye(4) * 0.5)
    means, covs, nis, _ = kf.filter(obs)
    sm, smc = kf.smooth(means, covs)
    # the joint of the state sequence uses the UNCONDITIONAL covariance
    # chain from P0, not the filter's measurement-conditioned ones
    priors = [np.eye(4) * 0.5]
    for t in range(5):
        priors.append(F @ priors[t] @ F.T + Q)
    Sxx = joint_state_cov(priors, F)
    B = np.zeros((6 * 4, 6 * 2))
    for t in range(6):
        B[t * 4:(t + 1) * 4, t * 2:(t + 1) * 2] = H.T
    Sy = B.T @ Sxx @ B + np.kron(np.eye(6), np.eye(2))
    Sxy = Sxx @ B
    Sxx_y = Sxx - Sxy @ np.linalg.solve(Sy, Sxy.T)
    for t in range(5):
        exact = Sxx_y[t * 4:(t + 1) * 4, (t + 1) * 4:(t + 2) * 4]
        C_t = covs[t] @ F.T @ np.linalg.inv(F @ covs[t] @ F.T + Q)
        mine = C_t @ smc[t + 1]
        assert np.abs(exact - mine).max() < 5e-4


def test_em_is_monotone_and_recovers_noise():
    states, obs, F, H = trajectory(T=150, q=0.02, r=1.0, seed=0)
    Qh, Rh, hist, _ = em(obs, F, H, np.eye(4), np.eye(2) * 9.0,
                         states[0], np.eye(4) * 0.5, iters=30)
    assert all(b >= a - 1e-6 for a, b in zip(hist, hist[1:]))
    assert 0.01 < Rh[0, 0] < 1.5
    assert 0.005 < Qh[2, 2] < 0.1


def test_update_keeps_covariance_psd():
    states, obs, F, H = trajectory(T=40, q=0.02, r=1.0, seed=1)
    kf = KalmanFilter(F, H, process_cov(0.02), np.eye(2), x0=states[0], P0=np.eye(4) * 0.5)
    for t in range(40):
        if t:
            kf.predict()
        kf.update(obs[t])
        w = np.linalg.eigvalsh(kf.P)
        assert w.min() > -1e-10
        assert np.abs(kf.P - kf.P.T).max() < 1e-10
