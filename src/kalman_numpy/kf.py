"""Kalman filter, RTS smoother and EM for the noise covariances,
written by hand."""

import numpy as np


class KalmanFilter:
    def __init__(self, F, H, Q, R, x0=None, P0=None):
        self.F, self.H = np.array(F, float), np.array(H, float)
        self.Q, self.R = np.array(Q, float), np.array(R, float)
        n = self.F.shape[0]
        self.x = np.zeros(n) if x0 is None else np.array(x0, float)
        self.P = np.eye(n) if P0 is None else np.array(P0, float)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x, self.P

    def update(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        innov = np.asarray(z) - self.H @ self.x
        self.x = self.x + K @ innov
        # Joseph form keeps the covariance symmetric positive definite
        IKH = np.eye(self.P.shape[0]) - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T
        return float(innov @ np.linalg.inv(S) @ innov), S  # NIS, S

    def filter(self, Z):
        """Forward pass over a (T, m) measurement sequence. Returns
        means, filtered covariances, the NIS series and the
        log-likelihood."""
        T = len(Z)
        m = self.H.shape[0]
        means, covs, nis, ll = [], [], [], 0.0
        for t in range(T):
            if t > 0:
                self.predict()
            nis_t, S = self.update(Z[t])
            ll += -0.5 * (nis_t + np.log(np.linalg.det(S)) + m * np.log(2 * np.pi))
            means.append(self.x.copy())
            covs.append(self.P.copy())
            nis.append(nis_t)
        return np.array(means), np.array(covs), np.array(nis), ll

    def smooth(self, means, covs):
        """RTS backward pass. covs holds the filtered covariances."""
        T = len(means)
        sm_means, sm_covs = np.array(means).copy(), np.array(covs).copy()
        for t in range(T - 2, -1, -1):
            P_pred = self.F @ covs[t] @ self.F.T + self.Q
            C = covs[t] @ self.F.T @ np.linalg.inv(P_pred)
            sm_means[t] = means[t] + C @ (sm_means[t + 1] - self.F @ means[t])
            sm_covs[t] = covs[t] + C @ (sm_covs[t + 1] - P_pred) @ C.T
        return sm_means, sm_covs


def em(X_obs, F, H, Q0, R0, x0, P0, iters=20):
    """EM for Q and R with the dynamics and observation matrices held
    fixed (Shumway and Stoffer). Returns (Q, R, loglik_history,
    smoothed means from the last E step)."""
    Q, R = np.array(Q0, float), np.array(R0, float)
    T = len(X_obs)
    n, m = F.shape[0], H.shape[0]
    hist, X_s = [], None
    for _ in range(iters):
        kf = KalmanFilter(F, H, Q, R, x0, P0)
        means, covs, _, ll = kf.filter(X_obs)
        pred_covs = [np.array(P0, float)]
        kf2 = KalmanFilter(F, H, Q, R, x0, P0)
        for t in range(T):
            if t > 0:
                kf2.predict()
                pred_covs.append(kf2.P.copy())
            kf2.update(X_obs[t])
        sm_means, sm_covs = kf.smooth(means, covs)
        X_s, P_s, Pp = np.array(sm_means), np.array(sm_covs), np.array(pred_covs)
        E1 = np.zeros((n, n))
        for t in range(T - 1):
            C_t = covs[t] @ F.T @ np.linalg.inv(Pp[t + 1])
            P_cx = C_t @ P_s[t + 1]  # P_{t,t+1 | T} = C_t P_{t+1|T}
            x0_, x1 = X_s[t], X_s[t + 1]
            E1 += (np.outer(x1, x1) + P_s[t + 1]
                   - F @ (np.outer(x0_, x1) + P_cx)
                   - (np.outer(x0_, x1) + P_cx).T @ F.T
                   + F @ (np.outer(x0_, x0_) + P_s[t]) @ F.T)
        Q_new = E1 / (T - 1)
        Y = np.array(X_obs)
        E2 = np.zeros((m, m))
        for t in range(T):
            y, xt, Pt = Y[t], X_s[t], P_s[t]
            cross = H @ np.outer(xt, y)
            E2 += np.outer(y, y) - cross - cross.T + H @ (np.outer(xt, xt) + Pt) @ H.T
        R_new = E2 / T
        hist.append(ll)
        Q, R = Q_new, R_new
    return Q, R, hist, X_s
