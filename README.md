# kalman-numpy

A constant-velocity Kalman filter, an RTS smoother, and an EM routine that
fits the process and measurement noise, all in plain NumPy. The state is
[x, y, vx, vy], measurements are noisy positions, and every number the
filter produces is checked against something computed a different way:
the log-likelihood against a direct joint-Gaussian evaluation, the
smoothed covariances against a Schur complement on the same joint, and
the learned noises against the ones that generated the data.

## What is here

- `src/kalman_numpy/kf.py`: the filter (Joseph-form covariance update,
  NIS and log-likelihood per step), the RTS smoother, and Shumway and
  Stoffer's EM for Q and R.
- `src/kalman_numpy/data.py`: a 2D constant-velocity generator with
  optional velocity kick, plus `process_cov`, which exists because of
  the bug described below.
- `src/kalman_numpy/eval.py`: RMSE by position and per axis.
- `run_all.py`: runs the tracking case, a maneuver case, and the EM fit,
  writes `results.json` and two figures.
- `tests/`: seven checks, including two against exact joint-Gaussian
  values computed from scratch on short runs.

## Results (T=300, q=0.02, r=1.0)

| quantity | value |
| --- | --- |
| raw measurement RMSE | 1.388 |
| filter RMSE | 0.929 |
| smoother RMSE | 0.515 |
| mean NIS | 1.91 (chi-square 2 dof expects 2.0) |
| EM learned velocity noise | 0.0205, 0.0187 (true 0.02, 0.02) |
| EM learned measurement noise | 0.786, 0.815 (true 1.0) |

A velocity kick of 1.5 at t=150, unmodeled by the filter, costs little:
the track lags for a dozen steps and settles back to 0.91 RMSE after the
kick, 0.54 for the smoother. The smoother also wins on covariance: every
smoothed covariance is a PSD contraction of the filtered one, checked at
every step.

## Two bugs worth writing down

The first one sent the filter quietly blind. Writing the process noise
as `Q[2:, 2:] = q` sets the whole velocity block, cross terms included,
so vx and vy get perfectly correlated noise. The covariance then
collapses along the [1, -1] direction, and when the real data has
independent per-axis noise the differential part of every innovation is
treated as impossible. Position gains look normal, tracking looks fine
for a while, and then the track drifts hundreds of units while the NIS
climbs into the tens of thousands. The fix is a diagonal velocity block,
which is what `process_cov` now builds.

The second one was in the smoother's cross covariances. The covariance
between x_t and x_{t+1} given all the data is not
`C_t (P_{t+1|T} - P_{t+1|t})`; it is `C_t P_{t+1|T}`, with
`C_t = P_{t|t} F' P_{t+1|t}^{-1}`. The wrong version gave a negative
position-velocity cross covariance, which is impossible for this model.
Both fixes are pinned by tests that compute the exact joint-Gaussian
answer independently and compare.

One more check worth keeping: when building the joint covariance of the
state sequence for these tests, use the unconditional chain
`P_{t+1} = F P_t F' + Q` starting from P0, not the filter's
measurement-conditioned covariances. Mixing them up produces a joint
that conditions on data twice and silently disagrees with everything.

## Limits

Linear model, known F and H, no maneuver detection. The EM estimate of
the measurement noise runs about 20 percent low on 300 samples because
of the initial transient; more data or skipping the first few steps
would tighten it. Nothing here uses scipy or filterpy.
