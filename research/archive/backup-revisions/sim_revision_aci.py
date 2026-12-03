"""Synthetic sanity check: online conformal (ACI) when targets are revised after first release.

Setting
-------
Final value y_t; provisional vintages y_t^(k), k = 1..D, released at times t+k.
Backfill model: y_t^(k) = y_t * (1 - r_t * rho**(k-1)) for k < D, and y_t^(D) = y_t (final).
r_t ~ Beta, mean `r_mean`, so early vintages under-count (one-signed, like epidemic backfill).

The forecaster is trained on real-time data, so it is centred on the provisional level.
Interval: C_t = [yhat_t - q_t, yhat_t + q_t].

Methods (all ACI-style integral control on the threshold q_t, step size gamma)
-------
naive  : update once with the error measured on the first vintage, never revisit.
wait   : update only when the target is final (fixed delay D).
retro  : q_{t+1} = q_1 + gamma * sum_s (err_s^{current vintage} - alpha); corrections when vintages change.
oracle : infeasible, sees the final value immediately.

Reports coverage against FINAL values, overall and in the window right after a level shift.
Pure numpy, runs in seconds.
"""

import argparse

import numpy as np


def simulate(T, D, r_mean, rho, shift_at, shift_size, seed):
    rng = np.random.default_rng(seed)
    level = np.full(T, 100.0)
    level[shift_at:] += shift_size
    noise = np.zeros(T)
    for t in range(1, T):
        noise[t] = 0.6 * noise[t - 1] + rng.normal(0, 8)
    y = np.maximum(level + noise, 1.0)
    a, b = 4.0, 4.0 * (1 - r_mean) / r_mean
    r = rng.beta(a, b, size=T)
    vint = np.empty((T, D))
    for k in range(1, D + 1):
        vint[:, k - 1] = y * (1 - r * rho ** (k - 1)) if k < D else y
    # forecaster: centred on first-release level, using only data available at time t
    yhat = np.empty(T)
    yhat[0] = vint[0, 0]
    for t in range(1, T):
        yhat[t] = 0.7 * yhat[t - 1] + 0.3 * vint[t - 1, 0]
    return y, vint, yhat


def run(method, y, vint, yhat, D, alpha, gamma, q1):
    T = len(y)
    q = np.empty(T)
    q[0] = q1
    cur_err = {}  # target index -> error under the vintage most recently used
    cum = 0.0
    for t in range(T):
        lo, hi = yhat[t] - q[t], yhat[t] + q[t]
        if t + 1 >= T:
            break
        # feedback arriving at end of step t (vintage k of target t+1-k)
        if method == "oracle":
            cum += float(not (lo <= y[t] <= hi)) - alpha
        elif method == "naive":
            j = t
            e = float(not (yhat[j] - q[j] <= vint[j, 0] <= yhat[j] + q[j]))
            cum += e - alpha
        elif method == "wait":
            j = t - (D - 1)
            if j >= 0:
                e = float(not (yhat[j] - q[j] <= y[j] <= yhat[j] + q[j]))
                cum += e - alpha
        elif method == "retro":
            for k in range(1, D + 1):
                j = t - (k - 1)
                if j < 0:
                    continue
                e = float(not (yhat[j] - q[j] <= vint[j, k - 1] <= yhat[j] + q[j]))
                if k == 1:
                    cum += e - alpha
                else:
                    cum += e - cur_err[j]
                cur_err[j] = e
        q[t + 1] = q1 + gamma * cum
    miss = ~((yhat - q <= y) & (y <= yhat + q))
    return q, miss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--T", type=int, default=3000)
    p.add_argument("--D", type=int, default=8)
    p.add_argument("--r_mean", type=float, default=0.25)
    p.add_argument("--rho", type=float, default=0.6)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--shift_size", type=float, default=60.0)
    p.add_argument("--window", type=int, default=30)
    args = p.parse_args()

    shift_at = args.T // 2
    methods = ["oracle", "naive", "wait", "retro"]
    res = {m: {"cov": [], "cov_post": [], "width": []} for m in methods}
    for s in range(args.seeds):
        y, vint, yhat = simulate(args.T, args.D, args.r_mean, args.rho, shift_at, args.shift_size, s)
        for m in methods:
            q, miss = run(m, y, vint, yhat, args.D, args.alpha, args.gamma, q1=10.0)
            burn = 200
            res[m]["cov"].append(1 - miss[burn:].mean())
            res[m]["cov_post"].append(1 - miss[shift_at : shift_at + args.window].mean())
            res[m]["width"].append(2 * np.median(q[burn:]))

    print(f"T={args.T} D={args.D} r_mean={args.r_mean} alpha={args.alpha} gamma={args.gamma} seeds={args.seeds}")
    print(f"{'method':8s} {'final-cov':>10s} {'cov first ' + str(args.window) + ' after shift':>26s} {'median width':>13s}")
    for m in methods:
        c, cp, w = (np.array(res[m][k]) for k in ("cov", "cov_post", "width"))
        print(f"{m:8s} {c.mean():10.3f} ± {c.std():.3f}   {cp.mean():18.3f} ± {cp.std():.3f} {w.mean():13.1f}")
    d = np.array(res["retro"]["cov_post"]) - np.array(res["wait"]["cov_post"])
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"paired retro - wait, post-shift coverage: {d.mean():+.3f} (s.e. {se:.3f}, retro better in {np.mean(d > 0):.0%} of seeds)")


if __name__ == "__main__":
    main()
