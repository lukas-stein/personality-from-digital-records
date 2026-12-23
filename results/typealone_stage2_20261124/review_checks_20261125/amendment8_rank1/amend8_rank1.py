"""Amendment 8: proportional (rank-one) test of the 25 type x trait cells."""
import sys, json
import numpy as np
T = ["search", "comment", "like", "purchase", "watch"]; D = list("NEOAC")
z = np.load(sys.argv[1], allow_pickle=True)

def als(R, Wt, start, it=5000, tol=1e-12):
    th = start / np.linalg.norm(start); lam = np.zeros(5)
    for _ in range(it):
        lam_new = (Wt * R * th).sum(1) / (Wt * th ** 2).sum(1)
        th_new = (Wt * R * lam_new[:, None]).sum(0) / (Wt * lam_new[:, None] ** 2).sum(0)
        s = np.linalg.norm(th_new); th_new /= s; lam_new *= s
        if np.sign(th_new.sum()) < 0: th_new, lam_new = -th_new, -lam_new
        done = np.abs(th_new - th).max() < tol and np.abs(lam_new - lam).max() < tol
        th, lam = th_new, lam_new
        if done: break
    return lam, th
def fit(R, Wt):
    u, s, vt = np.linalg.svd(R); return als(R, Wt, vt[0])
def complement(lam, th):
    J = np.zeros((25, 10))
    for t in range(5):
        for d in range(5):
            J[t * 5 + d, t] = th[d]; J[t * 5 + d, 5 + d] = lam[t]
    U, S, Vt = np.linalg.svd(J); rank = int((S > 1e-10 * S[0]).sum())
    return U[:, rank:], rank
def wald(e, Q, Sig):
    a = Q.T @ e; M = Q.T @ Sig @ Q; return float(a @ np.linalg.solve(M, a))

out = {}
for st in ("cohorts", "gemonly"):
    key = lambda t, k: f"{st}|search+comment+like+purchase+watch|{t}|adj_{k}"
    R = np.stack([z[key(t, "seeds")].mean(0) for t in T])                  # 5x5 point (mean over 20 seeds)
    R42 = np.stack([z[key(t, "42")] for t in T])
    Dr = np.stack([z[key(t, "draws")] for t in T], 1).astype(float)       # 2000 x 5 x 5
    dev = (Dr - R42).reshape(len(Dr), 25); Sig = np.cov(dev, rowvar=False); sd = np.sqrt(np.diag(Sig)).reshape(5, 5)
    Wt = 1 / sd ** 2
    lam, th = fit(R, Wt); Rh = np.outer(lam, th)
    # convergence from random starts
    rng = np.random.default_rng(0); sols = []
    for _ in range(20):
        l2, t2 = als(R, Wt, rng.normal(size=5)); sols.append(float(np.abs(np.outer(l2, t2) - Rh).max()))
    Q, rank = complement(lam, th); e = (R - Rh).reshape(-1)
    W = wald(e, Q, Sig); df = Q.shape[1]
    from scipy.stats import chi2
    p_chi = float(chi2.sf(W, df))
    # bootstrap: recentred draws, refit, W*
    Ws, lams, ths = [], [], []
    for b in range(len(Dr)):
        Rb = Dr[b] - R42 + Rh
        lb, tb = als(Rb, Wt, th); Rhb = np.outer(lb, tb); Qb, _ = complement(lb, tb)
        Ws.append(wald((Rb - Rhb).reshape(-1), Qb, Sig)); lams.append(lb); ths.append(tb)
    Ws = np.array(Ws); p_boot = float((Ws >= W).mean())
    # intervals for lambda/theta: refit on draws recentred at the point estimate R (sampling variability)
    L2, T2 = [], []
    for b in range(len(Dr)):
        lb, tb = als(Dr[b] - R42 + R, Wt, th); L2.append(lb); T2.append(tb)
    L2, T2 = np.array(L2), np.array(T2)
    stdres = (R - Rh) / sd
    order = np.argsort(-np.abs(stdres).ravel())[:5]
    out[st] = {"lambda": {t: [round(float(lam[i]), 4), round(float(np.percentile(L2[:, i], 2.5)), 4), round(float(np.percentile(L2[:, i], 97.5)), 4)] for i, t in enumerate(T)},
               "theta_unit_norm": {d: [round(float(th[j]), 4), round(float(np.percentile(T2[:, j], 2.5)), 4), round(float(np.percentile(T2[:, j], 97.5)), 4)] for j, d in enumerate(D)},
               "W": round(W, 3), "df": df, "tangent_rank": rank, "p_chi2": round(p_chi, 4), "p_boot_primary": round(p_boot, 4),
               "W_boot_median": round(float(np.median(Ws)), 3),
               "largest_std_residuals": [[T[k // 5], D[k % 5], round(float(stdres.ravel()[k]), 3), round(float(R.ravel()[k]), 4), round(float(Rh.ravel()[k]), 4)] for k in order],
               "fit_check_max_abs_diff_20_random_starts": round(max(sols), 8),
               "r_point": R.round(4).tolist(), "r_fitted": Rh.round(4).tolist()}
    print(st, json.dumps({k: out[st][k] for k in ("W", "df", "p_chi2", "p_boot_primary", "fit_check_max_abs_diff_20_random_starts", "largest_std_residuals")}))
json.dump(out, open(sys.argv[2], "w"), indent=1)
