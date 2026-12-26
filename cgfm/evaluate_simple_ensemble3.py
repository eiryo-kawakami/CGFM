#
# License-free k-way ensemble: PHAGE-FM (mJEPA 3-seed mean) + partners (default AR(8) + profile), weights on
# the simplex (--step, default 0.05). ridgeP = Ridge trained on PHAGE training subjects (train_ridge_long.py). AR and profile are fitted per origin on the person's own history only (no training data,
# no third-party model). Weighting exactly as evaluate_robust_ensemble.py: global_val (validation-fitted
# w(h)), online_n0 (per-person causal realised errors + validation prior of n0 pseudo-origins; primary n0
# chosen on validation), fixed (1/3 each), oracle_test (global w fitted on the test set; upper bound).
# The Chronos-2 two-way online ensemble is shown for reference.
#
#   python evaluate_simple_ensemble3.py [--partners ar ridgeP] [--step 0.05] [--tag name]
#
import os
import argparse
import itertools

import numpy as np
import pandas as pd

from evaluate_horizon_curve import subject_sums, boot, REPORT_H
from evaluate_robust_ensemble import load, smooth

N0_GRID = [10, 30, 100, 300]
PARTNERS = ["ar", "profile"]
SIMPLEX = None


def simplex(k, step):
    n = int(round(1 / step))
    return np.array([c + (n - sum(c),) for c in itertools.product(range(n + 1), repeat=k - 1) if sum(c) <= n]) / n


def stack(d):
    A = [load(d, p) for p in PARTNERS]
    return dict(Y=A[0]["Y"], M=np.stack([A[0]["P"]] + [x["C"] for x in A]), subj=A[0]["subj"], t=A[0]["t"])


def comb(M, w):                      # M [3, N, H], w [N, H, 3] or [H, 3]
    return np.einsum("knh,...hk->...nh" if w.ndim == 2 else "knh,nhk->nh", M, w)


def mae_grid(D):
    return np.stack([np.abs(np.tensordot(g, D["M"], 1) - D["Y"]).mean(0) for g in SIMPLEX])    # [G, H]


def smooth_w(W):                     # W [..., H, 3] -> smoothed over H, renormalised
    S = np.moveaxis(smooth(np.moveaxis(W, -1, 0)), 0, -1)
    return S / S.sum(-1, keepdims=True)


def online(D, prior, n0):
    N, H = D["Y"].shape
    W = np.empty((N, H, D["M"].shape[0]))
    lag = (np.arange(H) + 1) * 15
    for s in np.unique(D["subj"]):
        ii = np.where(D["subj"] == s)[0]
        ii = ii[np.argsort(D["t"][ii], kind="stable")]
        t = D["t"][ii]
        E = np.abs(np.einsum("gk,knh->gnh", SIMPLEX, D["M"][:, ii]) - D["Y"][ii])               # [G, n, H]
        cs = np.concatenate([np.zeros((len(SIMPLEX), 1, H)), np.cumsum(E, 1)], 1)
        k = np.stack([np.searchsorted(t, t - lag[h], side="right") for h in range(H)], 1)
        past = np.take_along_axis(cs, np.broadcast_to(k[None], (len(SIMPLEX),) + k.shape), 1)
        W[ii] = SIMPLEX[(past + n0 * prior[:, None, :]).argmin(0)]
    return smooth_w(W)


def main():
    global PARTNERS, SIMPLEX
    ap = argparse.ArgumentParser()
    ap.add_argument("--partners", nargs="+", default=["ar", "profile"])
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    PARTNERS = a.partners
    SIMPLEX = simplex(len(PARTNERS) + 1, a.step)
    names = ["PHAGE-FM"] + PARTNERS
    kw = "+".join(names[1:])
    print(f"partners {PARTNERS}, {len(SIMPLEX)} simplex points")
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)
    H_SHOW = [h * 15 for h in REPORT_H]
    V = stack("./eval_v2_PHAGEval")
    prior = mae_grid(V)
    wg = smooth_w(SIMPLEX[prior.argmin(0)])                                                   # [H, 3]
    print("== validation-fitted weights ==")
    print(pd.DataFrame(wg[[h - 1 for h in REPORT_H]], index=H_SHOW, columns=names).round(2).T.to_string())
    vm = {n0: np.abs(comb(V["M"], online(V, prior, n0)) - V["Y"]).mean() for n0 in N0_GRID}
    print("validation MAE (all horizons): global", round(np.abs(comb(V["M"], wg) - V["Y"]).mean(), 3),
          " online", {k: round(v, 3) for k, v in vm.items()})
    n0 = min(vm, key=vm.get); print("primary n0 =", n0)

    for d in ("./eval_v2_PHAGEtest", "./eval_v2_CGMacros"):
        D = stack(d)
        Cd = load(d, "chronos2_672")
        wo = online(D, prior, n0)
        F = {nm: D["M"][i] for i, nm in enumerate(names)}
        F.update({"ens_fixed(equal)": D["M"].mean(0), "ens_global_val": comb(D["M"], wg),
                  f"ens_online_n0={n0}": comb(D["M"], wo),
                  "ens_oracle_test": comb(D["M"], smooth_w(SIMPLEX[mae_grid(D).argmin(0)])),
                  "Chronos-2": Cd["C"]})
        cw = pd.read_csv(os.path.join(d, "tsfm", "robust_ensemble_curve.csv"))       # Chronos online ensemble (n0=100)
        rows = []
        for m, P in F.items():
            AE = np.abs(P - D["Y"])
            rows.append(pd.Series(np.r_[AE[:, [h - 1 for h in REPORT_H]].mean(0), AE.mean()], index=H_SHOW + ["all_h"], name=m))
        c = cw[cw.method == "ens_online_n0=100"].set_index("horizon_min").mae
        rows.append(pd.Series(np.r_[c.loc[H_SHOW].values, c.mean()], index=H_SHOW + ["all_h"], name="PHAGE-FM+Chronos-2 online (ref)"))
        tab = pd.DataFrame(rows)
        tab.to_csv(os.path.join(d, "tsfm", f"simple_ensemble_{a.tag or kw}_mae.csv"))
        print(f"\n######## {d}\n== MAE (mg/dL) ==\n" + tab.round(2).to_string())
        best = f"ens_online_n0={n0}"
        print(f"== {best} - B (* CI<0 = 3-way better, + CI>0); subject win rate ==")
        out = []
        for ref in ["PHAGE-FM", "Chronos-2"] + PARTNERS:
            Dd = np.abs(F[best] - D["Y"]) - np.abs(F[ref] - D["Y"])
            Sd, nd = subject_sums(Dd, D["subj"])
            lo, hi, _ = boot(Sd, nd, rng, 2000)
            _, _, ta = boot(Sd.mean(1, keepdims=True), nd, rng, 2000)
            S1, _ = subject_sums(np.abs(F[best] - D["Y"]), D["subj"]); S2, _ = subject_sums(np.abs(F[ref] - D["Y"]), D["subj"])
            win = (S1 < S2).mean(0)
            cells = [f"{Dd[:, h - 1].mean():+.2f}{'*' if hi[h - 1] < 0 else ('+' if lo[h - 1] > 0 else '')} ({100 * win[h - 1]:.0f}%)" for h in REPORT_H]
            la, ha = np.percentile(ta, [2.5, 97.5])
            cells.append(f"{Dd.mean():+.3f}{'*' if ha < 0 else ('+' if la > 0 else '')}")
            out.append(pd.Series(cells, index=H_SHOW + ["all_h"], name=f"vs {ref}"))
        print(pd.DataFrame(out).to_string())
        print(f"mean online weights ({' / '.join(names)}) at 15m, 2h, 24h:",
              [tuple(wo[:, h - 1].mean(0).round(2)) for h in (1, 8, 96)])


if __name__ == "__main__":
    main()
