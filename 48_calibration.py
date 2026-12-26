"""
Downstream - Step 48: does "70% risk" really mean about 70%, in every region?

Checks calibration (how well the predicted chance matches what really happened) for
  F  forward in time: train before 2024, predict 2024-26 (the model a user would get, with site history)
  U  untested sites: the no-history model, each site held out (predictions saved by step 44)
nationally and in each of the 9 regions, then tries three versions:
  raw          the model's own numbers
  national     one isotonic recalibration curve for the whole US
  per-region   one curve per region (Platt scaling where a region has too few samples)
Rule stated before running: the recalibration curves are always fitted on data the score never sees
  F: curves fitted on 2023 predictions from a model trained before 2023, scored on 2024-26
  U: curves fitted on 4 of 5 site groups, applied to the 5th (cross-fitting)
and the version kept for the frozen model is per-region unless it is worse than national on both F and U.

Measures: ECE (expected calibration error = average gap between predicted and observed, 10 bins),
the largest gap in any bin with 50+ samples, Brier score, and the observed unsafe share among
samples given 60-80% risk.

Usage (from the Downstream folder, after steps 43 and 44):  python 48_calibration.py
Writes results_v5/calibration.json, results_v5/calibration_curves.png, results_v5/calibrators.json
"""
import importlib.util
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("s43", Path(__file__).with_name("43_land_flow_tuning.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
C, S = M.C, M.S
FULL = S.RAINF + S.HISTF + S.SITEF + C.TIMING + C.AREA + M.LAND + M.FLOWF
NOHIST = S.RAINF + S.SITEF + C.TIMING + C.AREA + M.LAND + M.FLOWF


# ---------------------------------------------------------------- calibration tools
def ece(y, p, bins=10):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    gap = np.abs(np.bincount(b, p, bins) - np.bincount(b, y, bins))
    big = n >= 50
    return {"ece": round(float(gap.sum() / len(y)), 4),
            "max_gap_bins50": round(float((gap[big] / n[big]).max()), 3) if big.any() else None,
            "brier": round(float(np.mean((p - y) ** 2)), 4),
            "observed_when_60_80pct": round(float(y[(p >= 0.6) & (p < 0.8)].mean()), 3) if ((p >= 0.6) & (p < 0.8)).sum() >= 30 else None,
            "n_60_80pct": int(((p >= 0.6) & (p < 0.8)).sum()), "n": int(len(y))}


def curve(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    b = np.minimum((np.clip(p, 0, 1) * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    ok = n >= 30
    return (np.bincount(b, p, bins)[ok] / n[ok]), (np.bincount(b, y, bins)[ok] / n[ok])


class Calib:
    """Isotonic where there is enough data, else Platt scaling, else identity. Saved as plain numbers."""

    def fit(self, y, p):
        y, p = np.asarray(y), np.asarray(p)
        pos, neg = int(y.sum()), int(len(y) - y.sum())
        if len(y) >= 1000 and pos >= 50 and neg >= 50:
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999).fit(p, y)
            self.kind, self.x, self.y = "isotonic", iso.X_thresholds_.tolist(), iso.y_thresholds_.tolist()
        elif pos >= 10 and neg >= 10:
            lr = LogisticRegression().fit(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))[:, None], y)
            self.kind, self.a, self.b = "platt", float(lr.coef_[0, 0]), float(lr.intercept_[0])
        else:
            self.kind = "identity"
        return self

    def __call__(self, p):
        p = np.asarray(p, float)
        if self.kind == "isotonic":
            return np.interp(p, self.x, self.y)
        if self.kind == "platt":
            z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
            return 1 / (1 + np.exp(-(self.a * z + self.b)))
        return p

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items()}


def fit_calibrators(y, p, region):
    nat = Calib().fit(y, p)
    reg = {r: Calib().fit(y[region == r], p[region == r]) for r in np.unique(region)}
    return nat, reg


def apply(nat, reg, p, region):
    out = nat(p)
    for r, c in reg.items():
        m = region == r
        if m.any() and c.kind != "identity":
            out[m] = c(p[m])
    return out


def score_all(y, region, versions):
    res = {"national": {k: ece(y, v) for k, v in versions.items()}, "by_region": {}}
    for r in sorted(np.unique(region)):
        m = region == r
        if y[m].sum() >= 10:
            res["by_region"][r] = {k: ece(y[m], v[m]) for k, v in versions.items()}
    return res


def main():
    t0 = time.time()
    S.PARAMS.update(json.loads((S.R5 / "land_flow_tuning.json").read_text())["tuning"]["chosen"])
    t = M.load()
    out = {}

    # ---------------- F: forward in time
    va_tr, va = t[t.date < "2023-01-01"], t[(t.date >= "2023-01-01") & (t.date < "2024-01-01")]
    tr, te = t[t.date < "2024-01-01"], t[t.date >= "2024-01-01"]
    p_va = C.predict(va_tr, va, FULL)
    p_te = C.predict(tr, te, FULL)
    print(f"forward-in-time predictions done ({time.time() - t0:.0f}s)", flush=True)
    nat, reg = fit_calibrators(va.y.to_numpy(), p_va, va.region.to_numpy())
    rte = te.region.to_numpy()
    F = {"raw": p_te, "national": nat(p_te), "per-region": apply(nat, reg, p_te, rte)}
    out["F_forward_in_time"] = score_all(te.y.to_numpy(), rte, F)
    out["F_forward_in_time"]["calibrator_kinds"] = {r: c.kind for r, c in reg.items()}

    # ---------------- U: untested sites (no-history model, site held out; from step 44)
    hp = pd.read_csv(S.R5 / "hotspot_sample_predictions.csv.gz")
    assert len(hp) == len(t) and (hp.site.to_numpy() == t.site.to_numpy()).all(), "re-run step 44 first"
    pu, yu, ru = hp.p_site.to_numpy(), t.y.to_numpy(), t.region.to_numpy()
    U = {"raw": pu, "national": np.empty(len(t)), "per-region": np.empty(len(t))}
    for a, b in GroupKFold(5).split(t, yu, t.site):
        n_, r_ = fit_calibrators(yu[a], pu[a], ru[a])
        U["national"][b] = n_(pu[b])
        U["per-region"][b] = apply(n_, r_, pu[b], ru[b])
    out["U_untested_sites"] = score_all(yu, ru, U)
    print(f"untested-site calibration done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- which version to keep (rule stated in the header)
    eF = {k: v["ece"] for k, v in out["F_forward_in_time"]["national"].items()}
    eU = {k: v["ece"] for k, v in out["U_untested_sites"]["national"].items()}
    worse_both = eF["per-region"] > eF["national"] and eU["per-region"] > eU["national"]
    keep = "national" if worse_both else "per-region"
    out["kept"] = keep
    regs = sorted(out["F_forward_in_time"]["by_region"])
    for name in ("F_forward_in_time", "U_untested_sites"):
        br = out[name]["by_region"]
        out[name]["worst_region_ece"] = {k: max(br[r][k]["ece"] for r in br) for k in ("raw", "national", "per-region")}

    # ---------------- calibrators for the frozen model (step 50): fitted on the most recent honest predictions
    nF, rF = fit_calibrators(te.y.to_numpy(), p_te, rte)            # with-history model, 2024-26 forward predictions
    nU, rU = fit_calibrators(yu, pu, ru)                              # no-history model, site held out
    (S.R5 / "calibrators.json").write_text(json.dumps({
        "kept": keep,
        "with_history": {"national": nF.to_dict(), "by_region": {r: c.to_dict() for r, c in rF.items()}},
        "untested": {"national": nU.to_dict(), "by_region": {r: c.to_dict() for r, c in rU.items()}}}))

    # ---------------- figure: reliability curves by region, raw vs kept
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    allr = ["All US"] + regs
    fig, axs = plt.subplots(2, 5, figsize=(17, 7.2), sharex=True, sharey=True)
    for ax, r in zip(axs.ravel(), allr):
        mF = np.ones(len(te), bool) if r == "All US" else rte == r
        mU = np.ones(len(t), bool) if r == "All US" else ru == r
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
        for p, y_, m, col, lab in ((F["raw"], te.y.to_numpy(), mF, "#9aa5b1", "raw, forward in time"),
                                   (F[keep], te.y.to_numpy(), mF, "#1f4e9c", "recalibrated, forward in time"),
                                   (U[keep], yu, mU, "#d1495b", "recalibrated, untested sites")):
            if y_[m].sum() >= 10:
                x, o = curve(y_[m], p[m])
                ax.plot(x, o, marker="o", ms=3.5, color=col, lw=1.8, label=lab)
        e = out["F_forward_in_time"]["national" if r == "All US" else "by_region"]
        e = e if r == "All US" else e.get(r, {})
        ax.set_title(r + (f"\nECE {e[keep]['ece']:.3f} (raw {e['raw']['ece']:.3f})" if e else ""), fontsize=10)
        ax.grid(alpha=0.25)
    for ax in axs[:, 0]:
        ax.set_ylabel("observed unsafe share")
    for ax in axs[-1]:
        ax.set_xlabel("predicted risk")
    axs[0, 0].legend(fontsize=7.5, loc="upper left", frameon=False)
    fig.suptitle("Does predicted risk match what happened? (REAL data; 2024-26 forward in time and untested sites)", fontsize=12)
    fig.tight_layout()
    fig.savefig(S.R5 / "calibration_curves.png", dpi=150)

    out["minutes"] = round((time.time() - t0) / 60, 1)
    (S.R5 / "calibration.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("kept", "minutes")} | {
        "F": {k: v["ece"] for k, v in out["F_forward_in_time"]["national"].items()},
        "U": {k: v["ece"] for k, v in out["U_untested_sites"]["national"].items()},
        "F_worst_region": out["F_forward_in_time"]["worst_region_ece"],
        "U_worst_region": out["U_untested_sites"]["worst_region_ece"]}, indent=1))


if __name__ == "__main__":
    main()
