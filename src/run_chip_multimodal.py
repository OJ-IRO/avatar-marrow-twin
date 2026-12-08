"""
Tier 2b: what does single-cell RNA-seq add, and what does it not?

Three readings of the published chip radiation data, all with five free
parameters, so their maximised likelihoods compare directly:

  KILL          the classical reading: every compartment has its own intrinsic
                radiosensitivity, nothing else changes. Free alpha for S, N1,
                N2, E1, E3.

  DIFFERENTIATE this model: uniform alpha, stem excess, proliferation and
                lineage terms, plus a radiation-driven differentiation shift
                kappa that RAISES INFLOW to the mature compartments
                (maturation rates x (1 + kappa*D)).

  RETAIN        the alternative that props mature compartments up the other
                way: radiation SLOWS OUTFLOW from them (mature-cell death and
                neutrophil egress to the vascular channel / (1 + eta*D)), as
                endothelial damage reducing intravasation would. Free alpha for
                S, N1, E1, one shared alpha for mature cells, and eta.

Part 1 fits all three to the real Chou et al. cytometry. Part 2 asks, at known
truth, how well each data type separates DIFFERENTIATE from RETAIN. (KILL is
not used there: DIFFERENTIATE contains it as kappa -> 0, so the comparison
would be a tie by construction rather than a test.)

The scRNA-seq observation layer. NASA names single-cell RNA-seq as the AVATAR
assay. Each output attaches to the ODE state through its own observation
equation:

  composition   fraction of cells in each gel compartment, irradiated vs
                control: the quantity cytometry measures, relabelled.
  cycle phase   S/G2M-scored fraction per proliferating compartment. Division
                is rho_X * c, with c the crowding factor, so the irradiated /
                control ratio is c_irr / c_ctrl.
  velocity      RNA velocity along each differentiation trajectory measures the
                RATE of maturation, not the stock of cells. The model's
                maturation rate in N1, E1 and E2 is mu_X * (1 + kappa*D);
                stem commitment is not boosted, so CD34+ is an internal
                control. A per-dose offset b(D), common to every compartment,
                absorbs any direct radiation artefact on splicing kinetics and
                is profiled out, so only the CONTRAST between maturing
                compartments and CD34+ carries information.

The hypothesis under test: stocks at one timepoint cannot tell more inflow
from less outflow; a rate measurement can.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))
import chip_twin as ct
from run_chip_radiation import FIT_OBS, HELDOUT_OBS, DONOR_OBS

RES = Path(__file__).resolve().parents[1] / "results"
T_IRR, T_READ = 10.0, 14.0
DOSES = (1.0, 2.0, 4.0)
SC_DOSES = (1.0, 4.0)                  # doses sampled for scRNA-seq
GEL = ["S", "N1", "N2", "E1", "E2", "E3", "M"]
MATURING = ["N1", "E1", "E2"]          # maturation rate boosted by kappa
VEL_COMPS = MATURING + ["S"]           # S = internal control
CYCLING = ["S", "N1", "E1", "E2"]

# --- noise model: log-scale SDs per observation ------------------------
SIGMA = dict(cyto=0.13,    # same as the Tier 0 hierarchy
             comp=0.15,    # scRNA composition, compartment-level
             cycle=0.15,   # cycle-phase fraction
             vel=0.30)     # velocity, compartment-level; swept below

CONFIGS = {
    "cytometry only":      ("cyto",),
    "+ scRNA composition": ("cyto", "comp"),
    "+ cycle phase":       ("cyto", "comp", "cycle"),
    "+ RNA velocity":      ("cyto", "comp", "cycle", "vel"),
}


# ---------------------------------------------------------------------------
# Forward model: integrate days 0-10 once, then only the post-exposure leg
# ---------------------------------------------------------------------------
class Forward:
    def __init__(self, theta_core):
        self.p = ct.unpack(theta_core)
        sol = solve_ivp(ct.rhs, (0.0, T_IRR), ct.Y0, args=(self.p,),
                        method="LSODA", rtol=1e-8, atol=1e-3)
        self.y10 = np.maximum(sol.y[:, -1], 0.0)
        self.ctrl = self._leg(self.y10, 1.0, 1.0)

    def _leg(self, y_start, mb, retain):
        p = self.p
        par = dict(p, mat_boost=mb,
                   lam_2=p["lam_2"] / retain, eps=p["eps"] / retain,
                   lam_e3=p["lam_e3"] / retain)
        sol = solve_ivp(ct.rhs, (T_IRR, T_READ), y_start, args=(par,),
                        method="LSODA", rtol=1e-7, atol=1e-3)
        return np.maximum(sol.y[:, -1], 1e-9)

    def crowding(self, y):
        gel = sum(y[ct.IDX[n]] for n in GEL)
        return max(1e-6, 1.0 - gel / self.p["K"])

    def run(self, alphas, kappa, eta):
        out = {}
        for d in DOSES:
            surv = np.array([np.exp(-alphas[n] * d) for n in ct.NAMES])
            mb = 1.0 + kappa * d
            out[d] = dict(y=self._leg(self.y10 * surv, mb, 1.0 + eta * d), mb=mb)
        return out


def readout(y, name):
    return ct.readouts(y[:, None])[name][0]


# ---------------------------------------------------------------------------
# Families: 5 free parameters -> (per-compartment alpha, kappa, eta)
# ---------------------------------------------------------------------------
def map_differentiate(f):
    a_base, a_prolif, a_lin, a_stem, kappa = f
    rad = np.array([a_base, a_prolif, a_lin, a_stem, 1e6, kappa])
    return {n: ct.alpha_for(n, rad) for n in ct.NAMES}, kappa, 0.0


def map_kill(f):
    aS, aN1, aN2, aE1, aE3 = f
    # unreported compartments take their nearest measured neighbour: E2
    # (transitional, still dividing) from E1; vascular neutrophils and
    # megakaryocytes (post-mitotic) from N2
    return dict(S=aS, N1=aN1, N2=aN2, Nv=aN2, E1=aE1, E2=aE1, E3=aE3,
                M=aN2), 0.0, 0.0


def map_retain(f):
    aS, aN1, aE1, a_mat, eta = f
    return dict(S=aS, N1=aN1, N2=a_mat, Nv=a_mat, E1=aE1, E2=aE1, E3=a_mat,
                M=a_mat), 0.0, eta


FAMILIES = {
    "differentiate": dict(map=map_differentiate, lo=np.zeros(5),
                          hi=np.array([2, 8, 4, 6, 2.0]),
                          p0=np.array([0.11, 0.0, 0.0, 1.34, 0.40])),
    "kill":          dict(map=map_kill, lo=np.zeros(5), hi=np.full(5, 6.0),
                          p0=np.array([1.3, 0.3, 0.1, 0.8, 0.25])),
    "retain":        dict(map=map_retain, lo=np.zeros(5),
                          hi=np.array([6, 6, 6, 6, 5.0]),
                          p0=np.array([1.4, 0.3, 0.8, 0.1, 0.5])),
}


# ---------------------------------------------------------------------------
# Predictions for every observation type
# ---------------------------------------------------------------------------
def predict(fw, family, f):
    alphas, kappa, eta = FAMILIES[family]["map"](f)
    runs = fw.run(alphas, kappa, eta)
    ctrl = fw.ctrl
    tot_c = sum(ctrl[ct.IDX[n]] for n in GEL)
    c_ctrl = fw.crowding(ctrl)
    pred = {"cyto": np.array([np.log(readout(runs[d]["y"], r) / readout(ctrl, r))
                              for r, d, _, _ in FIT_OBS])}
    comp, cyc, vel = [], [], []
    for d in SC_DOSES:
        y = runs[d]["y"]
        tot_i = sum(y[ct.IDX[n]] for n in GEL)
        comp += [np.log((y[ct.IDX[n]] / tot_i) / (ctrl[ct.IDX[n]] / tot_c))
                 for n in GEL]
        cyc += [np.log(fw.crowding(y) / c_ctrl)] * len(CYCLING)
        vel += [np.log(runs[d]["mb"]) if n in MATURING else 0.0
                for n in VEL_COMPS]
    pred.update(comp=np.array(comp), cycle=np.array(cyc), vel=np.array(vel))
    return pred


def residuals(pred, data, blocks, sigma):
    out = []
    for b in blocks:
        r = pred[b] - data[b]
        if b == "vel":
            # profile out the per-dose offset b(D): within each dose, remove
            # the mean residual across the four compartments
            r = r.reshape(len(SC_DOSES), len(VEL_COMPS))
            r = (r - r.mean(axis=1, keepdims=True)).ravel()
        out.append(r / sigma[b])
    return np.concatenate(out)


def fit(fw, family, data, blocks, sigma, starts):
    fam = FAMILIES[family]
    best = None
    for s in starts:
        s = np.clip(s, fam["lo"] + 1e-6, fam["hi"] - 1e-6)
        sol = least_squares(
            lambda f: residuals(predict(fw, family, f), data, blocks, sigma),
            s, bounds=(fam["lo"], fam["hi"]), xtol=1e-10, ftol=1e-10,
            max_nfev=400)
        if best is None or sol.cost < best.cost:
            best = sol
    return best            # cost = 0.5 * sum(z^2) = -logL + const


def multistart(family, n, seed):
    fam = FAMILIES[family]
    rng = np.random.default_rng(seed)
    return [fam["p0"]] + [np.clip(fam["p0"] * np.exp(rng.normal(0, 0.6, 5)) + 0.03,
                                  fam["lo"], fam["hi"]) for _ in range(n - 1)]


# ---------------------------------------------------------------------------
def part1_real_data(fw):
    data = {"cyto": np.array([np.log(o) for _, _, o, _ in FIT_OBS])}
    sigma = dict(SIGMA, cyto=1.0)          # plain least squares on log values
    res = {}
    for i, (family, fam) in enumerate(FAMILIES.items()):
        sol = fit(fw, family, data, ("cyto",), sigma, multistart(family, 16, 3 + i))
        alphas, kappa, eta = fam["map"](sol.x)
        runs = fw.run(alphas, kappa, eta)

        def fold(obs_list):
            return float(np.exp(np.mean([
                abs(np.log(readout(runs[d]["y"], r) / readout(fw.ctrl, r) / o))
                for r, d, o, _ in obs_list])))

        res[family] = dict(params=sol.x.tolist(),
                           alphas={k: float(v) for k, v in alphas.items()},
                           kappa=float(kappa), eta=float(eta),
                           fold_fit=fold(FIT_OBS), fold_heldout=fold(HELDOUT_OBS),
                           fold_donors=fold(DONOR_OBS))
    return res


PAIR = ("differentiate", "retain")


def part2_expected(fw, truth_params, sv_grid):
    """Noiseless discrimination: fit the WRONG family to the truth's exact
    predictions. The minimised misfit D is the expected log-likelihood ratio;
    for Gaussian errors P(correct) is approximately Phi(sqrt(D/2))."""
    out = {}
    for truth in PAIR:
        wrong = PAIR[1] if truth == PAIR[0] else PAIR[0]
        data = predict(fw, truth, truth_params[truth])
        starts = multistart(wrong, 8, 21) + [truth_params[wrong]]
        out[truth] = {}
        for cname, blocks in CONFIGS.items():
            for sv in (sv_grid if "vel" in blocks else [SIGMA["vel"]]):
                sol = fit(fw, wrong, data, blocks, dict(SIGMA, vel=sv), starts)
                key = cname if "vel" not in blocks else f"{cname} (sigma_v {sv:g})"
                D = float(sol.cost)
                out[truth][key] = dict(D=D, p_correct=float(norm.cdf(np.sqrt(D / 2))),
                                       wrong_fit=sol.x.tolist())
    return out


def part3_monte_carlo(fw, truth_params, wrong_starts, reps, seed=11):
    """Noisy replicates: fit both families to each, count which wins."""
    rng = np.random.default_rng(seed)
    out = {}
    for truth in PAIR:
        clean = predict(fw, truth, truth_params[truth])
        out[truth] = {}
        for cname in CONFIGS:
            blocks = CONFIGS[cname]
            wins, deltas = 0, []
            for _ in range(reps):
                data = {b: clean[b] + rng.normal(0, SIGMA[b], clean[b].shape)
                        for b in clean}
                cost = {fam: fit(fw, fam, data, blocks, SIGMA,
                                 [truth_params[fam], wrong_starts[cname][fam]]).cost
                        for fam in PAIR}
                other = PAIR[1] if truth == PAIR[0] else PAIR[0]
                delta = cost[other] - cost[truth]      # > 0 favours the truth
                deltas.append(float(delta))
                wins += delta > 0
            out[truth][cname] = dict(p_correct=wins / reps,
                                     median_log_LR=float(np.median(deltas)))
    return out


def main(reps=200):
    t0 = time.time()
    theta = np.array([json.loads((RES / "chip_core_params.json").read_text())
                      ["fitted"][n] for n in ct.FIT_NAMES])
    fw = Forward(theta)

    # the fast forward must match the radiation script
    from run_chip_radiation import predict_fraction
    radj = json.loads((RES / "chip_radiation_params.json").read_text())["rad"]
    rad = np.array([radj[n] for n in ct.RAD_NAMES])
    ref = np.array([np.log(predict_fraction(theta, rad, r, d)) for r, d, _, _ in FIT_OBS])
    mine = predict(fw, "differentiate", rad[[0, 1, 2, 3, 5]])["cyto"]
    worst = float(np.max(np.abs(ref - mine)))
    print(f"forward-model check vs run_chip_radiation: max |diff| {worst:.1e} log units")
    assert worst < 1e-3, "fast forward model disagrees with the reference"

    print("\n" + "=" * 76)
    print("PART 1  Three readings, each fitted to the real Chou et al. cytometry")
    print("=" * 76)
    real = part1_real_data(fw)
    for fam, r in real.items():
        a = r["alphas"]
        print(f"\n  {fam.upper():<14s} fitted {r['fold_fit']:.2f}x   held out "
              f"{r['fold_heldout']:.2f}x   five donors {r['fold_donors']:.2f}x")
        print("    alpha  " + "  ".join(f"{k} {a[k]:.2f}" for k in ("S", "N1", "E1", "N2", "E3"))
              + (f"   kappa {r['kappa']:.2f}/Gy" if fam == "differentiate" else "")
              + (f"   eta {r['eta']:.2f}/Gy" if fam == "retain" else ""))

    truth_params = {k: np.array(real[k]["params"]) for k in PAIR}

    print("\n" + "=" * 76)
    print("PART 2  Differentiate vs retain at known truth (noiseless misfit)")
    print("=" * 76)
    sv_grid = [0.15, 0.30, 0.60, 1.00]
    exp_ = part2_expected(fw, truth_params, sv_grid)
    for truth, rows in exp_.items():
        print(f"\n  truth = {truth}")
        for k, v in rows.items():
            print(f"    {k:<36s} D {v['D']:8.2f}   P(correct) ~ {v['p_correct']:.2f}")

    # starting points for the wrong family in each configuration (sigma_v 0.3)
    wrong_starts = {}
    for cname in CONFIGS:
        key = cname if cname != "+ RNA velocity" else "+ RNA velocity (sigma_v 0.3)"
        wrong_starts[cname] = {
            "retain": np.array(exp_["differentiate"][key]["wrong_fit"]),
            "differentiate": np.array(exp_["retain"][key]["wrong_fit"])}

    print("\n" + "=" * 76)
    print(f"PART 3  Monte Carlo, {reps} noisy replicates per cell")
    print("=" * 76)
    mc = part3_monte_carlo(fw, truth_params, wrong_starts, reps)
    for truth, rows in mc.items():
        print(f"\n  truth = {truth}")
        for k, v in rows.items():
            print(f"    {k:<22s} P(correct) {v['p_correct']:.2f}"
                  f"   median log LR {v['median_log_LR']:7.2f}")

    json.dump(dict(sigma=SIGMA, real=real, expected=exp_, monte_carlo=mc,
                   reps=reps, forward_check=worst),
              open(RES / "chip_multimodal.json", "w"), indent=2)
    print(f"\nwrote {RES/'chip_multimodal.json'}   ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
