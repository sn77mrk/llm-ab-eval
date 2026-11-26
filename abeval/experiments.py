"""Six experiments; each returns a dict that run_experiments.py renders."""
from __future__ import annotations
import numpy as np
from . import simulate as S
from .stats import (two_prop_ztest, mcnemar_exact, paired_counts, sample_size_two_prop,
                    holm, cohens_kappa)

ALPHA = 0.05


def exp_aa_false_positive(n=500, sims=4000, seed=1):
    """A/A test: no true difference. A calibrated test rejects ~alpha of the time."""
    rng = np.random.default_rng(seed)
    rej = 0
    for _ in range(sims):
        a = rng.random(n) < 0.7
        b = rng.random(n) < 0.7
        _, _, p = two_prop_ztest(a.sum(), n, b.sum(), n)
        rej += p < ALPHA
    return {"n_per_arm": n, "sims": sims, "false_positive_rate": rej / sims}


def exp_power_curve(lifts=(0.03, 0.05, 0.08), ns=(100, 200, 400, 800, 1600), sims=1500, seed=2, base=0.70):
    """Simulated power of the unpaired z-test vs n, with the analytic n for 80% power."""
    rng = np.random.default_rng(seed)
    out = {"base": base, "lifts": list(lifts), "ns": list(ns), "power": {}, "n_for_80pct": {}}
    for lift in lifts:
        row = []
        for n in ns:
            hit = 0
            for _ in range(sims):
                a = rng.random(n) < base
                b = rng.random(n) < base + lift
                _, _, p = two_prop_ztest(a.sum(), n, b.sum(), n)
                hit += p < ALPHA
            row.append(hit / sims)
        out["power"][str(lift)] = row
        out["n_for_80pct"][str(lift)] = sample_size_two_prop(base, base + lift)
    return out


def exp_peeking(looks=10, step=100, sims=3000, seed=3):
    """Peeking: test after every `step` prompts and stop at the first p < alpha."""
    rng = np.random.default_rng(seed)
    n = looks * step
    naive = bonf = fixed = 0
    for _ in range(sims):
        a = rng.random(n) < 0.7
        b = rng.random(n) < 0.7
        ps = []
        for k in range(1, looks + 1):
            m = k * step
            ps.append(two_prop_ztest(a[:m].sum(), m, b[:m].sum(), m)[2])
        naive += min(ps) < ALPHA
        bonf += min(ps) < ALPHA / looks
        fixed += ps[-1] < ALPHA
    return {"looks": looks, "sims": sims, "fixed_horizon_fpr": fixed / sims,
            "peeking_fpr": naive / sims, "bonferroni_peeking_fpr": bonf / sims}


def exp_paired_vs_unpaired(n=400, lift=0.05, sims=1500, seed=4, difficulty_sd=1.5):
    """Same prompts for both variants: McNemar uses the pairing, the z-test ignores it."""
    rng = np.random.default_rng(seed)
    pair = unpair = 0
    corr = []
    for _ in range(sims):
        a, b = S.paired_outcomes(rng, n, 0.70, lift, difficulty_sd)
        bb, cc = paired_counts(a, b)
        pair += mcnemar_exact(bb, cc) < ALPHA
        unpair += two_prop_ztest(a.sum(), n, b.sum(), n)[2] < ALPHA
        corr.append(np.corrcoef(a, b)[0, 1])
    return {"n": n, "true_lift": lift, "mcnemar_power": pair / sims,
            "unpaired_power": unpair / sims, "mean_outcome_correlation": float(np.mean(corr))}


def exp_judge_noise(errors=(0.0, 0.05, 0.10, 0.20), n=600, lift=0.08, sims=800, seed=5):
    """A noisy LLM judge shrinks the measured lift by (1 - 2*error) and costs power."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in errors:
        meas, hit, kap = [], 0, []
        for _ in range(sims):
            a, b = S.paired_outcomes(rng, n, 0.70, lift, 1.0)
            ja, jb = S.noisy_judge(rng, a, e), S.noisy_judge(rng, b, e)
            meas.append(jb.mean() - ja.mean())
            bb, cc = paired_counts(ja, jb)
            hit += mcnemar_exact(bb, cc) < ALPHA
            kap.append(cohens_kappa(a, ja))
        rows.append({"judge_error": e, "kappa_vs_truth": float(np.mean(kap)),
                     "measured_lift": float(np.mean(meas)),
                     "expected_lift": lift * (1 - 2 * e), "power": hit / sims})
    return {"n": n, "true_lift": lift, "rows": rows}


def exp_multiple_comparisons(variants=8, n=500, sims=3000, seed=6):
    """8 variants that are all equal to control: how often is *any* declared better?"""
    rng = np.random.default_rng(seed)
    raw = hol = 0
    for _ in range(sims):
        ctrl = rng.random(n) < 0.7
        ps = []
        for _v in range(variants):
            v = rng.random(n) < 0.7
            ps.append(two_prop_ztest(ctrl.sum(), n, v.sum(), n)[2])
        raw += min(ps) < ALPHA
        hol += holm(ps).min() < ALPHA
    return {"variants": variants, "sims": sims, "uncorrected_fwer": raw / sims, "holm_fwer": hol / sims}
