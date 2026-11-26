import numpy as np
from scipy import stats
from abeval import stats as S, simulate as sim, experiments as E


def test_wilson_contains_phat_and_bounds():
    lo, hi = S.wilson_ci(70, 100)
    assert lo < 0.7 < hi and 0 <= lo and hi <= 1
    assert S.wilson_ci(0, 10)[0] == 0 or S.wilson_ci(0, 10)[0] < 1e-9


def test_ztest_matches_scipy_chi2():
    k1, n1, k2, n2 = 60, 100, 75, 100
    _, z, p = S.two_prop_ztest(k1, n1, k2, n2)
    table = [[k1, n1 - k1], [k2, n2 - k2]]
    p_chi = stats.chi2_contingency(table, correction=False)[1]
    assert abs(p - p_chi) < 1e-9


def test_mcnemar_known_values():
    assert S.mcnemar_exact(0, 0) == 1.0
    assert abs(S.mcnemar_exact(10, 10) - 1.0) < 1e-12
    assert S.mcnemar_exact(2, 12) < 0.02


def test_sample_size_textbook():
    # 70% -> 75%, alpha .05, power .8: about 1250 per arm
    n = S.sample_size_two_prop(0.70, 0.75)
    assert 1200 <= n <= 1300


def test_holm_properties():
    p = np.array([0.01, 0.04, 0.03, 0.5])
    adj = S.holm(p)
    assert np.all(adj >= p) and np.all(adj <= 1)
    assert abs(adj[0] - 0.04) < 1e-12          # 4 * 0.01
    assert S.holm([0.2])[0] == 0.2


def test_kappa_bounds():
    x = np.array([1, 0, 1, 1, 0, 0] * 10)
    assert S.cohens_kappa(x, x) == 1.0
    assert abs(S.cohens_kappa(x, 1 - x) + 1.0) < 1e-9


def test_paired_bootstrap_covers_true_diff():
    rng = np.random.default_rng(0)
    a, b = sim.paired_outcomes(rng, 3000, 0.70, 0.06, 1.0)
    mean, lo, hi = S.paired_bootstrap_ci(a, b, n_boot=1000)
    assert lo < 0.06 < hi and lo < mean < hi


def test_simulator_hits_requested_lift():
    rng = np.random.default_rng(1)
    a, b = sim.paired_outcomes(rng, 200_000, 0.70, 0.05, 1.5)
    assert abs(a.mean() - 0.70) < 0.01 and abs((b.mean() - a.mean()) - 0.05) < 0.01


def test_aa_false_positive_is_calibrated():
    r = E.exp_aa_false_positive(n=300, sims=1500)
    assert 0.03 < r["false_positive_rate"] < 0.07


def test_peeking_inflates_and_bonferroni_fixes():
    r = E.exp_peeking(looks=8, step=60, sims=800)
    assert r["peeking_fpr"] > 2 * r["fixed_horizon_fpr"]
    assert r["bonferroni_peeking_fpr"] < 0.07


def test_paired_beats_unpaired_when_prompts_vary():
    r = E.exp_paired_vs_unpaired(n=300, sims=400)
    assert r["mcnemar_power"] > r["unpaired_power"]


def test_judge_noise_shrinks_lift():
    r = E.exp_judge_noise(errors=(0.0, 0.2), n=400, sims=200)
    clean, noisy = r["rows"]
    assert noisy["measured_lift"] < clean["measured_lift"] * 0.8
    assert noisy["power"] < clean["power"]


def test_holm_controls_fwer():
    r = E.exp_multiple_comparisons(variants=6, n=300, sims=800)
    assert r["uncorrected_fwer"] > 0.2 and r["holm_fwer"] < 0.08
