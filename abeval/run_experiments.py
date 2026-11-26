"""Run all experiments, write results/results.json, figures and results/REPORT.md."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import experiments as E

C = {"a": "#1f3a5f", "b": "#c0392b", "c": "#2e8b57", "g": "#888888"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer simulations (smoke test)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    q = a.quick
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    R = {
        "aa": E.exp_aa_false_positive(sims=800 if q else 4000),
        "power": E.exp_power_curve(sims=300 if q else 1500),
        "peeking": E.exp_peeking(sims=600 if q else 3000),
        "paired": E.exp_paired_vs_unpaired(sims=300 if q else 1500),
        "judge": E.exp_judge_noise(sims=150 if q else 800),
        "multi": E.exp_multiple_comparisons(sims=600 if q else 3000),
    }
    R["runtime_s"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(R, indent=2))

    # figure 1: power curves
    p = R["power"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for lift, col in zip(p["lifts"], (C["a"], C["b"], C["c"])):
        ax.plot(p["ns"], p["power"][str(lift)], marker="o", color=col,
                label=f"+{int(lift*100)} pp (80% power needs n≈{p['n_for_80pct'][str(lift)]}/arm)")
    ax.axhline(0.8, color=C["g"], ls="--", lw=1); ax.set_xscale("log")
    ax.set_xlabel("prompts per variant"); ax.set_ylabel("simulated power")
    ax.set_title("How many eval prompts do you need? (baseline accuracy 70%)", fontsize=10)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "figures/power_curve.png", dpi=150); plt.close(fig)

    # figure 2: error rates under three bad/good practices
    k = R["peeking"]; m = R["multi"]
    labels = ["fixed horizon", "peek 10x,\nstop at p<.05", "peek 10x,\nBonferroni", "8 variants,\nuncorrected", "8 variants,\nHolm"]
    vals = [k["fixed_horizon_fpr"], k["peeking_fpr"], k["bonferroni_peeking_fpr"], m["uncorrected_fwer"], m["holm_fwer"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(labels, vals, color=[C["c"], C["b"], C["c"], C["b"], C["c"]])
    ax.axhline(0.05, color=C["g"], ls="--", lw=1); ax.set_ylabel("false-positive rate (no true effect)")
    for b_, v in zip(bars, vals): ax.text(b_.get_x() + b_.get_width() / 2, v + 0.005, f"{v:.1%}", ha="center", fontsize=8)
    ax.set_title("Same A/A data, different testing habits", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "figures/false_positives.png", dpi=150); plt.close(fig)

    # figure 3: judge noise
    j = R["judge"]["rows"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot([r["judge_error"] for r in j], [r["measured_lift"] for r in j], marker="o", color=C["a"], label="measured lift")
    ax.plot([r["judge_error"] for r in j], [r["expected_lift"] for r in j], ls="--", color=C["g"], label="theory: lift·(1−2·error)")
    ax2 = ax.twinx(); ax2.plot([r["judge_error"] for r in j], [r["power"] for r in j], marker="s", color=C["b"], label="power")
    ax.set_xlabel("judge error rate (label flips)"); ax.set_ylabel("measured accuracy lift"); ax2.set_ylabel("power")
    ax.set_title("A noisy LLM judge hides real improvements", fontsize=10)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center left")
    fig.tight_layout(); fig.savefig(out / "figures/judge_noise.png", dpi=150); plt.close(fig)

    aa, pr = R["aa"], R["paired"]
    jr = "\n".join(f"| {r['judge_error']:.0%} | {r['kappa_vs_truth']:.2f} | {r['measured_lift']*100:.1f} pp | {r['expected_lift']*100:.1f} pp | {r['power']:.0%} |" for r in j)
    pw = "\n".join(f"| +{int(l*100)} pp | {p['n_for_80pct'][str(l)]} | " + " | ".join(f"{v:.0%}" for v in p["power"][str(l)]) + " |" for l in p["lifts"])
    md = f"""# Results ({'quick run' if q else 'full run'}, {R['runtime_s']} s)

All data here is **simulated** (synthetic eval sets with known ground truth), so every claim can be checked against the truth.
Nothing in this report comes from a real product or a real customer.

## 1. Is the test calibrated? (A/A test)
{aa['sims']} A/A experiments, {aa['n_per_arm']} prompts per arm, no true difference: the z-test rejected in **{aa['false_positive_rate']:.1%}** of them (target 5%).

## 2. How many prompts do I need?
Simulated power of the two-proportion z-test (baseline 70%) next to the analytic sample size for 80% power.

| true lift | n/arm for 80% (analytic) | {' | '.join('n='+str(n) for n in p['ns'])} |
|---|---|{'---|'*len(p['ns'])}
{pw}

![power](figures/power_curve.png)

## 3. Peeking and many variants inflate false positives
Checking after every 100 prompts and stopping at the first p<0.05 gives **{k['peeking_fpr']:.1%}** false positives instead of {k['fixed_horizon_fpr']:.1%};
a Bonferroni correction over the looks brings it to {k['bonferroni_peeking_fpr']:.1%}.
Comparing {m['variants']} equal variants to a control and picking any p<0.05 declares a winner in **{m['uncorrected_fwer']:.1%}** of experiments; Holm correction gives {m['holm_fwer']:.1%}.

![false positives](figures/false_positives.png)

## 4. Use the pairing when both variants answer the same prompts
n={pr['n']} shared prompts, true lift +{int(pr['true_lift']*100)} pp, outcome correlation between variants {pr['mean_outcome_correlation']:.2f}:
McNemar power **{pr['mcnemar_power']:.0%}** vs unpaired z-test **{pr['unpaired_power']:.0%}** on identical data.

## 5. A noisy LLM judge shrinks the effect you can measure
True lift +{int(R['judge']['true_lift']*100)} pp, n={R['judge']['n']} prompts. The judge flips the true label with the given error rate.

| judge error | kappa vs truth | measured lift | expected lift·(1−2e) | power |
|---|---|---|---|---|
{jr}

![judge noise](figures/judge_noise.png)

**Take-away:** check judge agreement with humans (kappa) *before* trusting small differences, decide n and the stopping rule up front, pair the comparison, and correct for multiple variants.
"""
    (out / "REPORT.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
