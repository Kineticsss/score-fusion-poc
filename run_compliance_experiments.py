"""Repeated-split, leave-one-technique-out, augmentation-control, and resource experiments.

Run: python run_compliance_experiments.py --data data --seeds 42 43 44 45 46
The input labels are the current master labels and may remain provisional.
"""
import argparse
import random
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from config_e import ConfigE, RELIABILITY_FEATURES
from poc import obfuscate as ob
from poc import pipeline as pl

CONFIGS = ("A", "B", "C", "C_size", "D", "Dprime", "E")


def make_grouped_split(pool, seed):
    """Create a deterministic 5/1/1-fold group split stratified by source and class."""
    groups = pool["group_id"].astype(str).to_numpy()
    class_column = "provisional_class" if "provisional_class" in pool else "y"
    strata = (pool["source"].astype(str) + "|" + pool[class_column].astype(str)).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    fold = np.full(len(pool), -1, dtype=int)
    for fold_id, (_, held_out) in enumerate(splitter.split(pool, strata, groups)):
        fold[held_out] = fold_id
    if (fold < 0).any():
        raise ValueError("grouped split did not assign every message")

    split = pool.copy()
    split["split"] = np.where(fold == 0, "test", np.where(fold == 1, "validation", "train"))
    sets = {name: set(split.loc[split["split"] == name, "group_id"])
            for name in ("train", "validation", "test")}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if sets[left] & sets[right]:
            raise ValueError(f"group leakage between {left} and {right}")
    return tuple(split[split["split"] == name] for name in ("train", "validation", "test"))


def generate_variants(frame, techniques, seed, reset_each_technique=False):
    """Return changed variants with the base group, omitting a held-out technique when requested."""
    variants = []
    rng = None if reset_each_technique else random.Random(seed)
    for technique in techniques:
        if reset_each_technique:
            rng = random.Random(seed)
        for row in frame.itertuples(index=False):
            variant = ob.apply(technique, row.text, rng)
            if variant != row.text:
                variants.append((row.text, variant, technique, row.group_id))
    return variants


def size_matched_control_texts(scam_texts, target_size, seed):
    """Sample original scam texts with replacement to match the augmented example count."""
    if target_size < 0:
        raise ValueError("target_size must be non-negative")
    scam_texts = list(scam_texts)
    if target_size and not scam_texts:
        raise ValueError("cannot create a size-matched control without training scam texts")
    rng = random.Random(seed)
    return [rng.choice(scam_texts) for _ in range(target_size)]


def measure_phase(name, seed, mode, action, resource_rows):
    process = psutil.Process()
    baseline_rss = process.memory_info().rss
    peak_rss = [baseline_rss]
    stop = threading.Event()

    def sample_rss():
        while not stop.wait(0.02):
            peak_rss[0] = max(peak_rss[0], process.memory_info().rss)

    sampler = threading.Thread(target=sample_rss, daemon=True)
    sampler.start()
    started = time.perf_counter()
    try:
        return action()
    finally:
        elapsed = time.perf_counter() - started
        stop.set()
        sampler.join()
        peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
        resource_rows.append(dict(
            seed=seed, mode=mode, phase=name, seconds=elapsed,
            rss_before_mb=baseline_rss / (1024 ** 2),
            peak_rss_mb=peak_rss[0] / (1024 ** 2),
            peak_rss_delta_mb=max(0, peak_rss[0] - baseline_rss) / (1024 ** 2),
        ))


def classification_metrics(y, prediction, scores, promotion_mask=None):
    y = np.asarray(y)
    prediction = np.asarray(prediction)
    scores = np.asarray(scores)
    scam, non_scam = y == 1, y == -1
    promotion = (np.zeros(len(y), dtype=bool) if promotion_mask is None
                 else np.asarray(promotion_mask, dtype=bool))
    if len(promotion) != len(y):
        raise ValueError("promotion_mask length must match y")
    if np.any(promotion & scam):
        raise ValueError("promotional messages must be labeled non-scam")
    legitimate = non_scam & ~promotion
    tp = int(np.sum(scam & (prediction == 1)))
    fn = int(np.sum(scam & (prediction == 0)))
    fp = int(np.sum(non_scam & (prediction == 1)))
    tn = int(np.sum(non_scam & (prediction == 0)))
    fp_legitimate = int(np.sum(legitimate & (prediction == 1)))
    tn_legitimate = int(np.sum(legitimate & (prediction == 0)))
    fp_promotion = int(np.sum(promotion & (prediction == 1)))
    tn_promotion = int(np.sum(promotion & (prediction == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    auc = roc_auc_score(y, scores) if len(np.unique(y)) == 2 else np.nan
    dr_ci = wilson_interval(tp, tp + fn)
    fpr_ci = wilson_interval(fp, fp + tn)
    fpr_legitimate_ci = wilson_interval(fp_legitimate, fp_legitimate + tn_legitimate)
    fpr_promotion_ci = wilson_interval(fp_promotion, fp_promotion + tn_promotion)
    return dict(n_scam=tp + fn, n_non_scam=fp + tn,
                n_legit=int(legitimate.sum()), n_promotion=int(promotion.sum()), DR=recall,
                FPR=fp / max(fp + tn, 1), precision=precision,
                DR_ci_low=dr_ci[0], DR_ci_high=dr_ci[1],
                FPR_ci_low=fpr_ci[0], FPR_ci_high=fpr_ci[1],
                FPR_legitimate=fp_legitimate / (fp_legitimate + tn_legitimate)
                if fp_legitimate + tn_legitimate else np.nan,
                FPR_legitimate_ci_low=fpr_legitimate_ci[0],
                FPR_legitimate_ci_high=fpr_legitimate_ci[1],
                FPR_promotion=fp_promotion / (fp_promotion + tn_promotion)
                if fp_promotion + tn_promotion else np.nan,
                FPR_promotion_ci_low=fpr_promotion_ci[0],
                FPR_promotion_ci_high=fpr_promotion_ci[1],
                F1=2 * precision * recall / max(precision + recall, 1e-12), AUC=auc)


def wilson_interval(successes, total, z=1.959963984540054):
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (np.nan, np.nan)
    proportion = successes / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    margin = z * np.sqrt(
        proportion * (1 - proportion) / total + z**2 / (4 * total**2)
    ) / denominator
    return (max(0.0, center - margin), min(1.0, center + margin))


def add_saved_metric_intervals(frame):
    """Add Wilson intervals to saved metric tables without rerunning model fits."""
    result = frame.copy()
    metrics = [("DR", "n_scam"),
               ("FPR", "n_non_scam" if "n_non_scam" in result else "n_legit")]
    metrics.extend((metric, count) for metric, count in (
        ("FPR_legitimate", "n_legit"), ("FPR_promotion", "n_promotion"))
                   if metric in result and count in result)
    for metric, count_column in metrics:
        intervals = []
        for value, total in zip(result[metric], result[count_column]):
            if pd.isna(value) or pd.isna(total) or int(total) <= 0:
                intervals.append((np.nan, np.nan))
            else:
                intervals.append(wilson_interval(round(value * total), int(total)))
        result[f"{metric}_ci_low"] = [interval[0] for interval in intervals]
        result[f"{metric}_ci_high"] = [interval[1] for interval in intervals]
    return result


def add_matched_metric_intervals(frame):
    """Add Wilson intervals for the matched clean and obfuscated detection rates."""
    result = frame.copy()
    for metric in ("DR_clean", "DR_obf"):
        intervals = [
            wilson_interval(round(value * total), int(total))
            for value, total in zip(result[metric], result["n"])
        ]
        result[f"{metric}_ci_low"] = [interval[0] for interval in intervals]
        result[f"{metric}_ci_high"] = [interval[1] for interval in intervals]
    return result


def mcnemar_p(b, c):
    """McNemar p-value; exact below 25 discordances, corrected chi-square otherwise."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(
        math_comb(n, i) for i in range(min(b, c) + 1)
    ) / (2 ** n)) if n < 25 else float(chi2.sf((abs(b - c) - 1) ** 2 / n, 1))


def math_comb(n, k):
    from math import comb
    return comb(n, k)


def run_one(data_path, seed, loo_technique=None):
    mode = "full" if loo_technique is None else f"loo-{loo_technique}"
    resources, clean_rows, group_rows, matched_rows, test_rows = [], [], [], [], []
    started = time.perf_counter()
    master = pd.read_csv(Path(data_path) / "master_dataset.csv", keep_default_na=False)
    for column in ("natural_obf",):
        master[column] = master[column].astype(str).str.strip().str.lower().isin(("true", "1", "yes"))
    pool = master[
        (master["status"] == "retained")
        & master["provisional_class"].isin(
            ("scam_candidate", "legit_candidate", "promotion_candidate"))
    ].copy()
    pool["y"] = np.where(pool["provisional_class"] == "scam_candidate", 1, -1)
    train, validation, test = make_grouped_split(pool, seed)
    techniques = [t for t in ob.TECHNIQUES if t != loo_technique]

    augmentation = generate_variants(train[train["y"] == 1], techniques, 43)
    augmented_texts = list(train["text"]) + [row[1] for row in augmentation]
    augmented_y = np.r_[train["y"].to_numpy(), np.ones(len(augmentation), dtype=int)]
    control_texts = size_matched_control_texts(
        train.loc[train["y"] == 1, "text"], len(augmentation), seed + 1000)
    control_train_texts = list(train["text"]) + control_texts
    control_train_y = np.r_[train["y"].to_numpy(), np.ones(len(control_texts), dtype=int)]

    fitted = {}
    configs = {}
    for name, kind, texts, labels in (
        ("A", "A", train["text"], train["y"]),
        ("B", "B", train["text"], train["y"]),
        ("C", "C", augmented_texts, augmented_y),
    ):
        fitted[name], configs[name], _ = measure_phase(
            f"fit_{name}", seed, mode,
            lambda kind=kind, texts=texts, labels=labels:
                pl.tune_and_fit(kind, texts, labels, validation["text"], validation["y"]),
            resources,
        )
    fitted["C_size"] = measure_phase(
        "fit_C_size", seed, mode,
        lambda: pl.make_pipe("C", configs["C"][1], configs["C"][2], configs["C"][0]).fit(
            control_train_texts, control_train_y),
        resources,
    )
    configs["C_size"] = configs["C"]

    s_a = fitted["A"].decision_function(validation["text"])
    legitimate = validation["y"].to_numpy() == -1
    fpr_star = float((s_a[legitimate] > 0).mean())
    fitted["D"], (_, _, tau_d) = measure_phase(
        "fit_D", seed, mode,
        lambda: pl.fit_fusion(fitted["A"], fitted["C"], validation["text"],
                              validation["y"], fpr_star),
        resources,
    )
    val_scam = validation[
        (validation["y"] == 1) & ~validation["natural_obf"]
    ]
    validation_variants = generate_variants(
        val_scam, techniques, 44, reset_each_technique=True)
    val_variant_texts = [row[1] for row in validation_variants]
    val_variant_groups = [row[3] for row in validation_variants]
    E = measure_phase(
        "fit_E", seed, mode,
        lambda: ConfigE(fitted["A"], fitted["C"], use=RELIABILITY_FEATURES).fit(
            validation["text"], (validation["y"].to_numpy() == 1).astype(int),
            validation["group_id"], val_variant_texts, val_variant_groups,
            fpr_star=fpr_star),
        resources,
    )
    thresholds = {
        "A": 0.0, "B": pl.calibrate_threshold(
            fitted["B"].decision_function(validation.loc[legitimate, "text"]), fpr_star),
        "C": pl.calibrate_threshold(
            fitted["C"].decision_function(validation.loc[legitimate, "text"]), fpr_star),
        "C_size": pl.calibrate_threshold(
            fitted["C_size"].decision_function(validation.loc[legitimate, "text"]), fpr_star),
        "D": tau_d, "Dprime": E.tau_dprime, "E": E.tau,
    }

    def score(name, texts):
        texts = list(texts)
        if name in fitted:
            return fitted[name].decision_function(texts)
        if name == "Dprime":
            z_a, z_c = E.z(texts)
            return E.alpha_dprime * z_a + (1 - E.alpha_dprime) * z_c
        return E.score(texts)["s_E"]

    def predict(name, texts):
        return (score(name, texts) > thresholds[name]).astype(int)

    for name in CONFIGS:
        clean_scores = measure_phase(
            f"score_clean_{name}", seed, mode,
            lambda name=name: score(name, test["text"]), resources)
        prediction = (clean_scores > thresholds[name]).astype(int)
        promo_mask = test["provisional_class"].eq("promotion_candidate").to_numpy()
        clean_rows.append(dict(seed=seed, mode=mode, config=name,
                               **classification_metrics(test["y"], prediction, clean_scores, promo_mask)))
        for language, subset in test.groupby("language_lexicon"):
            group_scores = score(name, subset["text"])
            group_rows.append(dict(seed=seed, mode=mode, language=language, config=name,
                                   **classification_metrics(
                                       subset["y"], predict(name, subset["text"]), group_scores,
                                       subset["provisional_class"].eq("promotion_candidate").to_numpy())))

    test_scams = test[(test["y"] == 1) & ~test["natural_obf"]]
    test_techniques = [loo_technique] if loo_technique else list(ob.TECHNIQUES)
    for technique in test_techniques:
        variants = generate_variants(test_scams, [technique], 42, reset_each_technique=True)
        originals = [row[0] for row in variants]
        changed = [row[1] for row in variants]
        if len(originals) != len(changed):
            raise ValueError(f"matched test pairing failed for technique {technique}")
        n = len(changed)
        for name in CONFIGS:
            pred_clean = predict(name, originals)
            pred_obfuscated = predict(name, changed)
            matched_rows.append(dict(
                seed=seed, mode=mode, technique=technique, n=n, config=name,
                DR_clean=float(pred_clean.mean()) if n else np.nan,
                DR_obf=float(pred_obfuscated.mean()) if n else np.nan,
                robustness_drop=float(pred_clean.mean() - pred_obfuscated.mean()) if n else np.nan,
            ))
        for left, right, family in (
            ("E", "Dprime", "primary_full" if loo_technique is None else "primary_loo"),
            ("E", "C_size", "secondary"),
            ("E", "D", "secondary"),
            ("C", "C_size", "secondary"),
        ):
            p_left, p_right = predict(left, changed), predict(right, changed)
            b = int(np.sum((p_left == 1) & (p_right == 0)))
            c = int(np.sum((p_left == 0) & (p_right == 1)))
            test_rows.append(dict(
                seed=seed, mode=mode, technique=technique, family=family,
                comparison=f"{left} vs {right}", n=n, b_only_first=b, c_only_second=c,
                risk_difference=(b - c) / max(n, 1), p=mcnemar_p(b, c),
            ))

    return {
        "runs": [dict(seed=seed, mode=mode, loo_technique=loo_technique or "",
                      n_train=len(train), n_validation=len(validation), n_test=len(test),
                      n_train_promotion=int(train.provisional_class.eq("promotion_candidate").sum()),
                      n_validation_promotion=int(validation.provisional_class.eq("promotion_candidate").sum()),
                      n_test_promotion=int(test.provisional_class.eq("promotion_candidate").sum()),
                      n_train_groups=train["group_id"].nunique(),
                      n_augmentation_variants=len(augmentation),
                      n_size_control_duplicates=len(control_texts),
                      n_validation_variants=len(validation_variants),
                      fpr_target=fpr_star, alpha_dprime=E.alpha_dprime,
                      selected_lambda=E.lam, elapsed_seconds=time.perf_counter() - started)],
        "clean": clean_rows,
        "groups": group_rows,
        "matched": matched_rows,
        "tests": test_rows,
        "resources": resources,
    }


def write_report(out_dir, seeds, loo_techniques, tables):
    out_dir = Path(out_dir)
    metrics = tables["clean"]
    full = metrics[metrics["mode"] == "full"]
    summary = full.groupby("config")[["DR", "FPR", "FPR_legitimate", "FPR_promotion", "F1", "AUC"]].agg(["mean", "std"])
    promotion_summary = full.groupby("config").agg(
        n_promotion=("n_promotion", "mean"),
        FPR_promotion_mean=("FPR_promotion", "mean"),
        FPR_promotion_std=("FPR_promotion", "std"),
    )
    run_summary = tables["runs"]
    mean_train_promotions = run_summary.loc[run_summary["mode"] == "full", "n_train_promotion"].mean()
    lines = [
        "# Repeated-split and robustness experiments",
        "",
        "These are preliminary estimates. Source/rule-derived labels remain provisional. Agreed nondeceptive-promotion labels are included as non-scam examples, while their subtype and false-positive rates are reported separately.",
        f"Mean promotion examples in full-split training sets: {mean_train_promotions:.1f}.",
        "",
        f"- Full-experiment split seeds: {', '.join(map(str, seeds))}",
        f"- Leave-one-technique-out experiments: {', '.join(loo_techniques) if loo_techniques else 'not run'}",
        "- Grouped 7-fold assignment creates train/validation/test partitions at approximately 5/1/1 folds and audits that group IDs do not cross partitions.",
        "- Some source-by-class strata contain fewer than seven groups, so stratification is approximate; group-disjointness is preserved, and sparse subgroup estimates remain exploratory.",
        "- The size-matched control adds exactly as many sampled duplicate training scam texts as Configuration C adds synthetic variants.",
        "- The control uses Configuration C's selected vectorizer and SVM hyperparameters so the training-data content/augmentation is the paired difference.",
        "- McNemar comparisons use paired predictions on the same obfuscated test messages; the exact binomial p-value is used below 25 discordances and the continuity-corrected chi-square approximation otherwise. Holm correction is applied within each pre-specified family.",
        "- Runtime is wall-clock seconds. Peak RSS is sampled every 20 ms with psutil; RSS deltas are phase-local and approximate.",
        "- Linear SVM training scales approximately with sparse feature nonzeros and optimization iterations; prediction scales with nonzeros in each example. Configuration E adds feature extraction and a constant-width logistic gate.",
        "",
        "## Clean-test Wilson intervals (split seed 42)",
        "",
        full[full["seed"] == 42][[
            "config", "n_scam", "DR", "DR_ci_low", "DR_ci_high",
            "n_non_scam", "FPR", "FPR_ci_low", "FPR_ci_high",
            "n_promotion", "FPR_promotion", "FPR_promotion_ci_low", "FPR_promotion_ci_high",
        ]].round(4).to_markdown(index=False),
        "",
        "## Per-language false-positive rates (split seed 42)",
        "",
        tables["groups"][
            (tables["groups"]["seed"] == 42)
            & (tables["groups"]["mode"] == "full")
            & (tables["groups"]["n_non_scam"] >= 30)
        ][[
            "language", "config", "n_non_scam", "FPR", "FPR_ci_low", "FPR_ci_high",
        ]].round(4).to_markdown(index=False),
        "",
        "Language-specific FPR cells with fewer than 30 non-scam test messages are exploratory and are not listed above.",
        "",
        "## Promotion-specific false-positive rates across full splits",
        "",
        promotion_summary.round(3).to_markdown(),
        "",
        "Promotion subgroup rates are descriptive. Cells with fewer than 30 promotional test messages should be treated as exploratory.",
        "",
        "## Language-level promotion false-positive rates (split seed 42)",
        "",
        tables["groups"][
            (tables["groups"]["seed"] == 42)
            & (tables["groups"]["mode"] == "full")
            & (tables["groups"]["n_promotion"] >= 1)
        ][[
            "language", "config", "n_promotion", "FPR_promotion",
            "FPR_promotion_ci_low", "FPR_promotion_ci_high",
        ]].round(4).to_markdown(index=False),
        "",
        "## Clean test metrics across full splits",
        "",
        summary.round(4).to_markdown(),
        "",
        "## Resource measurements",
        "",
        tables["resources"].groupby("phase")[["seconds", "peak_rss_delta_mb"]].agg(["mean", "max"]).round(3).to_markdown(),
        "",
        "## Primary E vs D' McNemar tests",
        "",
        tables["tests"][tables["tests"]["family"].str.startswith("primary")].to_markdown(index=False),
        "",
        "## Leave-one-technique-out summary",
        "",
        tables["matched"][tables["matched"]["mode"].str.startswith("loo-")].to_markdown(index=False),
        "",
        "Interpret differences cautiously: this master still contains provisional labels, and repeated splits of the same source pool are not independent external validations.",
    ]
    (out_dir / "compliance_experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/compliance_experiments")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--loo-seed", type=int, default=42)
    parser.add_argument("--loo-techniques", nargs="+", choices=ob.TECHNIQUES, default=ob.TECHNIQUES)
    parser.add_argument("--skip-loo", action="store_true")
    parser.add_argument("--summarize-existing", action="store_true",
                        help="add Wilson intervals and refresh the report from saved CSV results")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.summarize_existing:
        tables = {
            name: pd.read_csv(out_dir / f"{name}.csv")
            for name in ("runs", "clean", "groups", "matched", "tests", "resources")
        }
        tables["clean"] = add_saved_metric_intervals(tables["clean"])
        tables["groups"] = add_saved_metric_intervals(tables["groups"])
        tables["matched"] = add_matched_metric_intervals(tables["matched"])
        for name, frame in tables.items():
            frame.to_csv(out_dir / f"{name}.csv", index=False)
        write_report(out_dir, args.seeds, args.loo_techniques, tables)
        print(f"Refreshed report and intervals from saved results in {out_dir}")
        return

    results = []
    for seed in args.seeds:
        print(f"Running full experiment for split seed {seed}...")
        results.append(run_one(args.data, seed))
    if not args.skip_loo:
        for technique in args.loo_techniques:
            print(f"Running leave-one-out experiment for {technique}, split seed {args.loo_seed}...")
            results.append(run_one(args.data, args.loo_seed, technique))

    tables = {
        "runs": pd.DataFrame([row for result in results for row in result["runs"]]),
        "clean": pd.DataFrame([row for result in results for row in result["clean"]]),
        "groups": pd.DataFrame([row for result in results for row in result["groups"]]),
        "matched": pd.DataFrame([row for result in results for row in result["matched"]]),
        "tests": pd.DataFrame([row for result in results for row in result["tests"]]),
        "resources": pd.DataFrame([row for result in results for row in result["resources"]]),
    }
    if len(tables["tests"]):
        full_tests = tables["tests"][tables["tests"]["family"] == "primary_full"]
        for seed, indices in full_tests.groupby("seed").groups.items():
            tables["tests"].loc[indices, "p_holm"] = pl.holm(tables["tests"].loc[indices, "p"].to_numpy())
        loo_indices = tables["tests"].index[tables["tests"]["family"] == "primary_loo"]
        if len(loo_indices):
            tables["tests"].loc[loo_indices, "p_holm"] = pl.holm(
                tables["tests"].loc[loo_indices, "p"].to_numpy())
        secondary_indices = tables["tests"].index[tables["tests"]["family"] == "secondary"]
        secondary = tables["tests"].loc[secondary_indices]
        for _, indices in secondary.groupby(["seed", "mode"]).groups.items():
            tables["tests"].loc[indices, "p_holm"] = pl.holm(
                tables["tests"].loc[indices, "p"].to_numpy())
    for name, frame in tables.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)
    write_report(out_dir, args.seeds, [] if args.skip_loo else args.loo_techniques, tables)
    print(f"Wrote repeated-split results to {out_dir}")


if __name__ == "__main__":
    main()
