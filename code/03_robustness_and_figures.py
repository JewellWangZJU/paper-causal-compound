"""
Robustness checks and publication figures:
  1. Placebo tests (permutation inference)
  2. Sensitivity analysis (Oster bounds, Altonji-Elder-Taber)
  3. Heterogeneity by state, species, fire severity
  4. Publication figures

Produces: results/robustness/, figures/
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "analysis"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
(RESULTS / "robustness").mkdir(exist_ok=True)

MIN_FOREST_PX = 100

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
})


def load_data():
    df = pd.read_parquet(DATA / "causal_panel.parquet")
    df = df[df["forest_px"] >= MIN_FOREST_PX].copy()
    df = df.dropna(subset=["cwd", "mei_12m", "pdo_12m", "pct_vtc"])
    df["cwd_state_year_median"] = df.groupby(["state", "year"])["cwd"].transform("median")
    df["drought_treated"] = (df["cwd"] > df["cwd_state_year_median"]).astype(int)
    df["vtc_binary"] = (df["pct_vtc"] > 20).astype(int)
    df["cwd_tercile"] = df.groupby("state")["cwd"].transform(
        lambda x: pd.qcut(x, 3, labels=["low", "mid", "high"], duplicates="drop")
    )
    return df


def load_results():
    with open(RESULTS / "estimation_results.json") as f:
        return json.load(f)


# ============================================================
# ROBUSTNESS CHECK 1: Placebo / Permutation Test
# ============================================================

def placebo_test(df, n_perm=1000):
    print("\n[Robustness 1] Placebo test (permutation)")
    real_att = df.groupby("drought_treated")["pct_vtc"].mean()
    real_diff = real_att[1] - real_att[0]

    null_diffs = []
    for _ in range(n_perm):
        perm_treat = np.random.permutation(df["drought_treated"].values)
        d1 = df.loc[perm_treat == 1, "pct_vtc"].mean()
        d0 = df.loc[perm_treat == 0, "pct_vtc"].mean()
        null_diffs.append(d1 - d0)

    null_diffs = np.array(null_diffs)
    perm_pval = np.mean(np.abs(null_diffs) >= np.abs(real_diff))

    print(f"  Real difference: {real_diff:.3f}")
    print(f"  Permutation p-value: {perm_pval:.4f}")
    print(f"  Null distribution: mean={null_diffs.mean():.3f}, std={null_diffs.std():.3f}")

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(null_diffs, bins=50, density=True, alpha=0.7, color="steelblue", edgecolor="white")
    ax.axvline(real_diff, color="red", linewidth=2, label=f"Observed: {real_diff:.2f}")
    ax.axvline(-real_diff, color="red", linewidth=2, linestyle="--")
    ax.set_xlabel("Treatment effect under null")
    ax.set_ylabel("Density")
    ax.set_title("Permutation Test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "placebo_permutation.pdf")
    fig.savefig(FIGURES / "placebo_permutation.png")
    plt.close(fig)

    return {
        "real_diff": float(real_diff),
        "perm_pval": float(perm_pval),
        "null_mean": float(null_diffs.mean()),
        "null_std": float(null_diffs.std()),
    }


# ============================================================
# ROBUSTNESS CHECK 2: Sensitivity to Unobserved Confounding
# ============================================================

def oster_sensitivity(df):
    """Oster (2019) bounds for sensitivity to unobservables."""
    print("\n[Robustness 2] Oster sensitivity bounds")

    X_short = sm.add_constant(df[["log_cwd"]])
    y = df["pct_vtc"]
    model_short = sm.OLS(y, X_short).fit()
    beta_short = model_short.params["log_cwd"]
    r2_short = model_short.rsquared

    controls = ["log_cwd", "log_dist", "log_acres", "lat", "lon"]
    state_dummies = pd.get_dummies(df["state"], prefix="st", drop_first=True, dtype=float)
    X_long = sm.add_constant(pd.concat([df[controls], state_dummies], axis=1))
    model_long = sm.OLS(y, X_long).fit()
    beta_long = model_long.params["log_cwd"]
    r2_long = model_long.rsquared

    delta_values = [1.0, 1.5, 2.0, 3.0]
    r2_max_mult = [1.3, 1.5, 2.0]

    bounds = []
    for r2_mult in r2_max_mult:
        r2_max = min(r2_long * r2_mult, 1.0)
        for delta in delta_values:
            beta_star = beta_long - delta * (beta_short - beta_long) * \
                        (r2_max - r2_long) / (r2_long - r2_short + 1e-10)
            bounds.append({
                "delta": delta,
                "r2_max_mult": r2_mult,
                "r2_max": r2_max,
                "beta_star": float(beta_star),
            })

    print(f"  Short regression: beta={beta_short:.4f}, R2={r2_short:.4f}")
    print(f"  Long regression:  beta={beta_long:.4f}, R2={r2_long:.4f}")
    print(f"  Coefficient movement: {beta_long - beta_short:.4f}")
    print(f"  R2 movement: {r2_long - r2_short:.4f}")
    for b in bounds:
        if b["delta"] == 1.0:
            print(f"  Oster bound (delta={b['delta']}, R2max={b['r2_max']:.3f}): "
                  f"beta*={b['beta_star']:.4f}")

    return {
        "beta_short": float(beta_short),
        "r2_short": float(r2_short),
        "beta_long": float(beta_long),
        "r2_long": float(r2_long),
        "bounds": bounds,
    }


# ============================================================
# ROBUSTNESS CHECK 3: Heterogeneous Treatment Effects
# ============================================================

def heterogeneity_analysis(df):
    print("\n[Robustness 3] Heterogeneous treatment effects")

    results = {}

    # By state
    state_effects = {}
    for state in sorted(df["state"].unique()):
        sub = df[df["state"] == state]
        if sub["drought_treated"].sum() < 10 or (1 - sub["drought_treated"]).sum() < 10:
            continue
        treated_vtc = sub[sub["drought_treated"] == 1]["pct_vtc"]
        control_vtc = sub[sub["drought_treated"] == 0]["pct_vtc"]
        diff = treated_vtc.mean() - control_vtc.mean()
        se = np.sqrt(treated_vtc.var() / len(treated_vtc) + control_vtc.var() / len(control_vtc))
        state_effects[state] = {"diff": float(diff), "se": float(se),
                                "n": int(len(sub)), "pval": float(2 * (1 - stats.norm.cdf(abs(diff / se))))}
        print(f"  {state}: ATT={diff:.2f} (SE={se:.2f}), n={len(sub)}")

    results["by_state"] = state_effects

    # By CWD tercile
    tercile_effects = {}
    for t in ["low", "mid", "high"]:
        sub = df[df["cwd_tercile"] == t]
        if sub["drought_treated"].sum() < 10:
            continue
        treated_vtc = sub[sub["drought_treated"] == 1]["pct_vtc"]
        control_vtc = sub[sub["drought_treated"] == 0]["pct_vtc"]
        diff = treated_vtc.mean() - control_vtc.mean()
        se = np.sqrt(treated_vtc.var() / len(treated_vtc) + control_vtc.var() / len(control_vtc))
        tercile_effects[t] = {"diff": float(diff), "se": float(se), "n": int(len(sub))}
        print(f"  CWD {t}: ATT={diff:.2f} (SE={se:.2f}), n={len(sub)}")

    results["by_cwd_tercile"] = tercile_effects

    # By fire size
    df_copy = df.copy()
    df_copy["size_cat"] = pd.qcut(df_copy["acres"], 3, labels=["small", "medium", "large"])
    size_effects = {}
    for s in ["small", "medium", "large"]:
        sub = df_copy[df_copy["size_cat"] == s]
        treated_vtc = sub[sub["drought_treated"] == 1]["pct_vtc"]
        control_vtc = sub[sub["drought_treated"] == 0]["pct_vtc"]
        if len(treated_vtc) < 10 or len(control_vtc) < 10:
            continue
        diff = treated_vtc.mean() - control_vtc.mean()
        se = np.sqrt(treated_vtc.var() / len(treated_vtc) + control_vtc.var() / len(control_vtc))
        size_effects[s] = {"diff": float(diff), "se": float(se), "n": int(len(sub))}
        print(f"  Size {s}: ATT={diff:.2f} (SE={se:.2f}), n={len(sub)}")

    results["by_fire_size"] = size_effects

    # By time period
    period_effects = {}
    for period_name, mask in [("2000-2009", df["year"] <= 2009),
                               ("2010-2016", (df["year"] >= 2010) & (df["year"] <= 2016)),
                               ("2017-2023", df["year"] >= 2017)]:
        sub = df[mask]
        treated_vtc = sub[sub["drought_treated"] == 1]["pct_vtc"]
        control_vtc = sub[sub["drought_treated"] == 0]["pct_vtc"]
        if len(treated_vtc) < 10 or len(control_vtc) < 10:
            continue
        diff = treated_vtc.mean() - control_vtc.mean()
        se = np.sqrt(treated_vtc.var() / len(treated_vtc) + control_vtc.var() / len(control_vtc))
        period_effects[period_name] = {"diff": float(diff), "se": float(se), "n": int(len(sub))}
        print(f"  Period {period_name}: ATT={diff:.2f} (SE={se:.2f}), n={len(sub)}")

    results["by_period"] = period_effects

    return results


# ============================================================
# PUBLICATION FIGURES
# ============================================================

def fig1_study_design(df):
    """Figure 1: Study design overview — map + CWD distribution."""
    fig = plt.figure(figsize=(10, 8))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.3)

    # Panel A: Fire locations colored by VTC rate
    ax1 = fig.add_subplot(gs[0, :])
    sc = ax1.scatter(df["lon"], df["lat"], c=df["pct_vtc"], cmap="YlOrRd",
                     s=3, alpha=0.6, vmin=0, vmax=80)
    plt.colorbar(sc, ax=ax1, label="VTC (%)", shrink=0.8)
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.set_title("(a) Fire locations and VTC rates (n = {:,})".format(len(df)))
    ax1.set_xlim(-125, -103)
    ax1.set_ylim(31, 50)

    # Panel B: CWD distribution by treatment status
    ax2 = fig.add_subplot(gs[1, 0])
    treated = df[df["drought_treated"] == 1]
    control = df[df["drought_treated"] == 0]
    ax2.hist(control["cwd"], bins=40, alpha=0.6, label=f"Control (n={len(control)})",
             color="steelblue", density=True)
    ax2.hist(treated["cwd"], bins=40, alpha=0.6, label=f"Treated (n={len(treated)})",
             color="firebrick", density=True)
    ax2.set_xlabel("CWD (mm/yr)")
    ax2.set_ylabel("Density")
    ax2.set_title("(b) CWD distribution by treatment")
    ax2.legend()

    # Panel C: VTC rate by CWD decile
    ax3 = fig.add_subplot(gs[1, 1])
    df_copy = df.copy()
    df_copy["cwd_decile"] = pd.qcut(df_copy["cwd"], 10, labels=False, duplicates="drop")
    decile_stats = df_copy.groupby("cwd_decile").agg(
        mean_cwd=("cwd", "mean"),
        mean_vtc=("pct_vtc", "mean"),
        se_vtc=("pct_vtc", lambda x: x.std() / np.sqrt(len(x))),
    ).reset_index()
    ax3.errorbar(decile_stats["mean_cwd"], decile_stats["mean_vtc"],
                 yerr=1.96 * decile_stats["se_vtc"], fmt="o-", color="darkgreen",
                 capsize=3, markersize=5)
    ax3.set_xlabel("Mean CWD (mm/yr)")
    ax3.set_ylabel("Mean VTC (%)")
    ax3.set_title("(c) VTC rate by CWD decile")

    fig.savefig(FIGURES / "fig1_study_design.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig1_study_design.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig1_study_design")


def fig2_main_results(df, est_results):
    """Figure 2: Comparison of causal estimates across methods."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    # Panel A: Forest plot of ATT estimates
    ax = axes[0]
    estimates = [
        ("OLS\n(naive)", est_results["ols"]["beta_log_cwd"], est_results["ols"]["se_log_cwd"]),
        ("OLS\n(state+year FE)", est_results["ols"]["beta_log_cwd_fe"], est_results["ols"]["se_log_cwd_fe"]),
        ("PSM\n(ATT)", est_results["psm"]["att_pct_vtc"], est_results["psm"]["att_se"]),
        ("Doubly\nRobust", est_results["ipw_dr"]["dr_att"], est_results["ipw_dr"]["dr_se"]),
    ]

    y_pos = np.arange(len(estimates))
    for i, (name, beta, se) in enumerate(estimates):
        color = "firebrick" if abs(beta / se) > 1.96 else "gray"
        ax.errorbar(beta, i, xerr=1.96 * se, fmt="o", color=color, capsize=5, markersize=8)
        ax.text(beta + 1.96 * se + 0.5, i, f"{beta:.2f}", va="center", fontsize=8)

    ax.axvline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in estimates])
    ax.set_xlabel("Effect estimate")
    ax.set_title("(a) Treatment effect estimates")
    ax.invert_yaxis()

    # Panel B: VTC rate by ENSO phase
    ax2 = axes[1]
    phase_means = df.groupby("enso_phase").agg(
        mean_vtc=("pct_vtc", "mean"),
        se_vtc=("pct_vtc", lambda x: x.std() / np.sqrt(len(x))),
        n=("pct_vtc", "count"),
    ).reset_index()
    phase_order = ["la_nina", "neutral", "el_nino"]
    phase_labels = ["La Niña", "Neutral", "El Niño"]
    colors = ["#2166AC", "#999999", "#B2182B"]

    for i, phase in enumerate(phase_order):
        row = phase_means[phase_means["enso_phase"] == phase]
        if len(row) == 0:
            continue
        ax2.bar(i, row["mean_vtc"].values[0], yerr=1.96 * row["se_vtc"].values[0],
                color=colors[i], capsize=5, alpha=0.8, edgecolor="black", linewidth=0.5)
        ax2.text(i, row["mean_vtc"].values[0] + 1.96 * row["se_vtc"].values[0] + 0.5,
                 f'n={row["n"].values[0]}', ha="center", fontsize=8)

    ax2.set_xticks(range(len(phase_labels)))
    ax2.set_xticklabels(phase_labels)
    ax2.set_ylabel("Mean VTC (%)")
    ax2.set_title("(b) VTC rate by pre-fire ENSO phase")

    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_main_results.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig2_main_results.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig2_main_results")


def fig3_first_stage(df):
    """Figure 3: IV first stage — ENSO/PDO vs CWD."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    ax1 = axes[0]
    mei_bins = pd.qcut(df["mei_12m"], 8, duplicates="drop")
    mei_stats = df.groupby(mei_bins, observed=True).agg(
        mean_mei=("mei_12m", "mean"),
        mean_cwd=("cwd", "mean"),
        se_cwd=("cwd", lambda x: x.std() / np.sqrt(len(x))),
    )
    ax1.errorbar(mei_stats["mean_mei"], mei_stats["mean_cwd"],
                 yerr=1.96 * mei_stats["se_cwd"], fmt="o-", color="darkblue", capsize=3)
    ax1.set_xlabel("MEI (12-month pre-fire mean)")
    ax1.set_ylabel("CWD (mm/yr)")
    ax1.set_title("(a) ENSO → CWD (first stage)")

    ax2 = axes[1]
    pdo_bins = pd.qcut(df["pdo_12m"], 8, duplicates="drop")
    pdo_stats = df.groupby(pdo_bins, observed=True).agg(
        mean_pdo=("pdo_12m", "mean"),
        mean_cwd=("cwd", "mean"),
        se_cwd=("cwd", lambda x: x.std() / np.sqrt(len(x))),
    )
    ax2.errorbar(pdo_stats["mean_pdo"], pdo_stats["mean_cwd"],
                 yerr=1.96 * pdo_stats["se_cwd"], fmt="o-", color="darkred", capsize=3)
    ax2.set_xlabel("PDO (12-month pre-fire mean)")
    ax2.set_ylabel("CWD (mm/yr)")
    ax2.set_title("(b) PDO → CWD (first stage)")

    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_first_stage.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig3_first_stage.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig3_first_stage")


def fig4_heterogeneity(df, het_results):
    """Figure 4: Heterogeneous treatment effects."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))

    # By state
    ax = axes[0]
    states = sorted(het_results["by_state"].keys())
    y_pos = np.arange(len(states))
    for i, s in enumerate(states):
        d = het_results["by_state"][s]
        color = "firebrick" if abs(d["diff"] / d["se"]) > 1.96 else "gray"
        ax.errorbar(d["diff"], i, xerr=1.96 * d["se"], fmt="o", color=color,
                     capsize=3, markersize=5)
    ax.axvline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(states)
    ax.set_xlabel("ATT (pp VTC)")
    ax.set_title("(a) By state")
    ax.invert_yaxis()

    # By CWD tercile
    ax2 = axes[1]
    terciles = ["low", "mid", "high"]
    for i, t in enumerate(terciles):
        if t not in het_results["by_cwd_tercile"]:
            continue
        d = het_results["by_cwd_tercile"][t]
        color = "firebrick" if abs(d["diff"] / d["se"]) > 1.96 else "gray"
        ax2.bar(i, d["diff"], yerr=1.96 * d["se"], color=color, alpha=0.7,
                capsize=5, edgecolor="black", linewidth=0.5)
    ax2.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax2.set_xticks(range(len(terciles)))
    ax2.set_xticklabels(["Low CWD", "Mid CWD", "High CWD"])
    ax2.set_ylabel("ATT (pp VTC)")
    ax2.set_title("(b) By baseline CWD")

    # By time period
    ax3 = axes[2]
    periods = sorted(het_results["by_period"].keys())
    for i, p in enumerate(periods):
        d = het_results["by_period"][p]
        color = "firebrick" if abs(d["diff"] / d["se"]) > 1.96 else "gray"
        ax3.bar(i, d["diff"], yerr=1.96 * d["se"], color=color, alpha=0.7,
                capsize=5, edgecolor="black", linewidth=0.5)
    ax3.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax3.set_xticks(range(len(periods)))
    ax3.set_xticklabels(periods, rotation=15)
    ax3.set_ylabel("ATT (pp VTC)")
    ax3.set_title("(c) By time period")

    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_heterogeneity.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig4_heterogeneity.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig4_heterogeneity")


def fig5_did_event_study(df, did_results):
    """Figure 5: Event-study plot from DiD cohort effects."""
    fig, ax = plt.subplots(figsize=(8, 4.5))

    cohorts = did_results["cohort_effects"]
    years = [c["year"] for c in cohorts]
    diffs = [c["diff"] for c in cohorts]
    ses = [c["se"] for c in cohorts]

    ax.errorbar(years, diffs, yerr=[1.96 * s for s in ses], fmt="o-",
                color="darkgreen", capsize=3, markersize=5)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.axvline(2010, color="gray", linewidth=1, linestyle=":", label="Period split (2010)")
    ax.set_xlabel("Fire year")
    ax.set_ylabel("VTC difference (high CWD − low CWD region, pp)")
    ax.set_title("Event study: VTC gap between high- and low-CWD regions over time")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_event_study.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig5_event_study.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig5_event_study")


def generate_tables(df, est_results, het_results, robustness_results):
    """Generate LaTeX-ready summary tables."""

    # Table 1: Summary statistics
    stats_rows = []
    for var, label in [("pct_vtc", "VTC rate (\\%)"),
                       ("cwd", "CWD (mm/yr)"),
                       ("dist_m", "Distance to seed source (m)"),
                       ("acres", "Fire size (acres)"),
                       ("mei_12m", "MEI (12-month pre-fire)"),
                       ("pdo_12m", "PDO (12-month pre-fire)")]:
        s = df[var]
        stats_rows.append(f"  {label} & {s.mean():.1f} & {s.std():.1f} & "
                          f"{s.min():.1f} & {s.median():.1f} & {s.max():.1f} \\\\")

    table1 = "\\begin{table}[ht]\n\\centering\n\\caption{Summary Statistics}\n"
    table1 += "\\label{tab:summary}\n"
    table1 += "\\begin{tabular}{lccccc}\n\\hline\n"
    table1 += "  Variable & Mean & SD & Min & Median & Max \\\\\n\\hline\n"
    table1 += "\n".join(stats_rows)
    table1 += "\n\\hline\n\\end{tabular}\n"
    table1 += f"\\\\\\footnotesize{{N = {len(df):,} fires}}\n"
    table1 += "\\end{table}\n"

    with open(RESULTS / "tables" / "table1_summary.tex", "w") as f:
        f.write(table1)

    # Table 2: Main estimation results
    table2 = "\\begin{table}[ht]\n\\centering\n\\caption{Causal Estimates of Drought Effect on VTC}\n"
    table2 += "\\label{tab:main_results}\n"
    table2 += "\\begin{tabular}{lcccc}\n\\hline\n"
    table2 += "  Method & Estimate & SE & p-value & N \\\\\n\\hline\n"

    rows = [
        ("OLS (naive)", est_results["ols"]["beta_log_cwd"],
         est_results["ols"]["se_log_cwd"], est_results["ols"]["p_log_cwd"],
         est_results["ols"]["n"]),
        ("OLS (state+year FE)", est_results["ols"]["beta_log_cwd_fe"],
         est_results["ols"]["se_log_cwd_fe"], est_results["ols"]["p_log_cwd_fe"],
         est_results["ols"]["n"]),
        ("PSM (ATT, pp)", est_results["psm"]["att_pct_vtc"],
         est_results["psm"]["att_se"], est_results["psm"]["att_pval"],
         est_results["psm"]["n_treated"] + est_results["psm"]["n_control"]),
        ("Doubly Robust (pp)", est_results["ipw_dr"]["dr_att"],
         est_results["ipw_dr"]["dr_se"], est_results["ipw_dr"]["dr_pval"],
         est_results["ols"]["n"]),
        ("IV Spec A (no yr FE)", est_results["iv_2sls"]["spec_a_beta"],
         est_results["iv_2sls"]["spec_a_se"], est_results["iv_2sls"]["spec_a_pval"],
         est_results["iv_2sls"]["n"]),
        ("IV Spec B (yr FE)", est_results["iv_2sls"]["spec_b_beta"],
         est_results["iv_2sls"]["spec_b_se"], est_results["iv_2sls"]["spec_b_pval"],
         est_results["iv_2sls"]["n"]),
    ]

    for name, est, se, pval, n in rows:
        stars = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
        table2 += f"  {name} & {est:.3f}{stars} & ({se:.3f}) & {pval:.4f} & {n:,} \\\\\n"

    table2 += "\\hline\n\\end{tabular}\n"
    table2 += "\\\\\\footnotesize{$^{***}p<0.001$, $^{**}p<0.01$, $^{*}p<0.05$. "
    table2 += "Robust standard errors in parentheses.}\n"
    table2 += "\\end{table}\n"

    with open(RESULTS / "tables" / "table2_main_results.tex", "w") as f:
        f.write(table2)

    print("  Generated LaTeX tables")


def main():
    print("=" * 60)
    print("PHASE 3: ROBUSTNESS CHECKS & FIGURES")
    print("=" * 60)

    df = load_data()
    est_results = load_results()

    print(f"\nSample: {len(df)} fires")

    rob_results = {}
    rob_results["placebo"] = placebo_test(df)
    rob_results["oster"] = oster_sensitivity(df)
    het_results = heterogeneity_analysis(df)
    rob_results["heterogeneity"] = het_results

    with open(RESULTS / "robustness" / "robustness_results.json", "w") as f:
        json.dump(rob_results, f, indent=2, default=str)

    print("\nGenerating publication figures...")
    fig1_study_design(df)
    fig2_main_results(df, est_results)
    fig3_first_stage(df)
    fig4_heterogeneity(df, het_results)
    fig5_did_event_study(df, est_results.get("did", {}))

    print("\nGenerating tables...")
    generate_tables(df, est_results, het_results, rob_results)

    print("\nDone! All outputs in results/ and figures/")


if __name__ == "__main__":
    main()
