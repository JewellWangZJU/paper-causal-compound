"""
Causal estimation pipeline:
  1. OLS baseline
  2. Propensity score matching (Nearest-neighbor)
  3. Inverse probability weighting (IPW / Doubly-robust)
  4. Instrumental Variables (2SLS) with ENSO/PDO
  5. State-year fixed effects
  6. Staggered DiD

Produces: results/estimation_results.json, results/tables/
"""

import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "analysis"
RESULTS = PROJECT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
(RESULTS / "tables").mkdir(exist_ok=True)

MIN_FOREST_PX = 100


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

    print(f"Analysis sample: {len(df)} fires (forest_px >= {MIN_FOREST_PX})")
    print(f"Treatment rate: {df['drought_treated'].mean():.3f}")
    return df


def ols_baseline(df):
    """Naive OLS: VTC% ~ CWD + controls."""
    print("\n" + "=" * 60)
    print("1. OLS BASELINE")
    print("=" * 60)

    X = df[["log_cwd", "log_dist", "log_acres"]].copy()
    X = sm.add_constant(X)
    y = df["pct_vtc"]

    model = sm.OLS(y, X).fit(cov_type="HC1")
    print(model.summary2().tables[1])

    results = {
        "beta_log_cwd": float(model.params["log_cwd"]),
        "se_log_cwd": float(model.bse["log_cwd"]),
        "p_log_cwd": float(model.pvalues["log_cwd"]),
        "r2": float(model.rsquared),
        "n": int(model.nobs),
    }

    X2 = df[["log_cwd", "log_dist", "log_acres"]].copy()
    for s in df["state"].unique():
        X2[f"state_{s}"] = (df["state"] == s).astype(int)
    for y_val in sorted(df["year"].unique()):
        X2[f"year_{y_val}"] = (df["year"] == y_val).astype(int)
    X2 = X2.drop(columns=[f"state_{df.state.mode()[0]}", f"year_{df.year.mode()[0]}"])
    X2 = sm.add_constant(X2)
    model_fe = sm.OLS(y, X2).fit(cov_type="HC1")
    print(f"\nWith state+year FE: beta_log_cwd = {model_fe.params['log_cwd']:.4f} "
          f"(SE={model_fe.bse['log_cwd']:.4f}), R2={model_fe.rsquared:.4f}")

    results["beta_log_cwd_fe"] = float(model_fe.params["log_cwd"])
    results["se_log_cwd_fe"] = float(model_fe.bse["log_cwd"])
    results["p_log_cwd_fe"] = float(model_fe.pvalues["log_cwd"])
    results["r2_fe"] = float(model_fe.rsquared)

    return results


def propensity_score_matching(df):
    """Nearest-neighbor matching on propensity score."""
    print("\n" + "=" * 60)
    print("2. PROPENSITY SCORE MATCHING")
    print("=" * 60)

    covariates = ["log_dist", "log_acres", "lat", "lon", "forest_px"]
    for s in df["state"].unique():
        df[f"_ps_state_{s}"] = (df["state"] == s).astype(int)
        covariates.append(f"_ps_state_{s}")

    X = df[covariates].values
    T = df["drought_treated"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    ps_model = LogisticRegression(max_iter=1000, C=1.0)
    ps_model.fit(X_scaled, T)
    ps = ps_model.predict_proba(X_scaled)[:, 1]
    df = df.copy()
    df["pscore"] = ps

    print(f"Propensity score: mean={ps.mean():.3f}, std={ps.std():.3f}")
    print(f"Overlap: treated [{ps[T == 1].min():.3f}, {ps[T == 1].max():.3f}], "
          f"control [{ps[T == 0].min():.3f}, {ps[T == 0].max():.3f}]")

    treated_idx = np.where(T == 1)[0]
    control_idx = np.where(T == 0)[0]

    nn = NearestNeighbors(n_neighbors=3, metric="euclidean")
    nn.fit(ps[control_idx].reshape(-1, 1))
    distances, indices = nn.kneighbors(ps[treated_idx].reshape(-1, 1))

    matched_control_idx = control_idx[indices[:, 0]]

    y_treated = df.iloc[treated_idx]["pct_vtc"].values
    y_control = df.iloc[matched_control_idx]["pct_vtc"].values

    att = np.mean(y_treated - y_control)
    att_se = np.std(y_treated - y_control) / np.sqrt(len(y_treated))

    print(f"\nATT (matched): {att:.3f} (SE={att_se:.3f})")
    print(f"  Treated mean VTC%: {y_treated.mean():.2f}")
    print(f"  Control mean VTC%: {y_control.mean():.2f}")
    print(f"  p-value: {2 * (1 - stats.norm.cdf(abs(att / att_se))):.4f}")

    y_treated_bin = df.iloc[treated_idx]["vtc_binary"].values
    y_control_bin = df.iloc[matched_control_idx]["vtc_binary"].values
    att_bin = np.mean(y_treated_bin - y_control_bin)
    att_bin_se = np.std(y_treated_bin - y_control_bin) / np.sqrt(len(y_treated_bin))

    for col in [c for c in df.columns if c.startswith("_ps_state_")]:
        df.drop(columns=[col], inplace=True)

    return {
        "att_pct_vtc": float(att),
        "att_se": float(att_se),
        "att_pval": float(2 * (1 - stats.norm.cdf(abs(att / att_se)))),
        "att_binary": float(att_bin),
        "att_binary_se": float(att_bin_se),
        "n_treated": int(len(treated_idx)),
        "n_control": int(len(control_idx)),
        "mean_distance": float(distances[:, 0].mean()),
    }


def ipw_doubly_robust(df):
    """Inverse probability weighting and doubly-robust estimator."""
    print("\n" + "=" * 60)
    print("3. IPW / DOUBLY-ROBUST ESTIMATOR")
    print("=" * 60)

    covariates = ["log_dist", "log_acres", "lat", "lon"]
    X = df[covariates].values
    T = df["drought_treated"].values
    Y = df["pct_vtc"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    ps_model = LogisticRegression(max_iter=1000, C=1.0)
    ps_model.fit(X_scaled, T)
    ps = ps_model.predict_proba(X_scaled)[:, 1]

    ps = np.clip(ps, 0.05, 0.95)

    weights_treated = T / ps
    weights_control = (1 - T) / (1 - ps)

    ipw_att = np.mean(weights_treated * Y) / np.mean(weights_treated) - \
              np.mean(weights_control * Y) / np.mean(weights_control)

    X_with_const = sm.add_constant(np.column_stack([X_scaled]))
    mu1_model = sm.OLS(Y[T == 1], X_with_const[T == 1]).fit()
    mu0_model = sm.OLS(Y[T == 0], X_with_const[T == 0]).fit()

    mu1_hat = mu1_model.predict(X_with_const)
    mu0_hat = mu0_model.predict(X_with_const)

    dr_scores = (T * (Y - mu1_hat) / ps - (1 - T) * (Y - mu0_hat) / (1 - ps) +
                 mu1_hat - mu0_hat)
    dr_att = np.mean(dr_scores)
    dr_se = np.std(dr_scores) / np.sqrt(len(dr_scores))

    print(f"IPW ATT: {ipw_att:.3f}")
    print(f"Doubly-robust ATT: {dr_att:.3f} (SE={dr_se:.3f})")
    print(f"  p-value: {2 * (1 - stats.norm.cdf(abs(dr_att / dr_se))):.4f}")

    return {
        "ipw_att": float(ipw_att),
        "dr_att": float(dr_att),
        "dr_se": float(dr_se),
        "dr_pval": float(2 * (1 - stats.norm.cdf(abs(dr_att / dr_se)))),
    }


def iv_2sls(df):
    """Instrumental variables: ENSO×geography → CWD → VTC.

    Key insight: ENSO/PDO are year-level, so they're collinear with year FE.
    But ENSO affects different regions differently (El Niño wets the Southwest,
    dries the PNW). We interact ENSO/PDO with latitude to create instruments
    that vary at the region×year level, enabling year FE.

    Spec A (no year FE): raw MEI/PDO as instruments
    Spec B (with year FE): MEI×lat, PDO×lat, MEI×lon, PDO×lon as instruments
    """
    print("\n" + "=" * 60)
    print("4. INSTRUMENTAL VARIABLES (2SLS)")
    print("=" * 60)

    from linearmodels.iv import IV2SLS

    controls = ["log_dist", "log_acres", "lat", "lon"]

    state_dummies = pd.get_dummies(df["state"], prefix="st", drop_first=True, dtype=float)
    year_dummies = pd.get_dummies(df["year"], prefix="yr", drop_first=True, dtype=float)

    # --- Spec A: No year FE, raw ENSO/PDO instruments ---
    print("\n--- Spec A: Raw ENSO/PDO instruments (no year FE) ---")
    exog_a = pd.concat([df[controls], state_dummies], axis=1)
    exog_a = sm.add_constant(exog_a)
    instr_a = df[["mei_12m", "pdo_12m"]]

    iv_a = IV2SLS(
        dependent=df["pct_vtc"].values,
        exog=exog_a,
        endog=df[["log_cwd"]],
        instruments=instr_a
    ).fit(cov_type="robust")

    print(f"  beta_log_cwd = {iv_a.params['log_cwd']:.4f} "
          f"(SE={iv_a.std_errors['log_cwd']:.4f}, p={iv_a.pvalues['log_cwd']:.4f})")

    fs_a = sm.OLS(
        df["log_cwd"],
        sm.add_constant(pd.concat([instr_a, df[controls], state_dummies], axis=1))
    ).fit()
    mei_idx = list(fs_a.params.index).index("mei_12m")
    pdo_idx = list(fs_a.params.index).index("pdo_12m")
    r_matrix = np.zeros((2, len(fs_a.params)))
    r_matrix[0, mei_idx] = 1
    r_matrix[1, pdo_idx] = 1
    f_stat_a = float(fs_a.f_test(r_matrix).fvalue)
    print(f"  First-stage F: {f_stat_a:.2f}")
    print(f"  MEI coef: {fs_a.params['mei_12m']:.4f} (p={fs_a.pvalues['mei_12m']:.4f})")
    print(f"  PDO coef: {fs_a.params['pdo_12m']:.4f} (p={fs_a.pvalues['pdo_12m']:.4f})")

    # --- Spec B: Year FE, ENSO×geography interaction instruments ---
    print("\n--- Spec B: ENSO×geography instruments (with year FE) ---")
    df_iv = df.copy()
    lat_centered = df_iv["lat"] - df_iv["lat"].mean()
    lon_centered = df_iv["lon"] - df_iv["lon"].mean()
    df_iv["mei_x_lat"] = df_iv["mei_12m"] * lat_centered
    df_iv["mei_x_lon"] = df_iv["mei_12m"] * lon_centered
    df_iv["pdo_x_lat"] = df_iv["pdo_12m"] * lat_centered
    df_iv["pdo_x_lon"] = df_iv["pdo_12m"] * lon_centered

    exog_b = pd.concat([df_iv[controls], state_dummies, year_dummies], axis=1)
    exog_b = sm.add_constant(exog_b)
    instr_b = df_iv[["mei_x_lat", "mei_x_lon", "pdo_x_lat", "pdo_x_lon"]]

    iv_b = IV2SLS(
        dependent=df_iv["pct_vtc"].values,
        exog=exog_b,
        endog=df_iv[["log_cwd"]],
        instruments=instr_b
    ).fit(cov_type="robust")

    print(f"  beta_log_cwd = {iv_b.params['log_cwd']:.4f} "
          f"(SE={iv_b.std_errors['log_cwd']:.4f}, p={iv_b.pvalues['log_cwd']:.4f})")

    fs_b = sm.OLS(
        df_iv["log_cwd"],
        sm.add_constant(pd.concat([instr_b, df_iv[controls], state_dummies, year_dummies], axis=1))
    ).fit()
    instr_names_b = ["mei_x_lat", "mei_x_lon", "pdo_x_lat", "pdo_x_lon"]
    instr_indices = [list(fs_b.params.index).index(n) for n in instr_names_b]
    r_mat_b = np.zeros((len(instr_names_b), len(fs_b.params)))
    for i, idx in enumerate(instr_indices):
        r_mat_b[i, idx] = 1
    f_stat_b = float(fs_b.f_test(r_mat_b).fvalue)
    print(f"  First-stage F: {f_stat_b:.2f}")

    try:
        sargan = iv_b.sargan
        sargan_stat = float(sargan.stat)
        sargan_pval = float(sargan.pval)
        print(f"  Sargan overid test: stat={sargan_stat:.3f}, p={sargan_pval:.4f}")
    except Exception:
        sargan_stat = sargan_pval = None

    results = {
        "spec_a_beta": float(iv_a.params["log_cwd"]),
        "spec_a_se": float(iv_a.std_errors["log_cwd"]),
        "spec_a_pval": float(iv_a.pvalues["log_cwd"]),
        "spec_a_first_stage_f": f_stat_a,
        "spec_a_mei_coef": float(fs_a.params["mei_12m"]),
        "spec_a_pdo_coef": float(fs_a.params["pdo_12m"]),
        "spec_b_beta": float(iv_b.params["log_cwd"]),
        "spec_b_se": float(iv_b.std_errors["log_cwd"]),
        "spec_b_pval": float(iv_b.pvalues["log_cwd"]),
        "spec_b_first_stage_f": f_stat_b,
        "sargan_stat": sargan_stat,
        "sargan_pval": sargan_pval,
        "n": int(iv_b.nobs),
    }

    return results


def staggered_did(df):
    """Staggered DiD exploiting temporal variation in drought onset.

    Group fires by the year drought first exceeded a threshold in their region.
    Compare VTC rates across cohorts using Callaway-Sant'Anna style aggregation.
    """
    print("\n" + "=" * 60)
    print("5. STAGGERED DIFFERENCE-IN-DIFFERENCES")
    print("=" * 60)

    df = df.copy()
    mei_annual = df.groupby("year")["mei_12m"].first().reset_index()
    mei_annual.columns = ["year", "mei_annual"]

    drought_years = mei_annual[mei_annual["mei_annual"] < -0.5]["year"].values
    non_drought_years = mei_annual[mei_annual["mei_annual"] > 0.5]["year"].values

    print(f"La Niña years (MEI < -0.5): {sorted(drought_years)}")
    print(f"El Niño years (MEI > 0.5): {sorted(non_drought_years)}")

    df["fire_in_drought_year"] = df["year"].isin(drought_years).astype(int)
    df["fire_in_enso_year"] = df["year"].isin(non_drought_years).astype(int)

    drought_fires = df[df["fire_in_drought_year"] == 1]
    non_drought_fires = df[df["fire_in_drought_year"] == 0]

    if len(drought_fires) > 0 and len(non_drought_fires) > 0:
        raw_diff = drought_fires["pct_vtc"].mean() - non_drought_fires["pct_vtc"].mean()
        print(f"\nRaw difference (La Niña - other years):")
        print(f"  La Niña fires: mean VTC% = {drought_fires['pct_vtc'].mean():.2f} (n={len(drought_fires)})")
        print(f"  Other fires: mean VTC% = {non_drought_fires['pct_vtc'].mean():.2f} (n={len(non_drought_fires)})")
        print(f"  Difference: {raw_diff:.3f}")

    df["post_2010"] = (df["year"] >= 2010).astype(int)

    state_means = df.groupby("state")["cwd"].mean()
    high_cwd_states = state_means[state_means > state_means.median()].index
    df["high_cwd_region"] = df["state"].isin(high_cwd_states).astype(int)

    X_did = df[["high_cwd_region", "post_2010"]].copy()
    X_did["interaction"] = X_did["high_cwd_region"] * X_did["post_2010"]
    X_did = sm.add_constant(X_did)

    did_model = sm.OLS(df["pct_vtc"], X_did).fit(cov_type="cluster",
                                                    cov_kwds={"groups": df["state"]})
    print(f"\nDiD (high-CWD region × post-2010):")
    print(f"  Interaction coeff: {did_model.params['interaction']:.3f} "
          f"(SE={did_model.bse['interaction']:.3f}, p={did_model.pvalues['interaction']:.4f})")

    cohort_effects = []
    for yr in sorted(df["year"].unique()):
        cohort = df[df["year"] == yr]
        if len(cohort) < 20:
            continue
        high = cohort[cohort["high_cwd_region"] == 1]["pct_vtc"]
        low = cohort[cohort["high_cwd_region"] == 0]["pct_vtc"]
        if len(high) > 5 and len(low) > 5:
            diff = high.mean() - low.mean()
            se = np.sqrt(high.var() / len(high) + low.var() / len(low))
            cohort_effects.append({
                "year": int(yr),
                "diff": float(diff),
                "se": float(se),
                "n_high": int(len(high)),
                "n_low": int(len(low)),
            })

    return {
        "did_interaction": float(did_model.params["interaction"]),
        "did_se": float(did_model.bse["interaction"]),
        "did_pval": float(did_model.pvalues["interaction"]),
        "raw_diff_drought_year": float(raw_diff) if len(drought_fires) > 0 else None,
        "n_drought_year_fires": int(len(drought_fires)),
        "n_non_drought_fires": int(len(non_drought_fires)),
        "cohort_effects": cohort_effects,
    }


def continuous_treatment_iv(df):
    """Continuous treatment IV with ENSO×geography interactions.

    Uses the same strategy as Spec B in iv_2sls: interact MEI/PDO with centered
    lat/lon to create instruments that vary at region×year level.
    """
    print("\n" + "=" * 60)
    print("6. CONTINUOUS TREATMENT IV (preferred specification)")
    print("=" * 60)

    from linearmodels.iv import IV2SLS

    df_iv = df.copy()
    lat_c = df_iv["lat"] - df_iv["lat"].mean()
    lon_c = df_iv["lon"] - df_iv["lon"].mean()
    df_iv["mei_x_lat"] = df_iv["mei_12m"] * lat_c
    df_iv["mei_x_lon"] = df_iv["mei_12m"] * lon_c
    df_iv["pdo_x_lat"] = df_iv["pdo_12m"] * lat_c
    df_iv["pdo_x_lon"] = df_iv["pdo_12m"] * lon_c

    controls = ["log_dist", "log_acres", "lat", "lon"]
    state_dummies = pd.get_dummies(df_iv["state"], prefix="st", drop_first=True, dtype=float)
    year_dummies = pd.get_dummies(df_iv["year"], prefix="yr", drop_first=True, dtype=float)

    exog = pd.concat([df_iv[controls], state_dummies, year_dummies], axis=1)
    exog = sm.add_constant(exog)
    instr = df_iv[["mei_x_lat", "mei_x_lon", "pdo_x_lat", "pdo_x_lon"]]

    iv_cont = IV2SLS(
        dependent=df_iv["pct_vtc"].values,
        exog=exog,
        endog=df_iv[["cwd"]],
        instruments=instr
    ).fit(cov_type="robust")

    print(f"Continuous VTC%: beta_cwd = {iv_cont.params['cwd']:.6f} "
          f"(SE={iv_cont.std_errors['cwd']:.6f}, p={iv_cont.pvalues['cwd']:.4f})")

    iv_bin = IV2SLS(
        dependent=df_iv["vtc_binary"].values.astype(float),
        exog=exog,
        endog=df_iv[["cwd"]],
        instruments=instr
    ).fit(cov_type="robust")

    print(f"Binary VTC: beta_cwd = {iv_bin.params['cwd']:.6f} "
          f"(SE={iv_bin.std_errors['cwd']:.6f}, p={iv_bin.pvalues['cwd']:.4f})")

    marginal_100mm = float(iv_cont.params["cwd"]) * 100
    print(f"\nMarginal effect of 100 mm/yr CWD increase: {marginal_100mm:.2f} pp VTC%")

    # Also run without year FE for comparison (raw ENSO/PDO instruments)
    exog_no_yr = pd.concat([df_iv[controls], state_dummies], axis=1)
    exog_no_yr = sm.add_constant(exog_no_yr)
    iv_no_yr = IV2SLS(
        dependent=df_iv["pct_vtc"].values,
        exog=exog_no_yr,
        endog=df_iv[["cwd"]],
        instruments=df_iv[["mei_12m", "pdo_12m"]]
    ).fit(cov_type="robust")
    print(f"\nWithout year FE (raw instruments): beta_cwd = {iv_no_yr.params['cwd']:.6f} "
          f"(SE={iv_no_yr.std_errors['cwd']:.6f})")

    return {
        "iv_beta_cwd_continuous": float(iv_cont.params["cwd"]),
        "iv_se_cwd_continuous": float(iv_cont.std_errors["cwd"]),
        "iv_pval_cwd_continuous": float(iv_cont.pvalues["cwd"]),
        "iv_beta_cwd_binary": float(iv_bin.params["cwd"]),
        "iv_se_cwd_binary": float(iv_bin.std_errors["cwd"]),
        "iv_pval_cwd_binary": float(iv_bin.pvalues["cwd"]),
        "marginal_100mm_pp": float(marginal_100mm),
        "iv_beta_cwd_no_yr_fe": float(iv_no_yr.params["cwd"]),
        "iv_se_cwd_no_yr_fe": float(iv_no_yr.std_errors["cwd"]),
    }


def bootstrap_inference(df, n_boot=500):
    """Bootstrap confidence intervals for key estimates."""
    print("\n" + "=" * 60)
    print("7. BOOTSTRAP INFERENCE")
    print("=" * 60)

    from linearmodels.iv import IV2SLS

    controls = ["log_dist", "log_acres", "lat", "lon"]
    state_dummies = pd.get_dummies(df["state"], prefix="st", drop_first=True, dtype=float)
    year_dummies = pd.get_dummies(df["year"], prefix="yr", drop_first=True, dtype=float)

    boot_iv = []
    boot_ols = []
    n = len(df)

    print(f"Running {n_boot} bootstrap iterations...")
    for b in range(n_boot):
        idx = np.random.choice(n, size=n, replace=True)
        df_b = df.iloc[idx].reset_index(drop=True)

        sd_b = pd.get_dummies(df_b["state"], prefix="st", drop_first=True, dtype=float)
        yd_b = pd.get_dummies(df_b["year"], prefix="yr", drop_first=True, dtype=float)

        for col in state_dummies.columns:
            if col not in sd_b.columns:
                sd_b[col] = 0
        for col in year_dummies.columns:
            if col not in yd_b.columns:
                yd_b[col] = 0
        sd_b = sd_b[state_dummies.columns]
        yd_b = yd_b[year_dummies.columns]

        exog_b = pd.concat([df_b[controls], sd_b, yd_b], axis=1)
        exog_b = sm.add_constant(exog_b)

        lat_c = df_b["lat"] - df_b["lat"].mean()
        lon_c = df_b["lon"] - df_b["lon"].mean()
        instr_b = pd.DataFrame({
            "mei_x_lat": df_b["mei_12m"].values * lat_c.values,
            "mei_x_lon": df_b["mei_12m"].values * lon_c.values,
            "pdo_x_lat": df_b["pdo_12m"].values * lat_c.values,
            "pdo_x_lon": df_b["pdo_12m"].values * lon_c.values,
        })

        try:
            iv_b = IV2SLS(
                dependent=df_b["pct_vtc"].values,
                exog=exog_b,
                endog=df_b[["cwd"]],
                instruments=instr_b
            ).fit(cov_type="robust")
            boot_iv.append(iv_b.params["cwd"])
        except Exception:
            pass

        X_ols = sm.add_constant(pd.concat([df_b[["log_cwd"] + controls], sd_b, yd_b], axis=1))
        try:
            ols_b = sm.OLS(df_b["pct_vtc"], X_ols).fit()
            boot_ols.append(ols_b.params["log_cwd"])
        except Exception:
            pass

        if (b + 1) % 100 == 0:
            print(f"  ... {b + 1}/{n_boot}")

    boot_iv = np.array(boot_iv)
    boot_ols = np.array(boot_ols)

    iv_ci = np.percentile(boot_iv, [2.5, 97.5])
    ols_ci = np.percentile(boot_ols, [2.5, 97.5])

    print(f"\nIV bootstrap (n={len(boot_iv)}):")
    print(f"  Mean: {boot_iv.mean():.6f}")
    print(f"  95% CI: [{iv_ci[0]:.6f}, {iv_ci[1]:.6f}]")
    print(f"\nOLS bootstrap (n={len(boot_ols)}):")
    print(f"  Mean: {boot_ols.mean():.4f}")
    print(f"  95% CI: [{ols_ci[0]:.4f}, {ols_ci[1]:.4f}]")

    return {
        "iv_boot_mean": float(boot_iv.mean()),
        "iv_boot_ci_lower": float(iv_ci[0]),
        "iv_boot_ci_upper": float(iv_ci[1]),
        "iv_boot_se": float(boot_iv.std()),
        "ols_boot_mean": float(boot_ols.mean()),
        "ols_boot_ci_lower": float(ols_ci[0]),
        "ols_boot_ci_upper": float(ols_ci[1]),
        "n_boot": n_boot,
    }


def main():
    print("=" * 60)
    print("PHASE 2: CAUSAL ESTIMATION")
    print("=" * 60)

    df = load_data()
    all_results = {}

    all_results["ols"] = ols_baseline(df)
    all_results["psm"] = propensity_score_matching(df)
    all_results["ipw_dr"] = ipw_doubly_robust(df)
    all_results["iv_2sls"] = iv_2sls(df)
    all_results["did"] = staggered_did(df)
    all_results["iv_continuous"] = continuous_treatment_iv(df)
    all_results["bootstrap"] = bootstrap_inference(df, n_boot=500)

    with open(RESULTS / "estimation_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nAll results saved to {RESULTS / 'estimation_results.json'}")

    print("\n" + "=" * 60)
    print("SUMMARY OF KEY ESTIMATES")
    print("=" * 60)
    print(f"OLS (naive):     beta_log_cwd = {all_results['ols']['beta_log_cwd']:.4f}")
    print(f"OLS (w/ FE):     beta_log_cwd = {all_results['ols']['beta_log_cwd_fe']:.4f}")
    print(f"PSM ATT:         {all_results['psm']['att_pct_vtc']:.3f} pp")
    print(f"Doubly-robust:   {all_results['ipw_dr']['dr_att']:.3f} pp")
    print(f"IV Spec A:       beta_log_cwd = {all_results['iv_2sls']['spec_a_beta']:.4f}")
    print(f"IV Spec B:       beta_log_cwd = {all_results['iv_2sls']['spec_b_beta']:.4f}")
    print(f"IV (CWD level):  {all_results['iv_continuous']['iv_beta_cwd_continuous']:.6f}")
    print(f"  -> 100mm effect: {all_results['iv_continuous']['marginal_100mm_pp']:.2f} pp")
    print(f"DiD interaction: {all_results['did']['did_interaction']:.3f}")
    print(f"First-stage F (A): {all_results['iv_2sls']['spec_a_first_stage_f']:.2f}")
    print(f"First-stage F (B): {all_results['iv_2sls']['spec_b_first_stage_f']:.2f}")

    return all_results


if __name__ == "__main__":
    main()
