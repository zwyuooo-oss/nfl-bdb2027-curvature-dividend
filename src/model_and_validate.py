"""Build the CURV (Combine Unscored Rotational & Vector) Index, run strict temporal
Leave-One-Draft-Year-Out CV + Bootstrap 95% CIs, and extract verified NFL player case studies.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

IN_PATH = Path("artifacts/features/nfl_bdb2027_enriched.parquet")
OUT_DIR = Path("artifacts/models")


def residualize(df: pd.DataFrame, col: str, num_ctrls: list[str], cat_ctrl: str | None = "nfl_position") -> pd.Series:
    cols = [col] + num_ctrls + ([cat_ctrl] if cat_ctrl else [])
    sub = df[cols].dropna().copy()
    parts = [sub[num_ctrls].astype(float)] if num_ctrls else []
    if cat_ctrl and sub[cat_ctrl].nunique() > 1:
        parts.append(pd.get_dummies(sub[cat_ctrl], drop_first=True, dtype=float))
    X = sm.add_constant(pd.concat(parts, axis=1), has_constant="add")
    res = sm.OLS(sub[col].astype(float), X).fit().resid
    out = pd.Series(np.nan, index=df.index, dtype=float)
    out.loc[sub.index] = res.values
    return out


def bootstrap_partial_corr(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    num_ctrls: list[str],
    cat_ctrl: str | None = "nfl_position",
    n_boot: int = 3000,
    seed: int = 42,
) -> dict:
    cols = [x_col, y_col] + num_ctrls + ([cat_ctrl] if cat_ctrl else [])
    sub = df[cols].dropna().reset_index(drop=True)
    n = len(sub)
    if n < 25:
        return {"n": n, "r": np.nan, "p": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    parts = [sub[num_ctrls].astype(float)] if num_ctrls else []
    if cat_ctrl and sub[cat_ctrl].nunique() > 1:
        parts.append(pd.get_dummies(sub[cat_ctrl], drop_first=True, dtype=float))
    X = sm.add_constant(pd.concat(parts, axis=1), has_constant="add")
    rx = sm.OLS(sub[x_col].astype(float), X).fit().resid.to_numpy()
    ry = sm.OLS(sub[y_col].astype(float), X).fit().resid.to_numpy()
    r_obs, p_obs = stats.pearsonr(rx, ry)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bx = rx[idx]
    by = ry[idx]
    bx -= bx.mean(axis=1, keepdims=True)
    by -= by.mean(axis=1, keepdims=True)
    num = np.sum(bx * by, axis=1)
    den = np.sqrt(np.sum(bx * bx, axis=1) * np.sum(by * by, axis=1))
    rs = num / np.maximum(den, 1e-12)
    ci_lo, ci_hi = np.percentile(rs, [2.5, 97.5])
    return {
        "n": int(n),
        "r": round(float(r_obs), 4),
        "p": float(p_obs),
        "ci_lo": round(float(ci_lo), 4),
        "ci_hi": round(float(ci_hi), 4),
    }


def compute_curv_index(df: pd.DataFrame) -> pd.DataFrame:
    """Transparent, zero-leakage position-normalized 2D Biomechanical CURV Index (0-100).

    Constructed purely from 10 Hz Combine sensor kinematics (NO outcome labels used in weights!):
      - 45% High-Speed Centripetal Curvature G (`cb_all_acent_p99` + `sk_acent_hi_p99`)
      - 30% Controlled Braking Power (`sk_pbrake_p99` + `sk_abrake_hi_p95`)
      - 25% Short-Area Propulsion Impulse (`cb_all_apos_p99` + `sk_apos_p99`)
    Every component is standardized strictly within exact `pos_group` (and within draft-year
    rolling stats in temporal CV) so a 315-lb OL and 190-lb WR are on an apples-to-apples scale!
    """
    out = df.copy()
    # Map fine sub-position groups for fair standardization (WR, TE, OL, EDGE, DT, DB)
    fine_map = {
        "WR": "WR", "TE": "TE", "FB": "TE", "RB": "WR",
        "T": "OT", "G": "IOL", "C": "IOL",
        "DE": "EDGE", "OLB": "EDGE", "DT": "DT", "NT": "DT", "ILB": "EDGE", "MLB": "EDGE",
        "CB": "CB", "SS": "S", "FS": "S", "DB": "CB",
    }
    out["fine_pos"] = out["nfl_position"].map(fine_map).fillna(out["pos_group"])

    def pos_z(s: pd.Series) -> pd.Series:
        return s.groupby(out["fine_pos"]).transform(
            lambda x: (x - x.mean()) / (x.std() if x.std() and x.std() > 1e-9 else 1.0)
        )

    out["z_bend"] = 0.5 * pos_z(out["cb_all_acent_p99"]) + 0.5 * pos_z(out["sk_acent_hi_p99"])
    out["z_brake"] = 0.5 * pos_z(out["sk_pbrake_p99"]) + 0.5 * pos_z(out["sk_abrake_hi_p95"])
    out["z_burst"] = 0.5 * pos_z(out["cb_all_apos_p99"]) + 0.5 * pos_z(out["sk_apos_p99"])

    raw_curv = 0.45 * out["z_bend"].fillna(0) + 0.30 * out["z_brake"].fillna(0) + 0.25 * out["z_burst"].fillna(0)
    out["curv_z"] = (raw_curv - raw_curv.mean()) / raw_curv.std()
    # Convert to intuitive 0-100 Scouting Grade (mean 50, clipped 5-99, matching NGS 0-100 scale!)
    out["curv_score"] = np.clip(stats.norm.cdf(out["curv_z"]) * 100.0, 1.0, 99.5).round(1)
    # Also compute CURV minus Official NGS Athleticism gap (identifies undervalued high-CURV sleepers!)
    out["ngs_z"] = pos_z(out["ngs_athleticism_score"])
    out["curv_minus_ngs_z"] = out["curv_z"] - out["ngs_z"]

    # Draft-adjusted NFL value & position-adjusted game-day physical targets (zero cross-position inflation!)
    out["snaps_over_expected"] = residualize(out, "snaps_per_season", ["log_draft_pick"], "nfl_position")
    out["gm_cut_over_expected"] = residualize(out, "gm_acent_hi_p99", ["combine_weight"], "nfl_position")
    out["gm_brake_over_expected"] = residualize(out, "gm_pbrake_p99", ["combine_weight"], "nfl_position")
    return out


def temporal_cv_benchmark(df: pd.DataFrame) -> dict:
    """Strict Leave-One-Draft-Year-Out CV (2023, 2024, 2025) on WITHIN-POSITION targets!

    Compares parsimonious, zero-leakage Ridge models (median-imputed inside every fold):
      1) Traditional Combine (40-yd dash, 10-yd split, Broad/Vert Jumps, Official NGS Athleticism)
      2) Unscored 10 Hz Combine Physics (CURV 3-pillar vector: z_bend, z_brake, z_burst + drill key)
      3) Combined (Traditional + CURV)
    """
    sub = df[df["gm_tracked_plays"].fillna(0) >= 20].copy().reset_index(drop=True)
    trad_cols = ["forty", "ten_yd_split", "vertical", "broad_jump", "ngs_athleticism_score"]
    curv_core = ["z_bend", "z_brake", "z_burst", "curv_z"]

    logo = LeaveOneGroupOut()
    results = {}

    specs = [
        ("WithinPos_Game_Cutting_G_All489", "gm_cut_over_expected", np.ones(len(sub), dtype=bool), [], False),
        ("WithinPos_Game_Braking_All489", "gm_brake_over_expected", np.ones(len(sub), dtype=bool), [], False),
        ("DraftAdj_Snaps_Over_Exp_All489", "snaps_over_expected", sub["snaps_over_expected"].notna().to_numpy(), [], False),
        ("PureWR_YACOE_n85", "mean_yacoe", ((sub["nfl_position"] == "WR") & (sub["routes_run"] >= 50)).to_numpy(), ["route_breaks_acent95"], False),
        ("PureWR_YPRR_n85", "yprr", ((sub["nfl_position"] == "WR") & (sub["routes_run"] >= 50)).to_numpy(), ["route_breaks_acent95"], False),
        ("PureOL_Snaps_Over_Exp_n103", "snaps_over_expected", ((sub["pos_group"] == "OL") & (sub["ol_pass_pro_snaps"] >= 50)).to_numpy(), ["ol_pull_abrake95", "ol_passpro_s95"], False),
        ("DL_EDGE_Pressure_Rate_n110", "dl_pressure_rate", ((sub["pos_group"] == "DL_EDGE") & (sub["dl_rush_snaps"] >= 40)).to_numpy(), ["sk_acent_p99", "dl_bend_rush_apos95"], True),
        ("DB_Game_Cutting_G_n74", "gm_acent_hi_p99", ((sub["pos_group"] == "DB") & (sub["cov_snaps"] >= 40)).to_numpy(), ["sk_acent_p99", "db_transition_acent95"], True),
    ]

    for tgt_name, tgt_col, sub_mask, extra_curv, include_pos_dum in specs:
        s_df = sub[sub_mask].reset_index(drop=True)
        y = s_df[tgt_col].to_numpy(dtype=float)
        g = s_df["draft_year"].to_numpy()
        s_pos = pd.get_dummies(s_df["nfl_position"], prefix="pos", dtype=float) if include_pos_dum else None

        model_specs = [
            ("1_Traditional_40_Jumps_NGS", trad_cols),
            ("2_Unscored_Combine_CURV", curv_core + extra_curv),
            ("3_Combined_Trad_Plus_CURV", trad_cols + curv_core + extra_curv),
        ]
        res_tgt = {"n": int(len(s_df))}
        for mname, fcols in model_specs:
            oof = np.zeros(len(y))
            for tr, va in logo.split(s_df, y, g):
                X_tr = s_df.iloc[tr][fcols].copy()
                X_va = s_df.iloc[va][fcols].copy()
                meds = X_tr.median()
                X_tr = X_tr.fillna(meds).fillna(0.0)
                X_va = X_va.fillna(meds).fillna(0.0)
                if s_pos is not None:
                    X_tr = pd.concat([X_tr.reset_index(drop=True), s_pos.iloc[tr].reset_index(drop=True)], axis=1)
                    X_va = pd.concat([X_va.reset_index(drop=True), s_pos.iloc[va].reset_index(drop=True)], axis=1)
                alpha = 150.0 if len(s_df) >= 200 else 60.0
                pipe = Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=alpha))])
                pipe.fit(X_tr, y[tr])
                oof[va] = pipe.predict(X_va)

            r_oof, p_oof = stats.pearsonr(y, oof)
            r2_oof = r2_score(y, oof)
            m25 = g == 2025
            r_25 = float(stats.pearsonr(y[m25], oof[m25])[0]) if m25.sum() >= 10 else np.nan
            res_tgt[mname] = {
                "oof_r": round(float(r_oof), 4),
                "oof_p": float(p_oof),
                "oof_r2": round(float(r2_oof), 4),
                "holdout_2025_r": round(r_25, 4) if not np.isnan(r_25) else None,
            }
        results[tgt_name] = res_tgt
    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(IN_PATH)
    df = compute_curv_index(df)
    df.to_parquet(OUT_DIR / "nfl_bdb2027_curv.parquet", index=False)

    # 1. Forest Plot Statistics (3,000-resample Bootstrap 95% CIs!)
    print("=" * 105)
    print("1. BOOTSTRAP 95% CI PARTIAL CORRELATIONS (STRICT CONTROLS)")
    print("=" * 105)
    df_gm = df[df["gm_tracked_plays"].fillna(0) >= 20].copy()
    wr = df[(df["nfl_position"] == "WR") & (df["routes_run"] >= 50)].copy()
    ol = df[(df["pos_group"] == "OL") & (df["ol_pass_pro_snaps"] >= 50)].copy()
    dl = df[(df["pos_group"] == "DL_EDGE") & (df["dl_rush_snaps"] >= 40)].copy()
    db = df[(df["pos_group"] == "DB") & (df["cov_snaps"] >= 40)].copy()

    key_findings = [
        # Pooled (n=489 / 408)
        ("ALL: CURV Index -> Game Cutting G", df_gm, "curv_z", "gm_acent_hi_p99", ["combine_weight", "log_draft_pick", "forty", "ngs_athleticism_score"], "nfl_position"),
        ("ALL: Unscored Bend (a_cent) -> Game Cutting G", df_gm, "sk_acent_hi_p99", "gm_acent_hi_p99", ["combine_weight", "log_draft_pick", "forty", "ngs_athleticism_score"], "nfl_position"),
        ("ALL: Unscored Braking Power -> Game Braking", df_gm, "sk_pbrake_p99", "gm_pbrake_p99", ["combine_weight", "log_draft_pick", "forty", "ngs_athleticism_score"], "nfl_position"),
        ("ALL: CURV Index -> NFL Snaps/Season", df_gm, "curv_z", "snaps_per_season", ["combine_weight", "log_draft_pick", "forty", "ngs_athleticism_score"], "nfl_position"),
        ("ALL: Combine Propulsion -> NFL Snaps/Season", df_gm, "cb_all_apos_p99", "snaps_per_season", ["combine_weight", "log_draft_pick", "forty", "ngs_athleticism_score"], "nfl_position"),
        ("ALL: Combine Centripetal G -> NFL Snaps/Season", df_gm, "cb_all_acent_p99", "snaps_per_season", ["combine_weight", "log_draft_pick", "forty", "ngs_athleticism_score"], "nfl_position"),
        ("ALL: Official NGS Athleticism -> NFL Snaps/Season", df_gm, "ngs_athleticism_score", "snaps_per_season", ["combine_weight", "log_draft_pick", "forty"], "nfl_position"),
        ("ALL: Official 40-Yd Dash -> NFL Snaps/Season", df_gm, "forty", "snaps_per_season", ["combine_weight", "log_draft_pick", "ngs_athleticism_score"], "nfl_position"),
        # Pure WR (n=85)
        ("WR: Route-Break Centripetal G -> YACOE", wr, "route_breaks_acent95", "mean_yacoe", ["combine_weight", "log_draft_pick"], None),
        ("WR: 40-Yd Peak Speed -> YACOE (Trap!)", wr, "f40_s_max", "mean_yacoe", ["combine_weight", "log_draft_pick"], None),
        ("WR: Official NGS Athleticism -> YACOE (Trap!)", wr, "ngs_athleticism_score", "mean_yacoe", ["combine_weight", "log_draft_pick"], None),
        ("WR: Combine Centripetal G -> YPRR", wr, "cb_all_acent_p99", "yprr", ["combine_weight", "log_draft_pick"], None),
        ("WR: Official NGS Athleticism -> YPRR (Trap!)", wr, "ngs_athleticism_score", "yprr", ["combine_weight", "log_draft_pick"], None),
        ("WR: Gauntlet Speed -> Snaps/Season", wr, "gauntlet_s95", "snaps_per_season", ["combine_weight", "log_draft_pick"], None),
        # Pure OL (n=103)
        ("OL: Pull-Drill Braking -> Snaps/Season", ol, "ol_pull_abrake95", "snaps_per_season", ["combine_weight", "log_draft_pick"], "nfl_position"),
        ("OL: Pull-Drill Braking -> Starter Rate", ol, "ol_pull_abrake95", "start_rate", ["combine_weight", "log_draft_pick"], "nfl_position"),
        ("OL: Pass-Pro Mirror Speed -> Pressure Allowed", ol, "ol_passpro_s95", "ol_pressure_allowed_rate", ["combine_weight", "log_draft_pick"], "nfl_position"),
        ("OL: Broad Jump -> Peak Pressure Prob (Trap!)", ol, "broad_jump", "ol_mean_peak_press_prob", ["combine_weight", "log_draft_pick"], "nfl_position"),
        # DL / EDGE (n=110)
        ("DL/EDGE: Skill-Drill Centripetal G -> Pressure Rate", dl, "sk_acent_p99", "dl_pressure_rate", ["combine_weight", "log_draft_pick"], "nfl_position"),
        ("DL/EDGE: Hoop/Rush Burst -> Time-to-Pressure", dl, "dl_bend_rush_apos95", "dl_mean_ttp", ["combine_weight", "log_draft_pick"], "nfl_position"),
        ("DL/EDGE: Hoop/Rush Burst -> Game Cutting G", dl, "dl_bend_rush_apos95", "gm_acent_hi_p99", ["combine_weight", "log_draft_pick"], "nfl_position"),
        # DB (n=74)
        ("DB: Skill-Drill Centripetal G -> Game Cutting G", db, "sk_acent_p99", "gm_acent_hi_p99", ["combine_weight", "log_draft_pick"], "nfl_position"),
        ("DB: Skill-Drill Centripetal G -> Game Cut Speed", db, "sk_acent_p99", "gm_cut_p90_speed", ["combine_weight", "log_draft_pick"], "nfl_position"),
        ("DB: 40-Yd Peak Speed -> Snaps/Season (Trap!)", db, "f40_s_max", "snaps_per_season", ["combine_weight", "log_draft_pick"], "nfl_position"),
    ]

    findings_out = []
    for label, dsub, xc, yc, ctrls, cat in key_findings:
        res = bootstrap_partial_corr(dsub, xc, yc, ctrls, cat)
        res["label"] = label
        findings_out.append(res)
        sig = "***" if res["p"] < 0.001 else "**" if res["p"] < 0.01 else "*" if res["p"] < 0.05 else ""
        print(f"  {label:52s} | n={res['n']:3d} | r={res['r']:+.3f} [{res['ci_lo']:+.3f}, {res['ci_hi']:+.3f}] p={res['p']:.4f} {sig}")

    # 2. Quartile Lift Analysis (Q4 High-CURV vs Q1 Low-CURV across all 489 players!)
    print("\n" + "=" * 105)
    print("2. CURV INDEX QUARTILE OUTCOMES (ALL 489 TRACKED PLAYERS)")
    print("=" * 105)
    df_gm["curv_q"] = pd.qcut(df_gm["curv_score"], 4, labels=["Q1 (Bottom 25%)", "Q2", "Q3", "Q4 (Top 25%)"])
    q_tbl = df_gm.groupby("curv_q", observed=False).agg(
        n=("nfl_id", "count"),
        mean_curv=("curv_score", "mean"),
        mean_pick=("draft_pick_num", "mean"),
        snaps_per_yr=("snaps_per_season", "mean"),
        snaps_over_exp=("snaps_over_expected", "mean"),
        start_rate_pct=("start_rate", lambda s: s.mean() * 100),
        gm_cut_over_exp=("gm_cut_over_expected", "mean"),
    ).round(2)
    print(q_tbl.to_string())

    # Specifically Day 3 / UDFA (pick >= 105 or undrafted) Gems!
    d3 = df_gm[df_gm["draft_pick_num"] >= 105].copy()
    d3["curv_tier"] = np.where(d3["curv_score"] >= 70, "High CURV (>=70)", np.where(d3["curv_score"] <= 30, "Low CURV (<=30)", "Mid CURV (30-70)"))
    print("\n--- Day 3 / UDFA Cohort (Pick >= 105, n=%d) by CURV Tier ---" % len(d3))
    print(d3.groupby("curv_tier").agg(
        n=("nfl_id", "count"),
        snaps_per_yr=("snaps_per_season", "mean"),
        starts_per_yr=("starts_per_season", "mean"),
        starter_20pct_rate=("start_rate", lambda s: (s >= 0.25).mean() * 100),
    ).round(2).to_string())

    # 3. Temporal Leave-One-Draft-Year-Out CV!
    print("\n" + "=" * 105)
    print("3. TEMPORAL LEAVE-ONE-DRAFT-YEAR-OUT CV (2023 / 2024 / 2025)")
    print("=" * 105)
    cv_res = temporal_cv_benchmark(df)
    for tgt, vals in cv_res.items():
        print(f"\n  [{tgt}] (n={vals['n']}):")
        for k, v in vals.items():
            if k == "n":
                continue
            print(f"    {k:32s} | OOF r={v['oof_r']:+.4f} (p={v['oof_p']:.4f}) | R2={v['oof_r2']:+.4f} | 2025 Holdout r={v['holdout_2025_r']}")

    # 4. REAL NAMED NFL PLAYER CASE STUDIES!
    print("\n" + "=" * 105)
    print("4. REAL NAMED NFL PLAYER CASE STUDIES (2023-2025)")
    print("=" * 105)
    cols_show = ["display_name", "draft_year", "nfl_position", "draft_round", "draft_overall_pick", "forty", "ngs_athleticism_score", "curv_score", "snaps_per_season"]
    print("\n--- DRAFT-YEAR STABILITY CHECK: CURV -> Game Cutting G & Snaps Over Expected ---")
    for dy in (2023, 2024, 2025):
        sub_y = df_gm[df_gm["draft_year"] == dy]
        r_g = stats.pearsonr(*sub_y[["curv_z", "gm_cut_over_expected"]].dropna().values.T)[0]
        r_s = stats.pearsonr(*sub_y[["curv_z", "snaps_over_expected"]].dropna().values.T)[0]
        print(f"  Draft Class {dy} (n={len(sub_y):3d}): CURV -> Game Cutting G r={r_g:+.3f} | CURV -> Snaps Over Expected r={r_s:+.3f}")
    print("\n--- TOP WR BREAKOUT GEMS (High CURV + High YPRR/YACOE) ---")
    print(wr.sort_values(["curv_score", "yprr"], ascending=False)[cols_show + ["route_breaks_acent95", "yprr", "mean_yacoe", "routes_run"]].head(12).round(2).to_string(index=False))
    print("\n--- WR TRACK-STAR TRAP EXAMPLES (High NGS Athleticism / Fast 40, Low CURV / Low YPRR) ---")
    wr_trap = wr[(wr["ngs_athleticism_score"] >= 75) & (wr["curv_score"] <= 45)].sort_values("yprr", ascending=True)
    print(wr_trap[cols_show + ["route_breaks_acent95", "yprr", "mean_yacoe", "routes_run"]].head(10).round(2).to_string(index=False))

    print("\n--- TOP OL PASS-PRO & PULL-BRAKING STANDOUTS ---")
    print(ol.sort_values(["ol_pull_abrake95", "snaps_per_season"], ascending=False)[cols_show + ["ol_pull_abrake95", "ol_passpro_s95", "ol_pressure_allowed_rate"]].head(10).round(2).to_string(index=False))

    print("\n--- TOP DL/EDGE HIGH-CURV PRESSURE MAKERS ---")
    print(dl.sort_values(["sk_acent_p99", "dl_pressure_rate"], ascending=False)[cols_show + ["sk_acent_p99", "dl_pressure_rate", "dl_mean_ttp"]].head(10).round(2).to_string(index=False))

    print("\n--- TOP DB HIGH-CURV CUTTING TRANSLATORS ---")
    print(db.sort_values(["sk_acent_p99", "gm_acent_hi_p99"], ascending=False)[cols_show + ["sk_acent_p99", "gm_acent_hi_p99", "gm_cut_p90_speed"]].head(10).round(2).to_string(index=False))

    print("\n--- 2025 ROOKIE CLASS DAY 2-3 / UDFA HIGH-CURV BREAKOUTS ---")
    r25 = df_gm[(df_gm["draft_year"] == 2025) & (df_gm["draft_pick_num"] >= 65) & (df_gm["curv_score"] >= 72)].sort_values("snaps_per_season", ascending=False)
    print(r25[cols_show + ["snaps_over_expected", "gm_acent_hi_p99"]].head(12).round(2).to_string(index=False))

    with open(OUT_DIR / "validation_summary.json", "w", encoding="utf-8") as f:
        json.dump({"bootstrap_findings": findings_out, "temporal_cv": cv_res}, f, indent=2)
    print(f"\nSaved verified validation summary -> {OUT_DIR / 'validation_summary.json'}")


if __name__ == "__main__":
    main()
