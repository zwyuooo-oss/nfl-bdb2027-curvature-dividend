"""Strict Within-Pure-Position & Drill-Specific Audit (Zero Sub-Position Confounding!).

Verifies every Combine-to-NFL linkage strictly controlling for exact `nfl_position` dummies,
`combine_weight`, `log_draft_pick`, `forty`, and `ngs_athleticism_score`, AND tests
individual high-coverage unscored Combine drills (e.g., WR Route Breaks & Gauntlet,
OL Mirror & Pass-Rush Drop, DL Run-the-Hoop & Pass Rush, DB 90-Deg Break & W-Drill).
"""
from __future__ import annotations

import math
import warnings
import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")

RAW_DIR = "data/nfl-big-data-bowl-2027"
MASTER_PATH = "artifacts/features/nfl_bdb2027_master.parquet"


def partial_corr_dummies(df: pd.DataFrame, x_col: str, y_col: str, num_ctrls: list[str], cat_ctrl: str | None = "nfl_position"):
    cols = [x_col, y_col] + num_ctrls + ([cat_ctrl] if cat_ctrl else [])
    sub = df[cols].dropna().copy()
    if len(sub) < 25:
        return np.nan, np.nan, len(sub)
    X_parts = [sub[num_ctrls].astype(float)] if num_ctrls else []
    if cat_ctrl and sub[cat_ctrl].nunique() > 1:
        X_parts.append(pd.get_dummies(sub[cat_ctrl], drop_first=True, dtype=float))
    if X_parts:
        X_ctrl = sm.add_constant(pd.concat(X_parts, axis=1), has_constant="add")
        rx = sm.OLS(sub[x_col].astype(float), X_ctrl).fit().resid
        ry = sm.OLS(sub[y_col].astype(float), X_ctrl).fit().resid
    else:
        rx = sub[x_col].astype(float)
        ry = sub[y_col].astype(float)
    if rx.std() < 1e-9 or ry.std() < 1e-9:
        return np.nan, np.nan, len(sub)
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p), len(sub)


def extract_drill_specific_features() -> pd.DataFrame:
    """Extract targeted 10 Hz physics from iconic unscored Combine skill drills."""
    df = pl.read_csv(
        f"{RAW_DIR}/combine_tracking.csv",
        null_values=["NA", ""],
        infer_schema_length=10000,
    ).filter(pl.col("entity_type") == "PLAYER")

    df = df.with_columns(pl.col("time").str.to_datetime(strict=False).alias("ts")).sort(["nfl_id", "event_id", "ts"])
    df = df.with_columns([
        ((pl.col("ts") - pl.col("ts").shift(1)).dt.total_milliseconds().over(["nfl_id", "event_id"]) / 1000.0).alias("dt"),
        (pl.col("s") - pl.col("s").shift(1)).over(["nfl_id", "event_id"]).alias("ds"),
        (pl.col("dir") - pl.col("dir").shift(1)).over(["nfl_id", "event_id"]).alias("ddir"),
    ]).with_columns([
        pl.when(pl.col("dt").is_between(0.05, 0.25)).then(pl.col("ds") / pl.col("dt")).otherwise(None).clip(-14, 14).alias("a_tan"),
        pl.when(pl.col("dt").is_between(0.05, 0.25)).then((((pl.col("ddir") + 180) % 360) - 180).abs() * (math.pi / 180) / pl.col("dt")).otherwise(None).clip(0, 12).alias("omega"),
    ]).with_columns([
        pl.col("a_tan").clip(0, 14).alias("a_pos"),
        (-pl.col("a_tan")).clip(0, 14).alias("a_brake"),
        (pl.col("s") * pl.col("omega")).clip(0, 22).alias("a_cent"),
        # Normalize drill name typos (PASS_PRO-MIRROR_DRILL vs PASS_PRO_MIRROR_DRILL, SPEED_OUT_LEFT vs SPEED_OUT_ROUTE_LEFT)
        pl.col("drill_name").str.replace_all("-", "_").alias("dn"),
    ])

    # Group drills into biomechanical families!
    df = df.with_columns(
        pl.when(pl.col("dn").is_in(["COMEBACK_ROUTE_RIGHT", "CURL_ROUTE_RIGHT", "DAGGER_ROUTE_LEFT", "POST_CORNER_ROUTE_RIGHT", "POST_CORNER_ROUTE_LEFT", "SLANT_ROUTE_LEFT", "SPEED_OUT_ROUTE_LEFT", "SPEED_OUT_LEFT", "HOOK_ROUTE_RIGHT", "IN_ROUTE_LEFT", "CORNER_ROUTE"]))
        .then(pl.lit("ROUTE_BREAKS"))
        .when(pl.col("dn") == "GAUNTLET_DRILL")
        .then(pl.lit("GAUNTLET"))
        .when(pl.col("dn").is_in(["PASS_PRO_MIRROR_DRILL", "PASS_RUSH_DROP", "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE"]))
        .then(pl.lit("OL_PASSPRO"))
        .when(pl.col("dn").str.starts_with("OL_PULL_DRILL"))
        .then(pl.lit("OL_PULL"))
        .when(pl.col("dn").is_in(["PASS_RUSH_DRILL", "RUN_THE_HOOP_DRILL"]))
        .then(pl.lit("DL_BEND_RUSH"))
        .when(pl.col("dn").is_in(["FOUR_BAG_AGILITY_DRILL", "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION", "BODY_CONTROL_DRILL"]))
        .then(pl.lit("DL_AGILITY"))
        .when(pl.col("dn").is_in(["BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL", "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION", "W_DRILL", "BOX_DRILL"]))
        .then(pl.lit("DB_TRANSITION"))
        .otherwise(pl.lit("OTHER"))
        .alias("drill_fam")
    )

    fams = ["ROUTE_BREAKS", "GAUNTLET", "OL_PASSPRO", "OL_PULL", "DL_BEND_RUSH", "DL_AGILITY", "DB_TRANSITION"]
    out = df.select("nfl_id").unique()
    for fam in fams:
        sub = (
            df.filter(pl.col("drill_fam") == fam)
            .group_by("nfl_id")
            .agg([
                pl.col("s").quantile(0.95).alias(f"{fam.lower()}_s95"),
                pl.col("a_pos").quantile(0.95).alias(f"{fam.lower()}_apos95"),
                pl.col("a_brake").quantile(0.95).alias(f"{fam.lower()}_abrake95"),
                pl.col("a_cent").filter(pl.col("s") >= 2.5).quantile(0.95).alias(f"{fam.lower()}_acent95"),
                (pl.col("s") * pl.col("a_brake")).quantile(0.95).alias(f"{fam.lower()}_pbrake95"),
            ])
        )
        out = out.join(sub, on="nfl_id", how="left")
    return out.to_pandas()


def main():
    df = pd.read_parquet(MASTER_PATH)
    df_fam = extract_drill_specific_features()
    df = df.merge(df_fam, on="nfl_id", how="left")
    df_gm = df[df["gm_tracked_plays"].fillna(0) >= 20].copy()

    # Exact 100% pure-position controls (every single test controls for exact nfl_position dummies!)
    print("=" * 105)
    print("AUDIT A: POOLED ACROSS ALL 489 PLAYERS — STRICTLY CONTROLLING FOR EXACT nfl_position + WEIGHT + 40 + NGS")
    print("=" * 105)
    test_pairs = [
        ("sk_s_p99", "gm_s_p99"),
        ("sk_apos_p99", "gm_apos_p99"),
        ("sk_abrake_p99", "gm_abrake_p99"),
        ("sk_acent_hi_p99", "gm_acent_hi_p99"),
        ("sk_pbrake_p99", "gm_pbrake_p99"),
        ("sk_atotal_p99", "gm_atotal_p99"),
        ("cb_all_acent_p99", "gm_acent_hi_p99"),
        ("cb_all_acent_p99", "snaps_per_season"),
        ("cb_all_apos_p99", "snaps_per_season"),
        ("sk_acent_hi_p99", "snaps_per_season"),
        ("sk_abrake_hi_p95", "snaps_per_season"),
        ("f40_s_1s", "start_rate"),
        ("cb_all_apos_p99", "start_rate"),
        ("ngs_athleticism_score", "gm_acent_hi_p99"),
        ("ngs_athleticism_score", "gm_abrake_p99"),
        ("ngs_athleticism_score", "snaps_per_season"),
        ("forty", "snaps_per_season"),
    ]
    for xc, yc in test_pairs:
        r1, p1, n1 = partial_corr_dummies(df_gm, xc, yc, ["combine_weight"], "nfl_position")
        ctrls2 = ["combine_weight", "log_draft_pick"]
        if xc != "forty":
            ctrls2.append("forty")
        if xc != "ngs_athleticism_score":
            ctrls2.append("ngs_athleticism_score")
        r2, p2, n2 = partial_corr_dummies(df_gm, xc, yc, ctrls2, "nfl_position")
        print(f"  {xc:22s} -> {yc:18s} | ctrl(pos+wt): r={r1:+.3f} (p={p1:.4f}, n={n1:3d}) | ctrl(pos+wt+pick+40+NGS): r={r2:+.3f} (p={p2:.4f}, n={n2:3d})")

    # AUDIT B: PURE WR ONLY (no TE!)
    print("\n" + "=" * 105)
    print("AUDIT B: PURE WR ONLY (nfl_position == 'WR', routes_run >= 50)")
    print("=" * 105)
    wr = df[(df["nfl_position"] == "WR") & (df["routes_run"] >= 50)].copy()
    print(f"Pure WR n={len(wr)}")
    wr_feats = [
        "sk_s_p99", "sk_apos_p99", "sk_abrake_p99", "sk_abrake_hi_p95", "sk_acent_p99", "sk_acent_hi_p99",
        "sk_pbrake_p99", "sk_bend_to_speed", "sk_brake_power_mass", "cb_all_acent_p99", "cb_all_abrake_p99",
        "route_breaks_s95", "route_breaks_apos95", "route_breaks_abrake95", "route_breaks_acent95", "route_breaks_pbrake95",
        "gauntlet_s95", "gauntlet_abrake95", "gauntlet_acent95",
        "f40_s_max", "f40_apos_max", "f40_s_1s", "forty", "ten_yd_split", "ngs_athleticism_score",
    ]
    for tgt in ["yprr", "tprr", "mean_separation", "mean_yacoe", "snaps_per_season", "gm_acent_hi_p99", "gm_abrake_p99", "gm_s_p99"]:
        hits = []
        for xc in wr_feats:
            r1, p1, n1 = partial_corr_dummies(wr, xc, tgt, ["combine_weight"], None)
            r2, p2, n2 = partial_corr_dummies(wr, xc, tgt, ["combine_weight", "log_draft_pick"], None)
            hits.append((xc, n1, r1, p1, r2, p2))
        hits.sort(key=lambda t: (t[5] if not np.isnan(t[5]) else 1.0))
        print(f"  WR [{tgt:18s}]:")
        for h in hits[:4]:
            print(f"    {h[0]:24s} | n={h[1]:2d} ctrl(wt) r={h[2]:+.3f} (p={h[3]:.4f}) | ctrl(wt+pick) r={h[4]:+.3f} (p={h[5]:.4f})")

    # AUDIT C: PURE OL (controlling for exact T / G / C!)
    print("\n" + "=" * 105)
    print("AUDIT C: PURE OL (T / G / C, ol_pass_pro_snaps >= 50) — CONTROLLING FOR EXACT T/G/C + WEIGHT + PICK")
    print("=" * 105)
    ol = df[(df["pos_group"] == "OL") & (df["ol_pass_pro_snaps"] >= 50)].copy()
    print(f"Pure OL n={len(ol)}")
    ol_feats = [
        "sk_s_p99", "sk_apos_p95", "sk_apos_p99", "sk_abrake_p95", "sk_abrake_p99", "sk_acent_p99", "sk_brake_power_mass",
        "ol_passpro_s95", "ol_passpro_apos95", "ol_passpro_abrake95", "ol_passpro_acent95", "ol_passpro_pbrake95",
        "ol_pull_s95", "ol_pull_apos95", "ol_pull_abrake95", "ol_pull_acent95",
        "forty", "ten_yd_split", "broad_jump", "vertical", "ngs_athleticism_score", "arm_length",
    ]
    for tgt in ["ol_mean_peak_press_prob", "ol_pressure_allowed_rate", "snaps_per_season", "start_rate", "gm_acent_hi_p99", "gm_abrake_p99"]:
        hits = []
        for xc in ol_feats:
            r1, p1, n1 = partial_corr_dummies(ol, xc, tgt, ["combine_weight"], "nfl_position")
            r2, p2, n2 = partial_corr_dummies(ol, xc, tgt, ["combine_weight", "log_draft_pick"], "nfl_position")
            hits.append((xc, n1, r1, p1, r2, p2))
        hits.sort(key=lambda t: (t[5] if not np.isnan(t[5]) else 1.0))
        print(f"  OL [{tgt:24s}]:")
        for h in hits[:4]:
            print(f"    {h[0]:24s} | n={h[1]:3d} ctrl(pos+wt) r={h[2]:+.3f} (p={h[3]:.4f}) | ctrl(pos+wt+pick) r={h[4]:+.3f} (p={h[5]:.4f})")

    # AUDIT D: PURE DL / EDGE (controlling for exact DT vs DE vs OLB vs NT + WEIGHT + PICK!)
    print("\n" + "=" * 105)
    print("AUDIT D: DL / EDGE (dl_rush_snaps >= 40) — STRICTLY CONTROLLING FOR EXACT DT/DE/OLB/NT + WEIGHT + PICK")
    print("=" * 105)
    dl = df[(df["pos_group"] == "DL_EDGE") & (df["dl_rush_snaps"] >= 40)].copy()
    print(f"DL/EDGE n={len(dl)}")
    dl_feats = [
        "sk_s_p99", "sk_apos_p99", "sk_abrake_p99", "sk_abrake_hi_p95", "sk_acent_p99", "sk_acent_hi_p99", "sk_atotal_p99",
        "dl_bend_rush_s95", "dl_bend_rush_apos95", "dl_bend_rush_abrake95", "dl_bend_rush_acent95", "dl_bend_rush_pbrake95",
        "dl_agility_s95", "dl_agility_apos95", "dl_agility_abrake95", "dl_agility_acent95",
        "f40_s_max", "f40_s_1s", "f40_speed_maint", "forty", "ten_yd_split", "broad_jump", "ngs_athleticism_score",
    ]
    for tgt in ["dl_mean_get_off", "dl_pressure_rate", "dl_mean_ttp", "snaps_per_season", "gm_apos_p99", "gm_acent_hi_p99"]:
        hits = []
        for xc in dl_feats:
            r1, p1, n1 = partial_corr_dummies(dl, xc, tgt, ["combine_weight"], "nfl_position")
            r2, p2, n2 = partial_corr_dummies(dl, xc, tgt, ["combine_weight", "log_draft_pick"], "nfl_position")
            hits.append((xc, n1, r1, p1, r2, p2))
        hits.sort(key=lambda t: (t[5] if not np.isnan(t[5]) else 1.0))
        print(f"  DL/EDGE [{tgt:18s}]:")
        for h in hits[:4]:
            print(f"    {h[0]:24s} | n={h[1]:3d} ctrl(pos+wt) r={h[2]:+.3f} (p={h[3]:.4f}) | ctrl(pos+wt+pick) r={h[4]:+.3f} (p={h[5]:.4f})")

    # AUDIT E: PURE DB (CB vs SS vs FS, cov_snaps >= 40)
    print("\n" + "=" * 105)
    print("AUDIT E: DB (CB / SS / FS, cov_snaps >= 40) — STRICTLY CONTROLLING FOR EXACT CB/SS/FS + WEIGHT + PICK")
    print("=" * 105)
    db = df[(df["pos_group"] == "DB") & (df["cov_snaps"] >= 40)].copy()
    print(f"DB n={len(db)}")
    db_feats = [
        "sk_s_p99", "sk_apos_p99", "sk_abrake_p99", "sk_acent_p99", "sk_acent_hi_p99", "sk_brake_to_accel", "sk_atotal_p99",
        "db_transition_s95", "db_transition_apos95", "db_transition_abrake95", "db_transition_acent95", "db_transition_pbrake95",
        "f40_s_max", "f40_apos_max", "f40_s_1s", "forty", "ten_yd_split", "broad_jump", "vertical", "ngs_athleticism_score",
    ]
    for tgt in ["snaps_per_season", "start_rate", "gm_acent_hi_p99", "gm_cut_p90_speed", "gm_abrake_p99", "gm_s_p99"]:
        hits = []
        for xc in db_feats:
            r1, p1, n1 = partial_corr_dummies(db, xc, tgt, ["combine_weight"], "nfl_position")
            r2, p2, n2 = partial_corr_dummies(db, xc, tgt, ["combine_weight", "log_draft_pick"], "nfl_position")
            hits.append((xc, n1, r1, p1, r2, p2))
        hits.sort(key=lambda t: (t[5] if not np.isnan(t[5]) else 1.0))
        print(f"  DB [{tgt:18s}]:")
        for h in hits[:4]:
            print(f"    {h[0]:24s} | n={h[1]:3d} ctrl(pos+wt) r={h[2]:+.3f} (p={h[3]:.4f}) | ctrl(pos+wt+pick) r={h[4]:+.3f} (p={h[5]:.4f})")

    # Save enriched master with drill-family features!
    df.to_parquet("artifacts/features/nfl_bdb2027_enriched.parquet", index=False)


if __name__ == "__main__":
    main()
