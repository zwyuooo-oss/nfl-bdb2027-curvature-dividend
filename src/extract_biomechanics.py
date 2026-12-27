"""Extract 2D Vector Biomechanical Kinematics from ALL 23.1M 10 Hz NFL Tracking Rows.

Decomposes raw 10 Hz (x, y, s, a, dis, dir) trajectories into true physical vectors:
  - Tangential acceleration: a_tan = ds / dt (separating propulsion > 0 vs braking < 0)
  - Angular velocity: omega = shortest_angle_diff(dir_t, dir_{t-1}) / dt (rad/s)
  - Centripetal turning acceleration: a_cent = s * |omega| (yd/s^2, cutting/bend G-force!)
  - Mechanical propulsion & braking power: P_pos = s * max(a_tan, 0), P_brake = s * max(-a_tan, 0)
  - Jerk (rate of force development): |d(a_tan)/dt|
  - Curvature at speed: |omega| / max(s, 1.0) when s >= 3 yd/s (tight bend / sharp break)

Runs cleanly on 16 GB RAM using Polars/DuckDB in ~30-45 seconds!
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl

RAW_DIR = Path("data/nfl-big-data-bowl-2027")
OUT_DIR = Path("artifacts/features")


def build_combine_kinematics() -> pd.DataFrame:
    t0 = time.time()
    print("[1/3] Computing 2D vector kinematics on combine_tracking.csv (463k rows)...", flush=True)
    df = pl.read_csv(
        RAW_DIR / "combine_tracking.csv",
        null_values=["NA", ""],
        infer_schema_length=10000,
    ).filter(pl.col("entity_type") == "PLAYER")

    # Parse timestamp cleanly & sort within each (nfl_id, event_id) rep
    df = df.with_columns(
        pl.col("time").str.to_datetime(strict=False).alias("ts")
    ).sort(["nfl_id", "event_id", "ts"])

    # Compute exact frame-to-frame dt (10 Hz -> ~0.1s), signed tangential accel, angular velocity, centripetal accel
    df = df.with_columns([
        ((pl.col("ts") - pl.col("ts").shift(1)).dt.total_milliseconds().over(["nfl_id", "event_id"]) / 1000.0).alias("dt"),
        (pl.col("s") - pl.col("s").shift(1)).over(["nfl_id", "event_id"]).alias("ds"),
        (pl.col("dir") - pl.col("dir").shift(1)).over(["nfl_id", "event_id"]).alias("ddir_raw"),
    ])

    # Shortest signed angle wrap to [-180, 180] deg -> radians/sec
    df = df.with_columns([
        pl.when(pl.col("dt").is_between(0.05, 0.25))
        .then(pl.col("ds") / pl.col("dt"))
        .otherwise(None)
        .clip(-14.0, 14.0)
        .alias("a_tan"),
        pl.when(pl.col("dt").is_between(0.05, 0.25))
        .then((((pl.col("ddir_raw") + 180.0) % 360.0) - 180.0).abs() * (math.pi / 180.0) / pl.col("dt"))
        .otherwise(None)
        .clip(0.0, 12.0)
        .alias("omega"),
    ])

    df = df.with_columns([
        pl.col("a_tan").clip(0.0, 14.0).alias("a_pos"),
        (-pl.col("a_tan")).clip(0.0, 14.0).alias("a_brake"),
        (pl.col("s") * pl.col("omega")).clip(0.0, 22.0).alias("a_cent"),
        (pl.col("s") * pl.col("a_tan").clip(0.0, 14.0)).alias("p_pos"),
        (pl.col("s") * (-pl.col("a_tan")).clip(0.0, 14.0)).alias("p_brake"),
        pl.when(pl.col("s") >= 3.0).then(pl.col("s") * pl.col("omega")).otherwise(None).alias("a_cent_hi"),
        pl.when(pl.col("s") >= 4.0).then((-pl.col("a_tan")).clip(0.0, 14.0)).otherwise(None).alias("a_brake_hi"),
        ((pl.col("a_tan") - pl.col("a_tan").shift(1)).abs() / pl.col("dt"))
        .over(["nfl_id", "event_id"])
        .clip(0.0, 80.0)
        .alias("jerk"),
        (pl.col("drill_type").str.starts_with("SKILL_DRILLS_")).alias("is_skill_drill"),
        (pl.col("drill_type") == "FORTY_YARD_DASH").alias("is_forty"),
        (pl.col("drill_type").is_in(["THREE_CONE_DRILL", "SHORT_SHUTTLE"])).alias("is_agility_timed"),
    ])

    # Aggregate 1: Unscored Position SKILL_DRILLS only (100% coverage across all 510 players!)
    skill_agg = (
        df.filter(pl.col("is_skill_drill"))
        .group_by("nfl_id")
        .agg([
            pl.len().alias("sk_frames"),
            pl.col("event_id").n_unique().alias("sk_reps"),
            pl.col("s").quantile(0.95).alias("sk_s_p95"),
            pl.col("s").quantile(0.99).alias("sk_s_p99"),
            pl.col("s").max().alias("sk_s_max"),
            pl.col("a_pos").quantile(0.95).alias("sk_apos_p95"),
            pl.col("a_pos").quantile(0.99).alias("sk_apos_p99"),
            pl.col("a_brake").quantile(0.95).alias("sk_abrake_p95"),
            pl.col("a_brake").quantile(0.99).alias("sk_abrake_p99"),
            pl.col("a_brake_hi").quantile(0.95).alias("sk_abrake_hi_p95"),
            pl.col("a_cent").quantile(0.95).alias("sk_acent_p95"),
            pl.col("a_cent").quantile(0.99).alias("sk_acent_p99"),
            pl.col("a_cent_hi").quantile(0.95).alias("sk_acent_hi_p95"),
            pl.col("a_cent_hi").quantile(0.99).alias("sk_acent_hi_p99"),
            pl.col("p_pos").quantile(0.99).alias("sk_ppos_p99"),
            pl.col("p_brake").quantile(0.99).alias("sk_pbrake_p99"),
            pl.col("jerk").quantile(0.95).alias("sk_jerk_p95"),
            pl.col("omega").filter(pl.col("s") >= 3.0).quantile(0.95).alias("sk_omega_hi_p95"),
            # Total 2D vector acceleration magnitude sqrt(a_tan^2 + a_cent^2)
            ((pl.col("a_tan") ** 2 + pl.col("a_cent") ** 2).sqrt()).quantile(0.99).alias("sk_atotal_p99"),
            # Ratio of braking capability to acceleration capability ("Stop-to-Start Ratio")
            (pl.col("a_brake").quantile(0.99) / (pl.col("a_pos").quantile(0.99) + 0.1)).alias("sk_brake_to_accel"),
            # Ratio of high-speed turning G to top speed ("Bend Efficiency")
            (pl.col("a_cent_hi").quantile(0.99) / (pl.col("s").quantile(0.99) + 0.1)).alias("sk_bend_to_speed"),
        ])
    )

    # Aggregate 2: Per-rep skill-drill transition sharpness (speed retention at peak curvature!)
    # For each skill rep, find peak omega frame where s >= 2.0 and compute speed 0.3s before vs at vs 0.3s after!
    rep_df = (
        df.filter(pl.col("is_skill_drill"))
        .with_columns([
            pl.col("s").shift(3).over(["nfl_id", "event_id"]).alias("s_pre3"),
            pl.col("s").shift(-3).over(["nfl_id", "event_id"]).alias("s_post3"),
            pl.col("s").shift(-5).over(["nfl_id", "event_id"]).alias("s_post5"),
            (pl.col("s") - pl.col("s").shift(3)).over(["nfl_id", "event_id"]).alias("ds_300ms"),
            (pl.col("s").shift(-5) - pl.col("s")).over(["nfl_id", "event_id"]).alias("reaccel_500ms"),
        ])
    )
    # Peak cut frames: omega >= 1.5 rad/s and s >= 2.5 yd/s
    cut_agg = (
        rep_df.filter((pl.col("omega") >= 1.5) & (pl.col("s") >= 2.5))
        .group_by("nfl_id")
        .agg([
            pl.len().alias("sk_cut_frames"),
            pl.col("s").mean().alias("sk_cut_mean_speed"),
            pl.col("s").quantile(0.90).alias("sk_cut_p90_speed"),
            pl.col("a_cent").quantile(0.90).alias("sk_cut_p90_acent"),
            pl.col("reaccel_500ms").quantile(0.90).alias("sk_cut_reaccel_500ms_p90"),
            pl.col("ds_300ms").quantile(0.10).alias("sk_cut_brake_300ms_p10"),
        ])
    )

    # Aggregate 3: 40-Yard Dash Kinematic Profile (for the 418/510 players who ran it)
    forty_df = df.filter(pl.col("is_forty"))
    # Compute cumulative distance from start of sprint (first frame s >= 1.0)
    forty_rep = (
        forty_df.filter(pl.col("s") >= 0.8)
        .with_columns([
            pl.col("dis").cum_sum().over(["nfl_id", "event_id"]).alias("cum_yd"),
            (pl.arange(0, pl.len()).over(["nfl_id", "event_id"]) * 0.1).alias("t_sprint"),
        ])
        .group_by(["nfl_id", "event_id"])
        .agg([
            pl.col("s").max().alias("f40_s_max"),
            pl.col("a_pos").max().alias("f40_apos_max"),
            pl.col("s").filter(pl.col("t_sprint") <= 1.0).max().alias("f40_s_1s"),
            pl.col("s").filter(pl.col("t_sprint").is_between(1.0, 2.0)).max().alias("f40_s_2s"),
            pl.col("s").filter(pl.col("cum_yd") >= 30.0).mean().alias("f40_s_late"),
            pl.col("a_pos").filter(pl.col("t_sprint") <= 1.0).mean().alias("f40_accel_0_1s"),
            pl.col("jerk").filter(pl.col("t_sprint") <= 1.0).max().alias("f40_jerk_start"),
            pl.col("cum_yd").max().alias("f40_total_yd"),
        ])
        .filter(pl.col("f40_total_yd") >= 25.0)
    )
    forty_agg = (
        forty_rep.group_by("nfl_id")
        .agg([
            pl.col("f40_s_max").max().alias("f40_s_max"),
            pl.col("f40_apos_max").max().alias("f40_apos_max"),
            pl.col("f40_s_1s").max().alias("f40_s_1s"),
            pl.col("f40_s_2s").max().alias("f40_s_2s"),
            pl.col("f40_s_late").max().alias("f40_s_late"),
            pl.col("f40_accel_0_1s").max().alias("f40_accel_0_1s"),
            pl.col("f40_jerk_start").max().alias("f40_jerk_start"),
            (pl.col("f40_s_late").max() / (pl.col("f40_s_max").max() + 0.01)).alias("f40_speed_maint"),
        ])
    )

    # Aggregate 4: ALL Combine Drills combined (gives overall Combine peak physical envelope!)
    all_agg = (
        df.group_by("nfl_id")
        .agg([
            pl.col("s").quantile(0.99).alias("cb_all_s_p99"),
            pl.col("s").max().alias("cb_all_s_max"),
            pl.col("a_pos").quantile(0.99).alias("cb_all_apos_p99"),
            pl.col("a_brake").quantile(0.99).alias("cb_all_abrake_p99"),
            pl.col("a_cent_hi").quantile(0.99).alias("cb_all_acent_p99"),
            pl.col("p_pos").quantile(0.99).alias("cb_all_ppos_p99"),
            pl.col("p_brake").quantile(0.99).alias("cb_all_pbrake_p99"),
        ])
    )

    out = all_agg.join(skill_agg, on="nfl_id", how="left").join(cut_agg, on="nfl_id", how="left").join(forty_agg, on="nfl_id", how="left")
    pdf = out.to_pandas()
    print(f"  Combine features built: {pdf.shape} in {time.time()-t0:.1f}s", flush=True)
    return pdf


def build_game_tracking_kinematics() -> pd.DataFrame:
    """Crunch ALL 22.65M rows across game_tracking_2023/2024/2025.csv via DuckDB SQL (low RAM, ~20s!)."""
    t0 = time.time()
    print("[2/3] Crunching 22.65M rows of 2023-2025 NFL game tracking via DuckDB...", flush=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'; SET threads=8;")

    # Compute exact 2D vector kinematics inside DuckDB over all 3 seasons!
    # Filter to active movement frames (dt ~ 0.1s and s >= 0.5) so pre-snap standing doesn't dilute quantiles!
    q = f"""
    WITH raw_all AS (
        SELECT 2023 AS season, game_id, play_id, nfl_id, TRY_CAST(time AS TIMESTAMP) AS ts, s, a, dis, o, dir
        FROM read_csv_auto('{(RAW_DIR / "game_tracking_2023.csv").as_posix()}', nullstr='NA')
        UNION ALL
        SELECT 2024 AS season, game_id, play_id, nfl_id, TRY_CAST(time AS TIMESTAMP) AS ts, s, a, dis, o, dir
        FROM read_csv_auto('{(RAW_DIR / "game_tracking_2024.csv").as_posix()}', nullstr='NA')
        UNION ALL
        SELECT 2025 AS season, game_id, play_id, nfl_id, TRY_CAST(time AS TIMESTAMP) AS ts, s, a, dis, o, dir
        FROM read_csv_auto('{(RAW_DIR / "game_tracking_2025.csv").as_posix()}', nullstr='NA')
    ),
    diffs AS (
        SELECT
            season, game_id, play_id, nfl_id, s, a, dis, o, dir,
            DATE_DIFF('millisecond', LAG(ts) OVER (PARTITION BY game_id, play_id, nfl_id ORDER BY ts), ts) / 1000.0 AS dt,
            s - LAG(s) OVER (PARTITION BY game_id, play_id, nfl_id ORDER BY ts) AS ds,
            dir - LAG(dir) OVER (PARTITION BY game_id, play_id, nfl_id ORDER BY ts) AS ddir
        FROM raw_all
    ),
    kin AS (
        SELECT
            nfl_id, game_id, play_id, s, dis,
            LEAST(GREATEST(ds / dt, -14.0), 14.0) AS a_tan,
            LEAST(ABS(MOD(ddir + 540.0, 360.0) - 180.0) * 0.017453292519943295 / dt, 12.0) AS omega,
            ABS(MOD((o - dir) + 540.0, 360.0) - 180.0) AS torso_dir_diff
        FROM diffs
        WHERE dt BETWEEN 0.05 AND 0.25 AND s >= 0.5
    ),
    vec AS (
        SELECT
            nfl_id, game_id, play_id, s, dis, torso_dir_diff,
            GREATEST(a_tan, 0.0) AS a_pos,
            GREATEST(-a_tan, 0.0) AS a_brake,
            LEAST(s * omega, 22.0) AS a_cent,
            s * GREATEST(a_tan, 0.0) AS p_pos,
            s * GREATEST(-a_tan, 0.0) AS p_brake,
            CASE WHEN s >= 3.0 THEN LEAST(s * omega, 22.0) ELSE NULL END AS a_cent_hi,
            CASE WHEN s >= 4.0 THEN GREATEST(-a_tan, 0.0) ELSE NULL END AS a_brake_hi,
            CASE WHEN omega >= 1.5 AND s >= 2.5 THEN s ELSE NULL END AS cut_speed,
            SQRT(a_tan * a_tan + LEAST(s * omega, 22.0) * LEAST(s * omega, 22.0)) AS a_total
        FROM kin
    )
    SELECT
        nfl_id,
        COUNT(*) AS gm_active_frames,
        COUNT(DISTINCT CAST(game_id AS VARCHAR) || '_' || CAST(play_id AS VARCHAR)) AS gm_tracked_plays,
        SUM(dis) / GREATEST(1, COUNT(DISTINCT CAST(game_id AS VARCHAR) || '_' || CAST(play_id AS VARCHAR))) AS gm_dis_per_play,
        QUANTILE_CONT(s, 0.90) AS gm_s_p90,
        QUANTILE_CONT(s, 0.95) AS gm_s_p95,
        QUANTILE_CONT(s, 0.99) AS gm_s_p99,
        QUANTILE_CONT(s, 0.999) AS gm_s_p999,
        QUANTILE_CONT(a_pos, 0.95) AS gm_apos_p95,
        QUANTILE_CONT(a_pos, 0.99) AS gm_apos_p99,
        QUANTILE_CONT(a_brake, 0.95) AS gm_abrake_p95,
        QUANTILE_CONT(a_brake, 0.99) AS gm_abrake_p99,
        QUANTILE_CONT(a_brake_hi, 0.95) AS gm_abrake_hi_p95,
        QUANTILE_CONT(a_cent, 0.95) AS gm_acent_p95,
        QUANTILE_CONT(a_cent, 0.99) AS gm_acent_p99,
        QUANTILE_CONT(a_cent_hi, 0.95) AS gm_acent_hi_p95,
        QUANTILE_CONT(a_cent_hi, 0.99) AS gm_acent_hi_p99,
        QUANTILE_CONT(p_pos, 0.99) AS gm_ppos_p99,
        QUANTILE_CONT(p_brake, 0.99) AS gm_pbrake_p99,
        QUANTILE_CONT(a_total, 0.99) AS gm_atotal_p99,
        AVG(cut_speed) AS gm_cut_mean_speed,
        QUANTILE_CONT(cut_speed, 0.90) AS gm_cut_p90_speed,
        AVG(CASE WHEN s >= 3.0 THEN torso_dir_diff ELSE NULL END) AS gm_torso_align_deg,
        AVG(CASE WHEN s >= 6.0 THEN 1.0 ELSE 0.0 END) AS gm_frac_sprint_6yds,
        AVG(CASE WHEN a_cent_hi >= 4.0 THEN 1.0 ELSE 0.0 END) AS gm_frac_hard_cut
    FROM vec
    GROUP BY nfl_id
    """
    pdf = con.execute(q).df()
    print(f"  Game tracking features built: {pdf.shape} in {time.time()-t0:.1f}s", flush=True)
    return pdf


def build_player_play_outcomes() -> pd.DataFrame:
    t0 = time.time()
    print("[3/3] Aggregating 314k player_play outcomes + career successes + combine results...", flush=True)
    con = duckdb.connect()

    q = f"""
    WITH pp AS (
        SELECT
            nfl_id,
            COUNT(*) AS pp_snaps,
            COUNT(DISTINCT game_id) AS pp_games,
            -- WR / TE Receiving & Route Metrics
            SUM(CASE WHEN route_ran IS NOT NULL AND route_ran != 'NA' THEN 1 ELSE 0 END) AS routes_run,
            SUM(CASE WHEN target = true THEN 1 ELSE 0 END) AS targets,
            SUM(CASE WHEN target = true AND pass_result = 'C' THEN 1 ELSE 0 END) AS receptions,
            SUM(COALESCE(TRY_CAST(rec_yards AS DOUBLE), 0)) AS rec_yards_tot,
            AVG(TRY_CAST(separation_at_pass_forward AS DOUBLE)) AS mean_separation,
            AVG(TRY_CAST(cushion AS DOUBLE)) AS mean_cushion,
            AVG(TRY_CAST(yards_after_catch AS DOUBLE) - TRY_CAST(expected_yards_after_catch AS DOUBLE)) AS mean_yacoe,
            AVG(CASE WHEN target = true THEN TRY_CAST(expected_points_added AS DOUBLE) ELSE NULL END) AS target_epa,
            -- OL Pass Protection Metrics
            SUM(CASE WHEN TRY_CAST(pass_rushers_encountered AS DOUBLE) > 0 THEN 1 ELSE 0 END) AS ol_pass_pro_snaps,
            AVG(TRY_CAST(peak_pressure_probability_allowed AS DOUBLE)) AS ol_mean_peak_press_prob,
            AVG(CASE WHEN TRY_CAST(pass_rushers_encountered AS DOUBLE) > 0 THEN CASE WHEN pressure_allowed = true THEN 1.0 ELSE 0.0 END ELSE NULL END) AS ol_pressure_allowed_rate,
            AVG(CASE WHEN TRY_CAST(pass_rushers_encountered AS DOUBLE) > 0 THEN CASE WHEN TRY_CAST(quick_pressure AS DOUBLE) > 0 OR quick_pressure = true THEN 1.0 ELSE 0.0 END ELSE NULL END) AS ol_quick_press_rate,
            AVG(TRY_CAST(time_to_pressure_allowed AS DOUBLE)) AS ol_mean_ttp_allowed,
            -- DL / EDGE Pass Rush & Disruption Metrics
            SUM(CASE WHEN TRY_CAST(player_get_off AS DOUBLE) IS NOT NULL THEN 1 ELSE 0 END) AS dl_rush_snaps,
            AVG(TRY_CAST(player_get_off AS DOUBLE)) AS dl_mean_get_off,
            AVG(TRY_CAST(time_to_pressure AS DOUBLE)) AS dl_mean_ttp,
            SUM(CASE WHEN TRY_CAST(time_to_pressure AS DOUBLE) IS NOT NULL THEN 1 ELSE 0 END) AS dl_pressures,
            SUM(CASE WHEN TRY_CAST(time_to_qb_hurry AS DOUBLE) IS NOT NULL THEN 1 ELSE 0 END) AS dl_hurries,
            SUM(COALESCE(TRY_CAST(sack AS DOUBLE), 0)) AS dl_sacks,
            SUM(COALESCE(TRY_CAST(tackle_for_loss AS DOUBLE), 0)) AS dl_tfls,
            -- Universal / DB Defense Metrics
            SUM(CASE WHEN coverage_assignment IS NOT NULL AND coverage_assignment != 'NA' THEN 1 ELSE 0 END) AS cov_snaps,
            SUM(COALESCE(TRY_CAST(tackle AS DOUBLE), 0)) AS tackles,
            SUM(COALESCE(TRY_CAST(assist AS DOUBLE), 0)) AS assists,
            AVG(TRY_CAST(expected_points_added AS DOUBLE)) AS mean_play_epa
        FROM read_csv_auto('{(RAW_DIR / "player_play.csv").as_posix()}', nullstr='NA')
        GROUP BY nfl_id
    )
    SELECT
        p.*,
        cr.combine_position, cr.combine_height, cr.combine_weight, cr.hand_size, cr.arm_length, cr.wing_span,
        TRY_CAST(cr.ten_yd_split AS DOUBLE) AS ten_yd_split,
        TRY_CAST(cr.forty AS DOUBLE) AS forty,
        TRY_CAST(cr.vertical AS DOUBLE) AS vertical,
        TRY_CAST(cr.broad_jump AS DOUBLE) AS broad_jump,
        TRY_CAST(cr.three_cone AS DOUBLE) AS three_cone,
        TRY_CAST(cr.short_shuttle AS DOUBLE) AS short_shuttle,
        TRY_CAST(cr.bench_reps AS DOUBLE) AS bench_reps,
        TRY_CAST(cr.ngs_athleticism_score AS DOUBLE) AS ngs_athleticism_score,
        TRY_CAST(cr.ngs_college_production_score AS DOUBLE) AS ngs_college_production_score,
        TRY_CAST(cr.ngs_final_score AS DOUBLE) AS ngs_final_score,
        cs.career_offensive_snaps, cs.career_defensive_snaps, cs.career_special_teams_snaps,
        cs.career_games_active, cs.career_games_started,
        cs.ap_all_pro_1st_team, cs.ap_all_pro_2nd_team, cs.pro_bowl_original_ballot,
        pp.* EXCLUDE (nfl_id)
    FROM read_csv_auto('{(RAW_DIR / "players.csv").as_posix()}', nullstr='NA') p
    LEFT JOIN read_csv_auto('{(RAW_DIR / "combine_results.csv").as_posix()}', nullstr='NA') cr USING (nfl_id)
    LEFT JOIN read_csv_auto('{(RAW_DIR / "player_career_successes.csv").as_posix()}', nullstr='NA') cs USING (nfl_id)
    LEFT JOIN pp USING (nfl_id)
    """
    pdf = con.execute(q).df()
    # Normalize career exposure by eligible seasons (2023->3, 2024->2, 2025->1)
    pdf["eligible_seasons"] = (2026 - pdf["draft_year"]).clip(1, 3)
    pdf["career_scrimmage_snaps"] = pdf["career_offensive_snaps"].fillna(0) + pdf["career_defensive_snaps"].fillna(0)
    pdf["snaps_per_season"] = pdf["career_scrimmage_snaps"] / pdf["eligible_seasons"]
    pdf["starts_per_season"] = pdf["career_games_started"].fillna(0) / pdf["eligible_seasons"]
    pdf["start_rate"] = pdf["career_games_started"].fillna(0) / (pdf["eligible_seasons"] * 17.0)
    pdf["yprr"] = pdf["rec_yards_tot"] / pdf["routes_run"].replace(0, np.nan)
    pdf["tprr"] = pdf["targets"] / pdf["routes_run"].replace(0, np.nan)
    pdf["dl_pressure_rate"] = pdf["dl_pressures"] / pdf["dl_rush_snaps"].replace(0, np.nan)
    pdf["draft_pick_num"] = pd.to_numeric(pdf["draft_overall_pick"], errors="coerce").fillna(265.0)
    pdf["log_draft_pick"] = np.log1p(pdf["draft_pick_num"])
    pdf["is_drafted"] = pd.to_numeric(pdf["draft_overall_pick"], errors="coerce").notna().astype(int)

    # Clean 4-cohort position group mapping
    pos_map = {
        "WR": "WR_TE", "TE": "WR_TE", "FB": "WR_TE", "RB": "WR_TE",
        "CB": "DB", "SS": "DB", "FS": "DB", "DB": "DB",
        "T": "OL", "G": "OL", "C": "OL",
        "DT": "DL_EDGE", "DE": "DL_EDGE", "OLB": "DL_EDGE", "NT": "DL_EDGE", "ILB": "DL_EDGE", "MLB": "DL_EDGE",
    }
    pdf["pos_group"] = pdf["nfl_position"].map(pos_map).fillna("OTHER")
    print(f"  Master player outcomes built: {pdf.shape} in {time.time()-t0:.1f}s", flush=True)
    return pdf


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cb = build_combine_kinematics()
    gm = build_game_tracking_kinematics()
    pl_out = build_player_play_outcomes()

    master = pl_out.merge(cb, on="nfl_id", how="left").merge(gm, on="nfl_id", how="left")
    # Compute Combine-to-Game Translation Ratios!
    master["trans_speed_ratio"] = master["gm_s_p99"] / master["sk_s_p99"]
    master["trans_brake_ratio"] = master["gm_abrake_p99"] / master["sk_abrake_p99"]
    master["trans_bend_ratio"] = master["gm_acent_hi_p99"] / master["sk_acent_hi_p99"]
    # Mass-scaled impulse/force metrics (Momentum & Centripetal Force in lb·yd/s^2!)
    w_norm = master["combine_weight"].fillna(master.groupby("pos_group")["combine_weight"].transform("median"))
    master["sk_brake_force"] = w_norm * master["sk_abrake_p99"]
    master["sk_cent_force"] = w_norm * master["sk_acent_hi_p99"]
    master["sk_prop_power_mass"] = w_norm * master["sk_ppos_p99"]
    master["sk_brake_power_mass"] = w_norm * master["sk_pbrake_p99"]

    master.to_parquet(OUT_DIR / "nfl_bdb2027_master.parquet", index=False)
    master.to_csv(OUT_DIR / "nfl_bdb2027_master.csv", index=False)
    print(f"\nSaved master dataset: {master.shape} -> {OUT_DIR / 'nfl_bdb2027_master.parquet'}")


if __name__ == "__main__":
    main()
