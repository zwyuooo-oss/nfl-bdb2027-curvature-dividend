"""Generate 2 ESPN/Next-Gen-Stats Broadcast-Grade 10 Hz Animated GIFs + High-Res Hero Cover PNG.

1. `fig1_puka_vs_hyatt_combine.gif`:
   Side-by-side 10 Hz replay of Puka Nacua (Rd 5 #177, NGS 56, CURV 94.5, 3.22 YPRR) vs
   Jalin Hyatt (Rd 3 #73, 4.40 40, NGS 85, CURV 2.8, 0.75 YPRR) running the EXACT SAME
   unscored 2023 Combine `CURL_ROUTE_RIGHT` drill, with live Centripetal G-force vectors!
2. `fig6_puka_combine_to_sunday.gif`:
   Side-by-side 10 Hz translation proof: Puka Nacua's 2023 Unscored Combine `CURL_ROUTE_RIGHT`
   (Left) next to his iconic 80-yard (+74.7 YACOE, +6.87 EPA) NFL Sunday HITCH catch-and-run
   at NYG (`game_id=2023123107, play_id=2423`) (Right), with synchronized live Centripetal G trace!
"""
from __future__ import annotations

import io
import math
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd
from PIL import Image

RAW_DIR = Path("data/nfl-big-data-bowl-2027")
OUT_DIR = Path("artifacts/charts")

PUKA_ID = 56042
HYATT_ID = 55938


def compute_rep_kinematics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("ts").reset_index(drop=True)
    dt = df["ts"].diff().dt.total_seconds().fillna(0.1).clip(0.05, 0.25)
    ds = df["s"].diff().fillna(0.0)
    ddir = df["dir"].diff().fillna(0.0)
    ddir_wrap = ((ddir + 180.0) % 360.0) - 180.0
    omega = np.abs(ddir_wrap) * (math.pi / 180.0) / dt
    df["a_tan"] = (ds / dt).clip(-12, 12)
    df["a_brake"] = (-df["a_tan"]).clip(0, 12)
    df["a_cent"] = (df["s"] * omega).clip(0, 16)
    # Smooth slightly with 3-frame rolling mean for clean broadcast telemetry visuals
    df["a_cent_sm"] = df["a_cent"].rolling(3, center=True, min_periods=1).mean()
    # Normalize relative coordinates from rep start (x0=0, y0=0)
    df["rx"] = df["x"] - df["x"].iloc[0]
    df["ry"] = df["y"] - df["y"].iloc[0]
    df["t_rel"] = np.arange(len(df)) * 0.1
    return df


def fetch_combine_rep(nfl_id: int, drill_name: str) -> pd.DataFrame:
    con = duckdb.connect()
    q = f"""
    SELECT event_id, TRY_CAST(time AS TIMESTAMP) AS ts, x, y, s, a, dir
    FROM read_csv_auto('{(RAW_DIR / "combine_tracking.csv").as_posix()}', nullstr='NA')
    WHERE entity_type='PLAYER' AND nfl_id={nfl_id} AND drill_name='{drill_name}'
    ORDER BY event_id, ts
    """
    df = con.execute(q).df()
    # Pick the longest clean rep
    best_ev = df.groupby("event_id").size().idxmax()
    rep = df[df["event_id"] == best_ev].copy()
    rep = compute_rep_kinematics(rep)
    # Trim leading standing frames (before player reaches 1.2 yd/s)
    move_idx = rep.index[rep["s"] >= 1.2]
    if len(move_idx) > 0:
        start_i = max(0, int(move_idx[0]) - 2)
        rep = rep.iloc[start_i:].reset_index(drop=True)
        rep["rx"] = rep["x"] - rep["x"].iloc[0]
        rep["ry"] = rep["y"] - rep["y"].iloc[0]
        rep["t_rel"] = np.arange(len(rep)) * 0.1
    return rep


def fetch_sunday_play(game_id: int, play_id: int, nfl_id: int) -> pd.DataFrame:
    con = duckdb.connect()
    q = f"""
    SELECT TRY_CAST(time AS TIMESTAMP) AS ts, x, y, s, a, o, dir, event
    FROM read_csv_auto('{(RAW_DIR / "game_tracking_2023.csv").as_posix()}', nullstr='NA')
    WHERE game_id={game_id} AND play_id={play_id} AND nfl_id={nfl_id}
    ORDER BY ts
    """
    df = con.execute(q).df()
    df = compute_rep_kinematics(df)
    # Start 3 frames before ball_snap
    snap_idx = df.index[df["event"] == "ball_snap"]
    if len(snap_idx) > 0:
        df = df.iloc[max(0, int(snap_idx[0]) - 2):].reset_index(drop=True)
        df["t_rel"] = np.arange(len(df)) * 0.1
    return df


def render_frame_to_pil(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    plt.close(fig)
    return im


def make_fig1_puka_vs_hyatt():
    puka = fetch_combine_rep(PUKA_ID, "CURL_ROUTE_RIGHT")
    hyatt = fetch_combine_rep(HYATT_ID, "CURL_ROUTE_RIGHT")
    print(f"Fig1 Combine CURL_ROUTE_RIGHT: Puka {len(puka)} frames (max a_cent={puka['a_cent'].max():.2f}), Hyatt {len(hyatt)} frames (max a_cent={hyatt['a_cent'].max():.2f})")

    n_frames = max(len(puka), len(hyatt))
    # Bounds across both normalized trajectories
    x_min = min(puka["rx"].min(), hyatt["rx"].min()) - 2.5
    x_max = max(puka["rx"].max(), hyatt["rx"].max()) + 2.5
    y_min = min(puka["ry"].min(), hyatt["ry"].min()) - 2.5
    y_max = max(puka["ry"].max(), hyatt["ry"].max()) + 2.5
    t_max = max(puka["t_rel"].max(), hyatt["t_rel"].max()) + 0.2

    frames_pil = []
    step = 1  # smooth 10 Hz!
    for f in range(2, n_frames + 1, step):
        fig = plt.figure(figsize=(11.2, 6.2), facecolor="#0B1220")
        gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 1.0], hspace=0.28, wspace=0.14)
        ax_l = fig.add_subplot(gs[0, 0])
        ax_r = fig.add_subplot(gs[0, 1])
        ax_b = fig.add_subplot(gs[1, :])

        for ax, rep, title, sub, accent in [
            (
                ax_l, puka,
                "PUKA NACUA (Rd 5 #177 • CURV 94.5)",
                "Skipped 40 | NGS Athl: 56 → NFL: 3.22 YPRR, +1.31 YACOE",
                "#14B8A6",
            ),
            (
                ax_r, hyatt,
                "JALIN HYATT (Rd 3 #73 • CURV 2.8)",
                "4.40 Forty | NGS Athl: 85 → NFL: 0.75 YPRR, −1.56 YACOE",
                "#F87171",
            ),
        ]:
            ax.set_facecolor("#11261E")
            # Draw subtle yard-grid lines
            for gx in np.arange(math.floor(x_min), math.ceil(x_max) + 1, 2.5):
                ax.axvline(gx, color="#1F4034", lw=0.7, zorder=0)
            for gy in np.arange(math.floor(y_min), math.ceil(y_max) + 1, 2.5):
                ax.axhline(gy, color="#1F4034", lw=0.7, zorder=0)

            k = min(f, len(rep))
            sub_r = rep.iloc[:k]
            # Faint full ghost path
            ax.plot(rep["rx"], rep["ry"], color="#335C4C", lw=1.6, ls="--", alpha=0.55, zorder=1)
            # Live path colored by instantaneous Centripetal G-force!
            if k >= 2:
                pts = np.array([sub_r["rx"].values, sub_r["ry"].values]).T.reshape(-1, 1, 2)
                segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
                lc = LineCollection(segs, cmap="plasma", norm=plt.Normalize(0, 9.0), linewidth=4.2, zorder=3)
                lc.set_array(sub_r["a_cent_sm"].values[:-1])
                ax.add_collection(lc)

            cx, cy = sub_r["rx"].iloc[-1], sub_r["ry"].iloc[-1]
            cur_g = sub_r["a_cent_sm"].iloc[-1]
            cur_s = sub_r["s"].iloc[-1]
            ax.scatter([cx], [cy], s=140, color=accent, edgecolor="white", lw=2.0, zorder=5)
            ax.text(
                0.03, 0.94,
                f"Speed: {cur_s:4.1f} yd/s  |  Turn G: {cur_g:4.1f} yd/s²",
                transform=ax.transAxes, va="top", color="white", fontsize=9.2, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#0B1220", edgecolor=accent, alpha=0.88),
            )
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_title(title, color=accent, fontsize=11.5, fontweight="bold", pad=14)
            ax.text(0.5, 1.01, sub, transform=ax.transAxes, ha="center", va="bottom", color="#CBD5E1", fontsize=8.3)
            ax.tick_params(colors="#64748B", labelsize=7.5)
            ax.set_xlabel("Relative Drill Yards (X)", color="#94A3B8", fontsize=8.2)
            ax.set_ylabel("Relative Yards (Y)", color="#94A3B8", fontsize=8.2)

        # Bottom synchronized telemetry trace: Instantaneous Centripetal Turning G-Force (yd/s²)
        ax_b.set_facecolor("#111827")
        kp, kh = min(f, len(puka)), min(f, len(hyatt))
        ax_b.plot(puka["t_rel"].iloc[:kp], puka["a_cent_sm"].iloc[:kp], color="#14B8A6", lw=2.6, label=f"Puka Nacua (Peak {puka['a_cent_sm'].iloc[:kp].max():.1f} yd/s²)")
        ax_b.plot(hyatt["t_rel"].iloc[:kh], hyatt["a_cent_sm"].iloc[:kh], color="#F87171", lw=2.4, ls="--", label=f"Jalin Hyatt (Peak {hyatt['a_cent_sm'].iloc[:kh].max():.1f} yd/s²)")
        ax_b.fill_between(puka["t_rel"].iloc[:kp], 0, puka["a_cent_sm"].iloc[:kp], color="#14B8A6", alpha=0.14)
        ax_b.set_xlim(0, t_max)
        ax_b.set_ylim(0, max(puka["a_cent_sm"].max(), hyatt["a_cent_sm"].max()) + 1.5)
        ax_b.set_xlabel("Elapsed Combine Drill Time (seconds @ 10 Hz)", color="#CBD5E1", fontsize=9)
        ax_b.set_ylabel("Centripetal G (yd/s²)", color="#CBD5E1", fontsize=9)
        ax_b.tick_params(colors="#94A3B8", labelsize=8)
        ax_b.grid(color="#1F2937", alpha=0.9)
        ax_b.legend(loc="upper right", facecolor="#0B1220", edgecolor="#334155", labelcolor="white", fontsize=8.8)

        fig.suptitle("Same Unscored 2023 Combine Curl Route (10 Hz Sensor Replay): Curvature Dividend vs. Track-Star Trap", color="white", fontsize=12.8, fontweight="bold", y=0.97)
        plt.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.10)
        im = render_frame_to_pil(fig)
        frames_pil.append(im)

    # Save last sharp frame as high-res cover image PNG + hold final frame cleanly in GIF!
    frames_pil[-1].save(OUT_DIR / "fig1_puka_vs_hyatt_keyframe.png")
    durations = [100] * (len(frames_pil) - 1) + [1800]
    frames_pil[0].save(
        OUT_DIR / "fig1_puka_vs_hyatt_combine.gif",
        save_all=True,
        append_images=frames_pil[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    sz_mb = (OUT_DIR / "fig1_puka_vs_hyatt_combine.gif").stat().st_size / (1024 * 1024)
    print(f"Saved fig1_puka_vs_hyatt_combine.gif ({len(frames_pil)} frames, {sz_mb:.2f} MB)")


def make_fig6_puka_combine_to_sunday():
    cb = fetch_combine_rep(PUKA_ID, "CURL_ROUTE_RIGHT")
    gm = fetch_sunday_play(2023123107, 2423, PUKA_ID)
    # Trim Sunday play at end of play (tackle / out_of_bounds)
    end_idx = gm.index[gm["event"].isin(["out_of_bounds", "tackle", "touchdown"])]
    if len(end_idx) > 0:
        gm = gm.iloc[: int(end_idx[0]) + 3].reset_index(drop=True)
    print(f"Fig6 Combine->Sunday: Combine {len(cb)} frames vs Sunday 80-yd Hitch {len(gm)} frames (max Sunday a_cent={gm['a_cent'].max():.2f}, max speed={gm['s'].max():.2f})")

    # Map both onto 45 synchronized animation steps so both plays finish together cleanly!
    n_steps = 44
    frames_pil = []
    for st in range(1, n_steps + 1):
        frac = st / n_steps
        kc = max(2, int(round(frac * len(cb))))
        kg = max(2, int(round(frac * len(gm))))

        fig = plt.figure(figsize=(11.4, 5.8), facecolor="#0B1220")
        gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 1.0], hspace=0.30, wspace=0.16)
        ax_c = fig.add_subplot(gs[0, 0])
        ax_g = fig.add_subplot(gs[0, 1])
        ax_b = fig.add_subplot(gs[1, :])

        # LEFT: 2023 Combine Unscored Curl Route
        ax_c.set_facecolor("#11261E")
        sub_c = cb.iloc[:kc]
        ax_c.plot(cb["rx"], cb["ry"], color="#335C4C", lw=1.6, ls="--", alpha=0.55)
        pts_c = np.array([sub_c["rx"].values, sub_c["ry"].values]).T.reshape(-1, 1, 2)
        lc_c = LineCollection(np.concatenate([pts_c[:-1], pts_c[1:]], axis=1), cmap="plasma", norm=plt.Normalize(0, 9.0), linewidth=4.2)
        lc_c.set_array(sub_c["a_cent_sm"].values[:-1])
        ax_c.add_collection(lc_c)
        ax_c.scatter([sub_c["rx"].iloc[-1]], [sub_c["ry"].iloc[-1]], s=140, color="#14B8A6", edgecolor="white", lw=2.0, zorder=5)
        ax_c.set_xlim(cb["rx"].min() - 2, cb["rx"].max() + 2)
        ax_c.set_ylim(cb["ry"].min() - 2, cb["ry"].max() + 2)
        ax_c.set_title("INDIANAPOLIS COMBINE (Unscored Curl Drill)", color="#14B8A6", fontsize=11, fontweight="bold")
        ax_c.text(0.03, 0.93, f"Turn G: {sub_c['a_cent_sm'].iloc[-1]:4.1f} yd/s² | Speed: {sub_c['s'].iloc[-1]:4.1f} yd/s", transform=ax_c.transAxes, va="top", color="white", fontsize=8.8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="#0B1220", edgecolor="#14B8A6"))
        ax_c.tick_params(colors="#64748B", labelsize=7.5)
        ax_c.set_xlabel("Combine Relative X (yd)", color="#94A3B8", fontsize=8.2)
        ax_c.set_ylabel("Combine Relative Y (yd)", color="#94A3B8", fontsize=8.2)

        # RIGHT: NFL Sunday 80-Yd Hitch Catch-and-Run (LA @ NYG, Dec 31, 2023)
        ax_g.set_facecolor("#11261E")
        for yd in range(10, 111, 10):
            ax_g.axvline(yd, color="#234B3C", lw=1.0, zorder=0)
        ax_g.axhline(0, color="#64748B", lw=1.2)
        ax_g.axhline(53.3, color="#64748B", lw=1.2)
        sub_g = gm.iloc[:kg]
        ax_g.plot(gm["x"], gm["y"], color="#335C4C", lw=1.6, ls="--", alpha=0.55)
        pts_g = np.array([sub_g["x"].values, sub_g["y"].values]).T.reshape(-1, 1, 2)
        lc_g = LineCollection(np.concatenate([pts_g[:-1], pts_g[1:]], axis=1), cmap="plasma", norm=plt.Normalize(0, 9.0), linewidth=4.2)
        lc_g.set_array(sub_g["a_cent_sm"].values[:-1])
        ax_g.add_collection(lc_g)
        ax_g.scatter([sub_g["x"].iloc[-1]], [sub_g["y"].iloc[-1]], s=140, color="#F59E0B", edgecolor="white", lw=2.0, zorder=5)
        # Mark catch frame once reached
        catch_rows = sub_g[sub_g["event"] == "pass_outcome_caught"]
        if len(catch_rows) > 0:
            ax_g.scatter([catch_rows["x"].iloc[0]], [catch_rows["y"].iloc[0]], s=110, marker="*", color="#FDE047", zorder=6)
            ax_g.text(catch_rows["x"].iloc[0], catch_rows["y"].iloc[0] - 4.2, "CATCH\n(+74.7 YACOE)", color="#FDE047", fontsize=7.8, fontweight="bold", ha="center")
        ax_g.set_xlim(max(0, gm["x"].min() - 5), min(120, gm["x"].max() + 5))
        ax_g.set_ylim(0, 53.3)
        ax_g.set_title("NFL SUNDAY: 80-Yd Hitch (+74.7 YACOE, +6.87 EPA)", color="#F59E0B", fontsize=11, fontweight="bold")
        ax_g.text(0.03, 0.93, f"Turn G: {sub_g['a_cent_sm'].iloc[-1]:4.1f} yd/s² | Speed: {sub_g['s'].iloc[-1]:4.1f} yd/s", transform=ax_g.transAxes, va="top", color="white", fontsize=8.8, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="#0B1220", edgecolor="#F59E0B"))
        ax_g.tick_params(colors="#64748B", labelsize=7.5)
        ax_g.set_xlabel("NFL Field Yard Line (X)", color="#94A3B8", fontsize=8.2)
        ax_g.set_ylabel("Field Width (Y, 0–53.3 yd)", color="#94A3B8", fontsize=8.2)

        # BOTTOM: Normalized-Progress Centripetal G Comparison
        ax_b.set_facecolor("#111827")
        pc_x = np.linspace(0, 100 * frac, kc)
        pg_x = np.linspace(0, 100 * frac, kg)
        ax_b.plot(pc_x, sub_c["a_cent_sm"].values, color="#14B8A6", lw=2.5, label=f"Combine Curl Drill (Peak {sub_c['a_cent_sm'].max():.1f} yd/s²)")
        ax_b.plot(pg_x, sub_g["a_cent_sm"].values, color="#F59E0B", lw=2.5, label=f"NFL Sunday 80-Yd Hitch (Peak {sub_g['a_cent_sm'].max():.1f} yd/s²)")
        ax_b.set_xlim(0, 100)
        ax_b.set_ylim(0, max(cb["a_cent_sm"].max(), gm["a_cent_sm"].max()) + 1.5)
        ax_b.set_xlabel("Rep / Play Progress (%)", color="#CBD5E1", fontsize=9)
        ax_b.set_ylabel("Centripetal G (yd/s²)", color="#CBD5E1", fontsize=9)
        ax_b.tick_params(colors="#94A3B8", labelsize=8)
        ax_b.grid(color="#1F2937", alpha=0.9)
        ax_b.legend(loc="upper right", facecolor="#0B1220", edgecolor="#334155", labelcolor="white", fontsize=8.8)

        fig.suptitle("From Indianapolis to Sunday: Puka Nacua's High-G Route Break Translates Directly Into +74.7 YACOE", color="white", fontsize=12.5, fontweight="bold", y=0.97)
        plt.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.10)
        frames_pil.append(render_frame_to_pil(fig))

    frames_pil[-1].save(OUT_DIR / "fig6_puka_sunday_keyframe.png")
    durations = [110] * (len(frames_pil) - 1) + [1800]
    frames_pil[0].save(
        OUT_DIR / "fig6_puka_combine_to_sunday.gif",
        save_all=True,
        append_images=frames_pil[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    sz_mb = (OUT_DIR / "fig6_puka_combine_to_sunday.gif").stat().st_size / (1024 * 1024)
    print(f"Saved fig6_puka_combine_to_sunday.gif ({len(frames_pil)} frames, {sz_mb:.2f} MB)")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_puka_vs_hyatt()
    make_fig6_puka_combine_to_sunday()


if __name__ == "__main__":
    main()
