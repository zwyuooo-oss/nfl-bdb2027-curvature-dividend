"""Unzip NFL Big Data Bowl 2027 dataset and run fast DuckDB/Polars schema & overlap audit."""
from __future__ import annotations

import zipfile
from pathlib import Path

import duckdb
import pandas as pd

DATA_DIR = Path("data")
ZIP_PATH = DATA_DIR / "nfl-big-data-bowl-2027.zip"


def unzip_if_needed() -> Path:
    # Check if already extracted
    csvs = list(DATA_DIR.rglob("combine_tracking.csv"))
    if not csvs and ZIP_PATH.exists():
        print(f"Extracting {ZIP_PATH}...", flush=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(DATA_DIR)
        csvs = list(DATA_DIR.rglob("combine_tracking.csv"))
    assert csvs, f"Could not find combine_tracking.csv under {DATA_DIR}"
    return csvs[0].parent


def main():
    raw_dir = unzip_if_needed()
    print(f"Dataset directory: {raw_dir.resolve()}\n")
    con = duckdb.connect()

    files = sorted(raw_dir.glob("*.csv"))
    for f in files:
        sz_mb = f.stat().st_size / (1024 * 1024)
        cnt = con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{f.as_posix()}')").fetchone()[0]
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{f.as_posix()}')").fetchall()]
        print(f"=== {f.name:30s} | {sz_mb:7.1f} MB | {cnt:10,d} rows ===")
        print(f"  Columns ({len(cols)}): {cols}")
        sample = con.execute(f"SELECT * FROM read_csv_auto('{f.as_posix()}') LIMIT 3").df()
        print(sample.to_string(index=False))
        print()

    # Key overlap audit
    print("=== CROSS-TABLE PLAYER (nfl_id) OVERLAP ===")
    for name in ("players.csv", "combine_results.csv", "combine_tracking.csv", "player_career_successes.csv", "player_play.csv", "game_tracking_2023.csv", "game_tracking_2024.csv", "game_tracking_2025.csv"):
        p = raw_dir / name
        if not p.exists():
            continue
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{p.as_posix()}')").fetchall()]
        id_col = next((c for c in cols if c.lower() in ("nfl_id", "nflid", "player_id")), None)
        if id_col:
            n_u = con.execute(f"SELECT COUNT(DISTINCT {id_col}) FROM read_csv_auto('{p.as_posix()}')").fetchone()[0]
            print(f"  {name:30s} ({id_col}): {n_u:,} unique players")

    # Inspect combine_tracking drills & positions
    ct = (raw_dir / "combine_tracking.csv").as_posix()
    pl = (raw_dir / "players.csv").as_posix()
    ct_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{ct}')").fetchall()]
    drill_col = next((c for c in ct_cols if "drill" in c.lower() or "event" in c.lower()), None)
    print(f"\n=== COMBINE TRACKING DRILLS (col={drill_col}) ===")
    if drill_col:
        id_col = next((c for c in ct_cols if c.lower() in ("nfl_id", "nflid")), ct_cols[0])
        q = f"""
        SELECT {drill_col} AS drill, COUNT(*) AS frames, COUNT(DISTINCT {id_col}) AS players
        FROM read_csv_auto('{ct}')
        GROUP BY 1 ORDER BY players DESC, frames DESC
        """
        print(con.execute(q).df().to_string(index=False))

    # Inspect players positions & combine years
    pl_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{pl}')").fetchall()]
    print(f"\n=== PLAYERS SUMMARY ===")
    for col in pl_cols:
        if any(k in col.lower() for k in ("pos", "season", "year", "draft", "combine")):
            df_c = con.execute(f"SELECT {col}, COUNT(*) AS n FROM read_csv_auto('{pl}') GROUP BY 1 ORDER BY n DESC LIMIT 20").df()
            print(f"\n-- {col} --")
            print(df_c.to_string(index=False))


if __name__ == "__main__":
    main()
