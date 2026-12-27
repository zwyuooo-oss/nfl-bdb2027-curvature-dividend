"""Deep EDA of NFL Big Data Bowl 2027: schemas, Combine drills, targets, and game-tracking events."""
from __future__ import annotations

import duckdb

con = duckdb.connect()
d = "data/nfl-big-data-bowl-2027"

for f in ("player_career_successes.csv", "player_play.csv", "players.csv"):
    print(f"\n=== {f} ===")
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{d}/{f}')").fetchall()]
    print(f"Columns ({len(cols)}): {cols}")
    print(con.execute(f"SELECT * FROM read_csv_auto('{d}/{f}') LIMIT 4").df().to_string(index=False))

print("\n=== COMBINE TRACKING: drill_type x drill_name x entity_type ===")
q_drills = f"""
SELECT drill_type, drill_name, entity_type,
       COUNT(*) AS frames,
       COUNT(DISTINCT nfl_id) AS players,
       COUNT(DISTINCT event_id) AS reps
FROM read_csv_auto('{d}/combine_tracking.csv')
GROUP BY 1, 2, 3
ORDER BY drill_type, players DESC, frames DESC
"""
print(con.execute(q_drills).df().to_string(index=False))

print("\n=== COMBINE TRACKING: Position x drill_type coverage ===")
q_pos = f"""
SELECT c.drill_type, p.nfl_position, COUNT(DISTINCT c.nfl_id) AS players
FROM read_csv_auto('{d}/combine_tracking.csv') c
JOIN read_csv_auto('{d}/players.csv') p USING (nfl_id)
WHERE c.entity_type = 'PLAYER'
GROUP BY 1, 2
ORDER BY 1, players DESC
"""
print(con.execute(q_pos).df().to_string(index=False))

print("\n=== PLAYER PLAY: Columns summary & non-null rates ===")
q_pp = f"""
SELECT COUNT(*) AS rows,
       COUNT(DISTINCT nfl_id) AS players,
       COUNT(DISTINCT game_id || '_' || play_id) AS plays
FROM read_csv_auto('{d}/player_play.csv')
"""
print(con.execute(q_pp).df().to_string(index=False))

print("\n=== GAME TRACKING EVENTS (2023-2025 sample) ===")
q_ev = f"""
SELECT event, COUNT(*) AS n
FROM read_csv_auto('{d}/game_tracking_2023.csv')
WHERE event IS NOT NULL AND event != 'NA'
GROUP BY 1 ORDER BY n DESC LIMIT 25
"""
print(con.execute(q_ev).df().to_string(index=False))

print("\n=== CAREER SUCCESSES SUMMARY BY POSITION GROUP ===")
q_cs = f"""
SELECT p.draft_year,
       COUNT(*) AS n_players,
       COUNT(DISTINCT ct.nfl_id) AS has_combine_track,
       COUNT(DISTINCT pp.nfl_id) AS has_player_play
FROM read_csv_auto('{d}/players.csv') p
LEFT JOIN (SELECT DISTINCT nfl_id FROM read_csv_auto('{d}/combine_tracking.csv') WHERE entity_type='PLAYER') ct USING (nfl_id)
LEFT JOIN (SELECT DISTINCT nfl_id FROM read_csv_auto('{d}/player_play.csv')) pp USING (nfl_id)
GROUP BY 1 ORDER BY 1
"""
print(con.execute(q_cs).df().to_string(index=False))
