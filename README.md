# 🏈 The Curvature Dividend — NFL Big Data Bowl 2027 (Open Track)

[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Data Scale](https://img.shields.io/badge/10%20Hz%20Tracking-23.1M%20Frames-0f172a.svg)](#key-findings)
[![Public Kaggle Notebook](https://img.shields.io/badge/Kaggle-Public%20Notebook-20beff.svg)](https://www.kaggle.com/code/zwyuoo/nfl-bdb2027-curvature-dividend)

**Official Submission for Kaggle *NFL Big Data Bowl 2027 (Open Track)***  
- **Public Reproducible Kaggle Notebook:** https://www.kaggle.com/code/zwyuoo/nfl-bdb2027-curvature-dividend
- **Competition Writeup (≤2,000 words, 6 Figures + 1 Table):** [`deliverables/bdb2027_writeup.md`](deliverables/bdb2027_writeup.md)

![Puka Nacua vs Jalin Hyatt 2023 Combine Curl Route](artifacts/charts/fig1_puka_vs_hyatt_combine.gif)

---

## Key Verified Findings (23.1M 10 Hz Tracking Frames, 2023–2025)

1. **The Stopwatch Paradox (`n = 489` tracked NFL players):** Controlling for exact `nfl_position`, weight, and draft slot, both the **40-yard dash (`r = −0.002, p = 0.961`)** and **official NGS Athleticism Score (`r = −0.007, p = 0.894`)** retain zero residual predictive value for NFL regular-season snaps.
2. **The Curvature Dividend (`CURV` Index — 100% Coverage Across All 510 Prospects):** Using true 2D vector decomposition ($a_{\text{cent}} = s \cdot |\Delta\theta/\Delta t|$, $a_{\text{brake}} = -\Delta s/\Delta t$, $a_{\text{pos}} = \Delta s/\Delta t$) of **unscored Combine position skill drills**, our zero-parameter `CURV` score translates directly to NFL Sunday cutting G-force (**`r = +0.207, p < 0.0001`**) and predicts NFL snaps/season (**`r = +0.138, p = 0.0054`**) **beyond exact position, weight, draft pick, 40-yard dash, and official NGS Athleticism** — positive in all three draft classes (`2023: +0.211`, `2024: +0.161`, `2025: +0.198`).
3. **2.06× Late-Round Starter Hit Rate (`Pick ≥ 105, n = 328`):** High-`CURV (≥70)` Day 3 & UDFA prospects average **183.2 snaps/season** and a **21.1% starter rate** vs **106.5 snaps/season** and **10.2%** for low-`CURV (≤30)` peers.
4. **Position-Specific Breakthroughs:**
   - **Pure WR (`n = 85`):** Route-Break Centripetal G predicts YACOE (**`r = +0.298, p = 0.0056`**) and YPRR (**`r = +0.253, p = 0.0193`**), flipping the sign of 40-yard peak speed (`r = −0.368`) and NGS Athleticism (`r = −0.341`). Highlight: **Puka Nacua** (skipped 40, NGS 56, **`CURV 94.5`** → `3.22 YPRR`) vs **Jalin Hyatt** (`4.40` forty, NGS 85, **`CURV 2.8`** → `0.75 YPRR`).
   - **OL (`n = 103`):** Pull-Drill Braking predicts NFL snaps (**`r = +0.257, p = 0.0088`**) and starter rate (**`r = +0.238, p = 0.0156`**); Pass-Pro Mirror Speed reduces pressure allowed (**`r = −0.207, p = 0.0357`**).
   - **DL/EDGE (`n = 110`):** Skill-Drill Centripetal G drives NFL pressure rate (**`r = +0.237, p = 0.0128`**; temporal CV `OOF R² = 0.107` vs `0.012` traditional).
   - **DB (`n = 74`):** Skill-Drill Centripetal G drives Sunday Cutting G (**`r = +0.440, p = 0.0001`**) and Cutting Speed (**`r = +0.432, p = 0.0001`**).

---

## Reproducibility

```bash
uv sync
# Place Kaggle NFL Big Data Bowl 2027 CSVs inside data/nfl-big-data-bowl-2027/
python src/extract_biomechanics.py     # Crunches all 23.1M 10 Hz rows via DuckDB + Polars
python src/audit_pure_positions.py     # Strict within-position & drill-family audit
python src/model_and_validate.py       # CURV Index, 3,000-resample Bootstrap CIs, 3-Fold Temporal CV
python src/make_charts.py              # 4 publication 300-DPI figures
python src/make_animations.py          # 2 broadcast 10 Hz animated GIFs
python src/build_kaggle_notebook.py    # Executes & validates public Kaggle Notebook
```
