# The Curvature Dividend: Unscored 10 Hz Combine Skill-Drill Physics Outperform Linear Speed and Official NGS Athleticism on NFL Sundays

**Track:** Open Track | **Public Notebook:** https://www.kaggle.com/code/zwyuoo/nfl-bdb2027-curvature-dividend | **Open-Source Code (MIT):** https://github.com/zwyuooo-oss/nfl-bdb2027-curvature-dividend

---

## 1. Motivation: The Scouting Blind Spot in Plain Sight

NFL draft evaluation still revolves around the 40-yard dash and composite athletic grades, yet scouting faces two growing blind spots across the 2023–2025 classes (`510` tracked prospects):

1. **The Testing Opt-Out Crisis:** **18% skipped the 40-yard dash** and **67%–69% skipped the 3-Cone and Short Shuttle**, leaving traditional agility boards mostly blank.
2. **Market Overpricing of Linear Speed:** Controlling for exact `nfl_position`, weight, and draft slot across all `489` players with ≥20 tracked NFL plays, **both the 40-yard dash (`r = −0.002, p = 0.961`) and official `ngs_athleticism_score` (`r = −0.007, p = 0.894`) retain zero residual predictive power for NFL snaps per season**.

Meanwhile, **100% of prospects (`510/510`) perform unscored, un-timed position skill drills (`SKILL_DRILLS_WR / DB / OL / DL / TE`) while wearing 10 Hz NGS shoulder-pad sensors**. Scouts judge these drills strictly by eye. By decomposing **23.1 million 10 Hz tracking rows** (`463,189` Combine frames + `22,654,290` regular-season frames across 2023–2025) into true **2D physical vectors**, we uncover **The Curvature Dividend**: centripetal turning G-force and controlled braking in unscored skill drills transfer directly to NFL Sundays, predict on-field production across all four major position cohorts, and **double the starter hit rate on Day 3 and undrafted prospects**.

![Figure 1: Puka Nacua vs. Jalin Hyatt on the Same 2023 Unscored Combine Curl Route](https://raw.githubusercontent.com/zwyuooo-oss/nfl-bdb2027-curvature-dividend/main/artifacts/charts/fig1_puka_vs_hyatt_combine.gif)
*Figure 1: 10 Hz sensor replay of the exact same unscored 2023 Combine `CURL_ROUTE_RIGHT`. Puka Nacua (Rd 5 #177, skipped 40, NGS 56, CURV 94.5) holds a dual-peak 7.6 yd/s² turn and reaches 3.22 YPRR (+1.31 YACOE). Jalin Hyatt (Rd 3 #73, 4.40 forty, NGS 85, CURV 2.8) drops to 0.8 yd/s² mid-break (0.75 YPRR, −1.56 YACOE).*

---

## 2. Methodology: 2D Vector Decomposition & The Zero-Parameter `CURV` Index

Raw NGS acceleration `a` is strictly non-negative, conflating forward burst with hard braking or edge bend. Within each Combine drill rep (`entity_type == 'PLAYER'`) and every active regular-season frame ($s \ge 0.5\text{ yd/s}$, $\Delta t \approx 0.1\text{ s}$), we compute true orthogonal physical vectors:

- **Tangential Acceleration** ($a_{\text{tan}} = \Delta s/\Delta t$): separates **propulsion** ($a_{\text{pos}} = \max(a_{\text{tan}}, 0)$) from **braking deceleration** ($a_{\text{brake}} = \max(-a_{\text{tan}}, 0)$).
- **Centripetal Turning G-Force** ($a_{\text{cent}} = s \cdot |\Delta\theta/\Delta t|$ in $\text{yd/s}^2$, wrapped shortest `dir` change): quantifies sharp bending *at speed* ($s \ge 3\text{ yd/s}$).
- **Mechanical Braking Power** ($P_{\text{brake}} = s \cdot a_{\text{brake}}$): kinetic energy absorption into breaks and blocks.

To eliminate overfitting, we build a transparent, **zero-outcome-fitted** scouting grade — the **CURV Index (Combine Unscored Rotational & Vector Score, 0–100)** — standardized strictly within fine position cohorts (`WR`, `TE`, `OT`, `IOL`, `EDGE`, `DT`, `CB`, `S`):

$$\text{CURV}_z = 0.45 \cdot Z_{\text{Bend}}(a_{\text{cent}}) + 0.30 \cdot Z_{\text{Brake}}(P_{\text{brake}}, a_{\text{brake}}) + 0.25 \cdot Z_{\text{Burst}}(a_{\text{pos}})$$

All claims are audited via **3,000-resample Bootstrap 95% CIs** controlling strictly for exact `nfl_position` dummies, `combine_weight`, and `log(draft_pick)` (zero WR-vs-TE or DT-vs-EDGE confounding), plus **3-Fold Leave-One-Draft-Year-Out temporal CV** (`2023`, `2024`, `2025`).

---

## 3. League-Wide Discovery: The Stopwatch Paradox & Late-Round Multiplier

Across all `489` tracked NFL players (`408` with complete 40-yard and NGS records), Figure 2 reveals three structural market inefficiencies:

- **Sunday Translation Beyond the Stopwatch:** Even after controlling for exact `nfl_position`, weight, draft pick, 40-yard dash, and official `ngs_athleticism_score`, `CURV` predicts **NFL Sunday cutting G-force** (`r = +0.207 [95% CI: +0.102, +0.303], p < 0.0001`), and unscored skill-drill braking power translates directly to Sunday braking (`r = +0.149, p = 0.0026`). Official `ngs_athleticism_score` has zero positive partial signal for Sunday cutting (`r = −0.091`) or braking (`r = −0.063`).
- **Residual Career Value:** Beyond exact position, weight, draft pick, 40-yard dash, and NGS score, `CURV` significantly predicts **regular-season snaps/season (`r = +0.138 [+0.049, +0.225], p = 0.0054`)**, powered by Combine propulsion (`r = +0.147, p = 0.0030`) and centripetal G (`r = +0.124, p = 0.0119`).
- **2.06× Day 3 Starter Hit Rate:** Top-quartile `CURV` prospects (`Q4`) average **344.4 snaps/season (`+43.6` over draft expectation, `28.4%` start rate)** versus **235.5 snaps (`−27.4`, `18.7%` starts)** in `Q1`. Among **Day 3 & UDFA prospects (`Pick ≥ 105, n = 328`)**, high-`CURV (≥70)` players average **183.2 snaps/season** and a **21.1% starter rate** (≥25% starts) versus **106.5 snaps** and **10.2%** for low-`CURV (≤30)` peers (**+72% snaps, 2.06× starter rate**).

![Figure 2: The Curvature Dividend vs. The Stopwatch Paradox & Day 3 Sleeper Lift](https://raw.githubusercontent.com/zwyuooo-oss/nfl-bdb2027-curvature-dividend/main/artifacts/charts/fig2_paradox_and_curv_lift.png)
*Figure 2: (A) Bootstrap 95% CI partial correlations across all four cohorts vs. zero/negative residual value for 40-yard speed and NGS Athleticism. (B) High-CURV Day 3 & UDFA picks double the NFL starter hit rate.*

---

## 4. Position-Specific Findings: Wideouts, Trenches & Secondary

### Pure Wide Receivers (`WR`, `n = 85`, ≥50 Routes): A 0.64 Correlation Swing
Controlling for weight and draft pick within pure WRs (Figure 3):
- **The Track-Star Trap:** Higher 40-yard peak speed (`r = −0.368 [−0.553, −0.171], p = 0.0011`) and official `ngs_athleticism_score` (`r = −0.341, p = 0.0014` on YACOE; `r = −0.283, p = 0.0087` on YPRR) *negatively* predict NFL WR efficiency after draft slot — teams overpay for linear speedsters like **Jalin Hyatt** (`4.40`, `NGS 85`, `CURV 2.8` → `0.75 YPRR`), **Xavier Legette** (Rd 1 #32, `NGS 84`, `CURV 11.9` → `1.05 YPRR`), and **Dont'e Thornton** (`4.30`, `NGS 88`, `CURV 39.2` → `0.70 YPRR`).
- **The Curvature Dividend:** Unscored Combine **Route-Break Centripetal G** positively predicts **YACOE (`r = +0.298 [+0.058, +0.487], p = 0.0056`)**, while Combine centripetal G predicts **YPRR (`r = +0.253, p = 0.0193`)**, **TPRR (`r = +0.244, p = 0.0245`)**, and **Snaps/Season (`r = +0.253, p = 0.0195`; Gauntlet speed `r = +0.263, p = 0.0151`)** — spotlighting late-round gems **Puka Nacua** (Rd 5 #177, skipped 40, `NGS 56`, `CURV 94.5` → `3.22 YPRR, +1.31 YACOE`), **Kayshon Boutte** (Rd 6, `CURV 84.0`), **Demario Douglas** (Rd 6, `CURV 98.0`), and 2025 7th-rounder **Tez Johnson** (`CURV 93.9`, `+385` rookie snaps over expected).

![Figure 3: Pure Wide Receivers — The Track-Star Trap vs. The Curvature Dividend](https://raw.githubusercontent.com/zwyuooo-oss/nfl-bdb2027-curvature-dividend/main/artifacts/charts/fig3_wr_track_star_trap.png)
*Figure 3: Pure WR analysis (n=85) contrasting official NGS Athleticism's negative slope on YACOE (Panel A) with unscored Route-Break Centripetal G's positive lift on YACOE and YPRR (Panel B).*

### Offensive & Defensive Trenches (`OL n = 103`, `DL/EDGE n = 110`)
- **Offensive Line (`T/G/C`):** Broad Jump correlates with *higher* peak pressure probability allowed (`r = +0.276, p = 0.0096`). Conversely, **unscored OL Pass-Pro Mirror Speed** predicts **lower pressure allowed (`r = −0.207, p = 0.0357`)**, and **OL Pull-Drill Braking** — halting 310+ lbs under control — predicts **more NFL snaps (`r = +0.257, p = 0.0088`)** and **higher starter rate (`r = +0.238, p = 0.0156`)** (e.g., **Mason McCormick**, Rd 4, `CURV 91.4`, `984 snaps/yr`; 2025 Rd 3 guard **Dylan Fairchild**, #1 Pull Braking `2.65 yd/s²`, `961` rookie snaps, `6%` pressure allowed).
- **Defensive Line & EDGE (`DT/DE/OLB/NT`):** Unscored **DL Skill-Drill Centripetal G** predicts **NFL pressure rate (`r = +0.237 [+0.082, +0.391], p = 0.0128`)** on 100% of linemen, while **`PASS_RUSH` + `RUN_THE_HOOP` burst** predicts **faster Time-to-Pressure (`r = −0.203, p = 0.0347`)** and **Sunday cutting G (`r = +0.277, p = 0.0034`)** — capturing 1st-rounders (**Chop Robinson**, `CURV 99.5`; **Laiatu Latu**, `CURV 99.0`) and Day 3 steals (**Austin Booker**, Rd 5, `NGS 52` → `CURV 97.2`).

![Figure 4: Trench Translation — OL Pull Braking & DL/EDGE Bend](https://raw.githubusercontent.com/zwyuooo-oss/nfl-bdb2027-curvature-dividend/main/artifacts/charts/fig4_trenches_ol_dl.png)
*Figure 4: Unscored trench skill-drill physics predict OL durability/pass-pro efficiency (Panel A) and DL/EDGE pass-rush pressure rate (Panel B).*

### Defensive Backs (`DB`, `n = 74`) & Temporal Out-of-Sample Proof
- **Secondary Translation:** Unscored **DB Skill-Drill Centripetal G** strongly predicts **Sunday Cutting G (`r = +0.440 [+0.229, +0.619], p = 0.0001`)** and **Cutting Speed (`r = +0.432, p = 0.0001`)**, while 40-yard peak speed again *negatively* predicts DB snaps (`r = −0.253, p = 0.0459`).
- **3-Fold Leave-One-Draft-Year-Out CV (Figure 5B):** Training Ridge strictly on two draft classes and predicting the held-out class lifts within-position Sunday Cutting G from `OOF r = −0.005` (`R² = −0.009`) to **`+0.155` (`p = 0.0006`, `2025 holdout r = +0.195`)**, and boosts **DL/EDGE Pressure Rate from `OOF R² = 0.012` to `0.107` (nearly 9× higher out-of-sample R²)**. `CURV` remains positive in **every draft class** (`2023 r = +0.211`, `2024 r = +0.161`, `2025 r = +0.198`), flagging 2025 Day 2–3 breakouts **Jonas Sanker** (`CURV 83.1`, `+540` snaps over expected), **Oronde Gadsden** (skipped 40, `CURV 82.8`, `+389`), and **Tez Johnson** (`CURV 93.9`, `+385`).

![Figure 5: Defensive Back Translation & 3-Fold Temporal Out-of-Sample Validation](https://raw.githubusercontent.com/zwyuooo-oss/nfl-bdb2027-curvature-dividend/main/artifacts/charts/fig5_db_and_temporal_cv.png)
*Figure 5: (A) DB unscored Combine bend transfers directly to Sundays (r=+0.440). (B) Leave-One-Draft-Year-Out CV validates consistent out-of-sample gains across 2023–2025.*

![Figure 6: From Indianapolis to Sunday — Puka Nacua Combine Curl vs. 80-Yd NFL Hitch](https://raw.githubusercontent.com/zwyuooo-oss/nfl-bdb2027-curvature-dividend/main/artifacts/charts/fig6_puka_combine_to_sunday.gif)
*Figure 6: Direct 10 Hz translation — Puka Nacua's high-G unscored Combine curl break (7.6 yd/s² peak, left) mirrors his 80-yard (+74.7 YACOE, +6.87 EPA) Week 17 hitch at NYG (6.6 yd/s² break, right).*

---

## 5. Front-Office Playbook & Limitations

| Position | Key Unscored Drill(s) | Top 2D Metric | Verified Partial r (p) | Scouting Action |
|---|---|---|---|---|
| **WR (`n=85`)** | Route Breaks (`CURL`, `COMEBACK`, `DAGGER`) & `GAUNTLET` | Route-Break `a_cent` | **+0.298** (`0.0056`) YACOE; **+0.253** (`0.019`) YPRR | Fade low-`CURV` straight-line burners; target Day 2–3 high-`CURV` separators even on 40 opt-outs. |
| **OL (`n=103`)** | `OL_PULL_DRILL`, `PASS_PRO_MIRROR`, `PASS_RUSH_DROP` | Pull `a_brake` & Pass-Pro Speed | **+0.257** (`0.0088`) Snaps; **−0.207** (`0.036`) Press. Allowed | Discount Broad Jump; draft linemen who brake 310+ lbs cleanly and mirror at high tempo. |
| **DL/EDGE (`n=110`)** | `PASS_RUSH_DRILL`, `RUN_THE_HOOP`, `FOUR_BAG` | Skill-Drill `a_cent` & Rush Burst | **+0.237** (`0.0128`) Press. Rate; **−0.203** (`0.035`) TTP | Grade 100% of rushers on arc bend G-force to find Day 3 disruption (`OOF R² 0.107`). |
| **DB (`n=74`)** | `W_DRILL`, `BOX_DRILL`, `BACK_PEDAL_90/45` | Skill-Drill `a_cent` | **+0.440** (`0.0001`) Sunday Cut G; **+0.432** Cut Speed | Replace missing 3-Cones with transition `a_cent`; avoid top-speed-only DBs (`r=−0.253`). |

*Table 1: Front-office cheat sheet linking unscored Combine drills to verified NFL performance (controlling for exact position, weight, and draft pick).*

**Limitations:** 10 Hz shoulder-pad sensors do not measure hand fighting, football IQ, or injury luck, so `CURV` explains modest total career variance (`OOF R² = 0.004–0.107`). Its highest ROI is as a **zero-cost, 100%-coverage pre-draft filter** paired with film study—especially on Day 2–3 picks and testing opt-outs where stopwatch boards go blind. Full reproducible DuckDB, bootstrap, CV, and animation code is available in our linked public Kaggle Notebook and MIT GitHub repository.
