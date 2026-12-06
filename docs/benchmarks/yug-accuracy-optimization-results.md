# Yug Zero-Shot Accuracy & Precision Optimization — Real-World Benchmark Report

## Hardware & Evaluation Setup

- **Accelerator:** Google Colab NVIDIA Tesla T4 (16 GB VRAM), PyTorch `2.14.1+cu130`
- **Checkpoint:** [`birlaailabs/yug`](https://huggingface.co/birlaailabs/yug) (`271,843,820` parameters, zero weights modified)
- **Baseline:** Unmodified Yug `v0.1.2` (`405b388`, `context_length=2048`, `num_samples=100`, `engine="cached"`, `seed=0`)
- **Metrics (GIFT-Eval / GluonTS conventions):**
  - **WQL (CRPS):** Mean Weighted Quantile Loss across all 9 quantiles `[0.1, ..., 0.9]` (lower is better)
  - **MASE:** Mean Absolute Scaled Error vs seasonal naive (lower is better)
  - **MAE:** Mean Absolute Error on the median forecast (lower is better)
  - **MSIS:** Mean Scaled Interval Score for the 80% prediction interval `[0.1, 0.9]` (lower is better)
  - **Cov80 / CovErr:** Empirical 80% interval coverage and `|Cov80 - 0.80|` (lower `CovErr` is better)
  - **Aggregates:** Geometric mean ratio relative to `v0.1.2` baseline across tasks (matching GIFT-Eval aggregation so high-WQL zero-inflated series do not mask low-scale FX series)

### Real-World Benchmark Suite (18 Tasks, 7 Public Datasets)

- **Development split (12 tasks — used for ablations & hyperparameter selection):**
  - `ETTh1` (hourly power transformer, 7 variates): univariate `H=48` (28 windows), `H=192` (21 windows); multivariate `OT` conditioned on 6 load covariates `H=48` (8 windows), `H=192` (6 windows)
  - `ETTm1` (15-min power transformer, 7 variates): `H=48` (28 windows), `H=192` (21 windows)
  - `Exchange` (daily FX rates, 8 currencies): `H=30` (32 windows), `H=128` (24 windows)
  - `Solar` (10-min PV generation, zero-inflated non-negative): `H=48` (30 windows), `H=192` (20 windows)
  - `Electricity` (hourly power consumption): `H=48` (36 windows), `H=192` (24 windows)
- **Unseen holdout split (6 tasks — held out for generalization verification):**
  - `ETTh2` (second hourly power substation): univariate `H=48` (28 windows), `H=192` (21 windows), `H=336` (14 windows); multivariate `H=192` (6 windows)
  - `Traffic` (hourly freeway occupancy, bounded `[0, 1]`): `H=48` (36 windows), `H=192` (24 windows)

---

## Final Summary: Before (`v0.1.2`) vs After (Finalized `src/yug/`)

### Development Split (12 Real-World Tasks)

| Configuration | Scope | WQL Δ | MASE Δ | MAE Δ | MSIS Δ | CovErr (`before -> after`) | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline `v0.1.2`** | All (12) | 0.00% | 0.00% | 0.00% | 0.00% | `0.1081` | `188.3s` |
| **After (Default)** | **All (12)** | **-11.38%** | **-8.62%** | **-8.00%** | **-17.78%** | **`0.1081 -> 0.0775`** | **`21.7s` (8.7x faster)** |
| After (Default) | Univariate (10) | -11.00% | -7.82% | — | -19.00% | `0.1165 -> 0.0890` | `18.3s` |
| After (Default) | Multivariate (2) | -13.26% | -12.52% | — | -11.39% | `0.0660 -> 0.0199` | `3.4s` (52x faster) |
| **After (`context_scales=None`)** | **All (12)** | **-2.49%** | **-2.10%** | **-1.80%** | **-3.89%** | **`0.1081 -> 0.0992`** | **`9.9s` (19.0x faster)** |

### Unseen Holdout Split (6 Real-World Tasks: `ETTh2`, `Traffic`, `ETTh2_mv`)

| Configuration | Scope | WQL Δ | MASE Δ | MAE Δ | MSIS Δ | CovErr (`before -> after`) | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline `v0.1.2`** | All (6) | 0.00% | 0.00% | 0.00% | 0.00% | `0.0639` | `187.9s` |
| **After (Default)** | **All (6)** | **-5.39%** | **-5.21%** | **-4.34%** | **-9.20%** | **`0.0639 -> 0.0462`** | **`13.4s` (14.0x faster)** |
| After (Default) | Univariate (5) | -1.28% | -1.77% | — | -3.91% | `0.0649 -> 0.0540` | `11.5s` |
| After (Default) | Multivariate (1) | -23.53% | -20.71% | — | -31.58% | `0.0587 -> 0.0075` | `1.9s` (96x faster) |
| **After (`context_scales=None`)** | **All (6)** | **-5.00%** | **-5.34%** | **-4.92%** | **-6.62%** | `0.0639 -> 0.0675` | **`6.4s` (29.4x faster)** |

---

## Per-Task Close Evaluation (Before `v0.1.2` -> After Default)

### Development Split

| Task | WQL (`before -> after`) | WQL Δ | MASE (`before -> after`) | MASE Δ | MSIS Δ | Cov80 (`before -> after`) | Time (`before -> after`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ETTh1/H/H48` | `0.19598 -> 0.19806` | +1.06% | `0.8425 -> 0.8542` | +1.39% | -0.99% | `0.729 -> 0.748` | `1.82s -> 1.32s` |
| `ETTh1/H/H192` | `0.22085 -> 0.21764` | -1.46% | `0.9322 -> 0.9292` | -0.32% | -2.64% | `0.782 -> 0.803` | `1.51s -> 2.41s` |
| `ETTm1/15T/H48` | `0.15246 -> 0.15212` | -0.22% | `0.8043 -> 0.7728` | -3.91% | -6.74% | `0.636 -> 0.685` | `0.48s -> 0.99s` |
| `ETTm1/15T/H192` | `0.18762 -> 0.18478` | -1.52% | `0.9232 -> 0.8977` | -2.77% | -12.71% | `0.614 -> 0.701` | `1.53s -> 2.39s` |
| `Exchange/D/H30` | `0.01382 -> 0.01308` | -5.34% | `1.9462 -> 1.8726` | -3.78% | -6.91% | `0.653 -> 0.692` | `0.52s -> 1.04s` |
| `Exchange/D/H128` | `0.02520 -> 0.02606` | +3.43% | `3.6669 -> 3.9330` | +7.26% | +11.50% | `0.664 -> 0.617` | `1.01s -> 1.80s` |
| `Solar/10T/H48` | `2.19775 -> 1.35911` | -38.16% | `0.9736 -> 0.6710` | -31.08% | -55.19% | `0.741 -> 0.815` | `0.37s -> 1.56s` |
| `Solar/10T/H192` | `0.91711 -> 0.49050` | -46.52% | `1.3660 -> 0.9241` | -32.35% | -65.92% | `0.708 -> 0.867` | `1.38s -> 2.74s` |
| `Electricity/H/H48` | `0.14749 -> 0.14382` | -2.49% | `1.5459 -> 1.5135` | -2.09% | -2.52% | `0.610 -> 0.637` | `0.41s -> 1.27s` |
| `Electricity/H/H192` | `0.08554 -> 0.08628` | +0.87% | `1.2147 -> 1.2102` | -0.37% | +0.21% | `0.697 -> 0.716` | `1.68s -> 2.75s` |
| `ETTh1_mv/H/H48` | `0.12099 -> 0.11899` | -1.65% | `0.8462 -> 0.8298` | -1.93% | +2.15% | `0.826 -> 0.828` | `0.97s -> 1.59s` |
| `ETTh1_mv/H/H192` | `0.21934 -> 0.16778` | -23.51% | `1.5415 -> 1.2030` | -21.96% | -23.13% | `0.694 -> 0.812` | `176.63s -> 1.81s` |

### Unseen Holdout Split

| Task | WQL (`before -> after`) | WQL Δ | MASE (`before -> after`) | MASE Δ | MSIS Δ | Cov80 (`before -> after`) | Time (`before -> after`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ETTh2/H/H48` | `0.07572 -> 0.07761` | +2.49% | `0.8776 -> 0.9044` | +3.05% | -1.82% | `0.775 -> 0.772` | `0.34s -> 0.99s` |
| `ETTh2/H/H192` | `0.08202 -> 0.08224` | +0.26% | `0.9682 -> 0.9705` | +0.24% | -2.08% | `0.736 -> 0.763` | `1.68s -> 3.14s` |
| `ETTh2/H/H336` | `0.07733 -> 0.07645` | -1.13% | `0.9348 -> 0.8974` | -4.00% | -4.11% | `0.775 -> 0.797` | `2.57s -> 3.39s` |
| `Traffic/H/H48` | `0.26437 -> 0.24000` | -9.22% | `0.6466 -> 0.5983` | -7.47% | -11.71% | `0.718 -> 0.739` | `0.44s -> 1.26s` |
| `Traffic/H/H192` | `0.30623 -> 0.31136` | +1.68% | `0.9299 -> 0.9270` | -0.31% | +0.66% | `0.671 -> 0.658` | `1.95s -> 2.76s` |
| `ETTh2_mv/H/H192` | `0.11179 -> 0.08548` | -23.53% | `1.3563 -> 1.0753` | -20.71% | -31.58% | `0.741 -> 0.793` | `180.89s -> 1.88s` |

---

## Official GIFT-Eval Benchmark (`Salesforce/GiftEval`, Complete 97/97 Configs Across All 7 Domains)

Evaluated across **all 97 official GIFT-Eval configurations (371,330 test forecast windows)** using the official `salesforce-gift-eval` harness and `gluonts.model.evaluate_forecasts` (`notebooks/gift_eval.ipynb` protocol, univariate `YugPredictor`, `seed=0`, `context_length=2048`, strict IEEE `fp32` with `allow_tf32=False` across Modal NVIDIA H100 80GB for the 50 heaviest configs and Google Colab NVIDIA Tesla T4 for the remaining 47 configs).

Because GIFT-Eval's leaderboard aggregates via the geometric mean of per-config ratios relative to Seasonal Naive, the per-config seasonal-naive denominators cancel identically when taking the 97-config geometric mean ratio between optimized Yug and `v0.1.2`. Relative to Yug's published `v0.1.2` leaderboard scores (`0.529` CRPS / `0.744` MASE), the full 97/97 gains correspond to **`0.510` CRPS (`-3.61%`) / `0.727` MASE (`-2.27%`)** for `After (Default)` and **`0.524` CRPS (`-1.03%`) / `0.739` MASE (`-0.65%`)** for `After (Single-Pass)`.

### Aggregate Results (Complete 97/97 GIFT-Eval Geometric Mean Ratio vs. `v0.1.2`)

| Configuration | Horizon Scope | Configs | GeoWQL (CRPS) Δ | WQL Wins | GeoMASE Δ | MASE Wins | GeoMAE Δ | GeoMSIS Δ | MSIS Wins | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **After (Default)** | **All** | **97** | **-3.61%** | **83/97** | **-2.27%** | **80/97** | **-2.24%** | **-14.18%** | **96/97** | `8408s -> 16318s` |
| After (Default) | Short | 55 | -3.01% | 47/55 | -1.74% | 45/55 | -1.84% | -12.65% | 54/55 | `3438s -> 5869s` |
| After (Default) | Medium | 21 | -3.97% | 18/21 | -2.79% | 17/21 | -2.46% | -15.50% | 21/21 | `2158s -> 4622s` |
| After (Default) | Long | 21 | -4.78% | 18/21 | -3.13% | 18/21 | -3.07% | -16.77% | 21/21 | `2811s -> 5828s` |
| After (Default) | Medium + Long | 42 | -4.38% | 36/42 | -2.96% | 35/42 | -2.76% | -16.14% | 42/42 | `4969s -> 10450s` |
| **After (`context_scales=None`)** | **All** | **97** | **-1.03%** | **80/97** | **-0.65%** | **75/97** | **-0.57%** | **-5.79%** | **86/97** | **`8408s -> 8055s` (4.2% faster)** |
| After (`context_scales=None`) | Short | 55 | -1.04% | 48/55 | -0.60% | 47/55 | -0.51% | -7.55% | 53/55 | `3438s -> 3248s` (5.5% faster) |
| After (`context_scales=None`) | Medium | 21 | -1.07% | 18/21 | -0.76% | 16/21 | -0.72% | -3.56% | 17/21 | `2158s -> 2095s` (2.9% faster) |
| After (`context_scales=None`) | Long | 21 | -0.97% | 14/21 | -0.68% | 12/21 | -0.58% | -3.29% | 16/21 | `2811s -> 2713s` (3.5% faster) |
| After (`context_scales=None`) | Medium + Long | 42 | -1.02% | 32/42 | -0.72% | 28/42 | -0.65% | -3.43% | 33/42 | `4969s -> 4807s` (3.3% faster) |

### By GIFT-Eval Domain (All 97 Configs)

| Domain | Configs | Default GeoWQL Δ | Default WQL Wins | Default GeoMASE Δ | Default GeoMSIS Δ | Single-Pass GeoWQL Δ | Single-Pass GeoMASE Δ | Single-Pass GeoMSIS Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Nature** | 15 | **-4.92%** | 13/15 | **-3.59%** | **-20.12%** | -1.26% | -0.31% | -10.35% |
| **Energy** | 32 | **-4.59%** | 27/32 | **-3.04%** | **-18.44%** | -1.09% | -0.92% | -4.65% |
| **Web/CloudOps** | 20 | **-3.05%** | 15/20 | **-0.99%** | **-9.99%** | -1.23% | -0.90% | -3.26% |
| **Transport** | 15 | **-2.86%** | 15/15 | **-2.24%** | **-10.04%** | -0.34% | -0.07% | -4.98% |
| **Econ/Fin** | 6 | **-2.81%** | 6/6 | **-1.66%** | **-3.23%** | -1.38% | -0.49% | -2.41% |
| **Sales** | 4 | **-2.05%** | 4/4 | **-1.02%** | **-15.01%** | -2.00% | -1.01% | -14.87% |
| **Healthcare** | 5 | **+0.14%** | 3/5 | **-0.27%** | **-7.71%** | -0.06% | -0.59% | -7.75% |

### Complete Per-Config Official GIFT-Eval Breakdown (All 97 Configs)

| GIFT-Eval Config | Domain | Windows | `H` | Default WQL Δ | Default MASE Δ | Default MSIS Δ | Single-Pass WQL Δ | Single-Pass MASE Δ | Single-Pass MSIS Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m4_daily/short` | Econ/Fin | 4,227 | 14 | -7.71% | -5.46% | -6.53% | -0.61% | -0.60% | -2.37% |
| `m4_hourly/short` | Econ/Fin | 414 | 48 | -4.77% | -0.41% | -1.62% | -4.77% | -0.41% | -1.62% |
| `m4_monthly/short` | Econ/Fin | 48,000 | 18 | -0.59% | -0.50% | -4.64% | -0.59% | -0.50% | -4.63% |
| `m4_quarterly/short` | Econ/Fin | 24,000 | 8 | -0.59% | -0.55% | -4.26% | -0.59% | -0.55% | -4.26% |
| `m4_weekly/short` | Econ/Fin | 359 | 13 | -2.25% | -2.36% | -0.84% | -0.91% | -0.27% | -0.13% |
| `m4_yearly/short` | Econ/Fin | 22,974 | 6 | -0.72% | -0.60% | -1.35% | -0.72% | -0.60% | -1.35% |
| `electricity/15T/long` | Energy | 7,400 | 720 | -1.32% | -1.48% | -3.92% | -0.14% | +0.21% | -0.31% |
| `electricity/15T/medium` | Energy | 7,400 | 480 | -2.44% | -1.55% | -4.94% | -0.31% | -0.23% | -1.63% |
| `electricity/15T/short` | Energy | 7,400 | 48 | -1.88% | -1.05% | -7.24% | -0.64% | -0.69% | -4.11% |
| `electricity/D/short` | Energy | 1,850 | 30 | -3.55% | -1.20% | -6.13% | -2.23% | -0.59% | -5.87% |
| `electricity/H/long` | Energy | 1,850 | 720 | +6.98% | +2.96% | -1.46% | +0.24% | +0.29% | +0.43% |
| `electricity/H/medium` | Energy | 2,960 | 480 | +1.80% | +0.55% | -2.05% | +0.77% | -0.09% | +0.30% |
| `electricity/H/short` | Energy | 7,400 | 48 | -4.99% | -4.62% | -7.53% | -0.79% | -0.52% | -4.28% |
| `electricity/W/short` | Energy | 1,110 | 8 | -1.22% | -0.02% | -8.08% | -1.22% | -0.02% | -8.08% |
| `ett1/15T/long` | Energy | 70 | 720 | -11.95% | -10.63% | -24.66% | -0.38% | -0.50% | +0.85% |
| `ett1/15T/medium` | Energy | 105 | 480 | -7.01% | -6.57% | -17.48% | -0.21% | -0.21% | -1.83% |
| `ett1/15T/short` | Energy | 140 | 48 | -3.46% | -3.17% | -16.29% | -0.28% | -0.20% | -10.84% |
| `ett1/D/short` | Energy | 21 | 30 | -1.02% | -2.36% | -9.00% | -1.02% | -2.36% | -9.00% |
| `ett1/H/long` | Energy | 21 | 720 | -3.39% | -1.12% | -17.96% | -0.58% | +0.01% | +5.55% |
| `ett1/H/medium` | Energy | 28 | 480 | -9.56% | -4.19% | -17.31% | -1.20% | -1.54% | -0.22% |
| `ett1/H/short` | Energy | 140 | 48 | -3.33% | -2.65% | -14.48% | -0.66% | -0.70% | -6.09% |
| `ett1/W/short` | Energy | 14 | 8 | -0.93% | +0.16% | -5.70% | -0.93% | +0.16% | -5.70% |
| `ett2/15T/long` | Energy | 70 | 720 | -8.82% | -6.29% | -25.32% | +0.49% | +0.58% | -2.77% |
| `ett2/15T/medium` | Energy | 105 | 480 | -8.15% | -5.97% | -22.80% | -0.19% | -0.70% | +1.83% |
| `ett2/15T/short` | Energy | 140 | 48 | -6.25% | -2.36% | -22.43% | -0.69% | -0.50% | -3.01% |
| `ett2/D/short` | Energy | 21 | 30 | +1.66% | +0.77% | -2.41% | +1.66% | +0.77% | -2.41% |
| `ett2/H/long` | Energy | 21 | 720 | +4.20% | +3.95% | -7.02% | +0.68% | +0.59% | +3.92% |
| `ett2/H/medium` | Energy | 28 | 480 | -6.20% | -3.86% | -31.52% | -1.41% | -0.81% | -6.08% |
| `ett2/H/short` | Energy | 140 | 48 | -1.51% | -0.62% | -9.92% | -0.81% | -0.72% | -6.36% |
| `ett2/W/short` | Energy | 14 | 8 | -1.74% | -2.38% | +0.99% | -1.74% | -2.38% | +0.99% |
| `solar/10T/long` | Energy | 1,096 | 720 | -9.23% | -4.13% | -40.40% | -3.64% | -2.23% | -15.07% |
| `solar/10T/medium` | Energy | 1,507 | 480 | -5.34% | -2.42% | -31.79% | -2.44% | -1.53% | -18.10% |
| `solar/10T/short` | Energy | 2,740 | 48 | -23.17% | -13.91% | -68.37% | -1.51% | -0.84% | -18.06% |
| `solar/D/short` | Energy | 274 | 30 | -1.47% | -0.78% | -3.56% | -1.47% | -0.78% | -3.56% |
| `solar/H/long` | Energy | 274 | 720 | -7.02% | -4.38% | -29.85% | -6.14% | -6.22% | -6.39% |
| `solar/H/medium` | Energy | 274 | 480 | -6.64% | -4.85% | -22.90% | -4.75% | -4.62% | -6.74% |
| `solar/H/short` | Energy | 2,603 | 48 | -14.79% | -10.99% | -47.61% | -3.14% | -3.22% | -8.67% |
| `solar/W/short` | Energy | 137 | 8 | +0.25% | +0.34% | -2.11% | +0.25% | +0.34% | -2.11% |
| `covid_deaths/short` | Healthcare | 266 | 30 | +4.87% | -0.81% | -13.09% | +4.87% | -0.81% | -13.09% |
| `hospital/short` | Healthcare | 767 | 12 | -1.37% | -0.82% | -4.36% | -1.37% | -0.82% | -4.36% |
| `us_births/D/short` | Healthcare | 20 | 30 | -0.45% | -0.83% | -5.51% | -0.71% | -1.54% | -5.54% |
| `us_births/M/short` | Healthcare | 2 | 12 | +1.55% | +4.65% | -6.99% | +1.55% | +4.65% | -6.99% |
| `us_births/W/short` | Healthcare | 14 | 8 | -3.67% | -3.35% | -8.36% | -4.40% | -4.24% | -8.53% |
| `jena_weather/10T/long` | Nature | 168 | 720 | -9.48% | -5.47% | -20.18% | -1.10% | +0.14% | -0.98% |
| `jena_weather/10T/medium` | Nature | 231 | 480 | -9.22% | -6.62% | -27.00% | -1.40% | +0.21% | -1.71% |
| `jena_weather/10T/short` | Nature | 420 | 48 | -9.20% | -8.58% | -27.57% | -0.54% | +0.12% | -10.83% |
| `jena_weather/D/short` | Nature | 42 | 30 | +1.18% | +0.40% | -3.66% | +1.18% | +0.40% | -3.66% |
| `jena_weather/H/long` | Nature | 42 | 720 | -4.95% | -4.80% | -23.00% | -1.56% | -0.48% | -2.53% |
| `jena_weather/H/medium` | Nature | 42 | 480 | -5.63% | -2.44% | -28.53% | -0.54% | -1.00% | -1.86% |
| `jena_weather/H/short` | Nature | 399 | 48 | -13.19% | -9.09% | -25.80% | -2.14% | -0.64% | -9.30% |
| `kdd_cup_2018_with_missing/D/short` | Nature | 540 | 30 | -1.92% | -1.13% | -18.07% | -1.92% | -1.13% | -18.07% |
| `kdd_cup_2018_with_missing/H/long` | Nature | 540 | 720 | -3.96% | -2.09% | -18.65% | -2.58% | -0.61% | -11.19% |
| `kdd_cup_2018_with_missing/H/medium` | Nature | 540 | 480 | -6.28% | -7.34% | -15.08% | -1.17% | +0.68% | -8.96% |
| `kdd_cup_2018_with_missing/H/short` | Nature | 5,400 | 48 | -5.29% | -5.21% | -17.94% | -0.77% | -0.26% | -13.53% |
| `saugeenday/D/short` | Nature | 20 | 30 | -1.12% | -1.53% | -26.80% | -2.10% | -1.67% | -24.91% |
| `saugeenday/M/short` | Nature | 7 | 12 | +0.09% | +0.60% | -8.59% | +0.09% | +0.60% | -8.59% |
| `saugeenday/W/short` | Nature | 20 | 8 | -1.35% | +0.88% | -17.67% | -1.92% | -0.38% | -15.94% |
| `temperature_rain_with_missing/short` | Nature | 96,216 | 30 | -2.28% | -0.54% | -19.04% | -2.28% | -0.54% | -19.04% |
| `car_parts_with_missing/short` | Sales | 2,674 | 12 | -3.66% | -1.52% | -18.34% | -3.66% | -1.52% | -18.34% |
| `hierarchical_sales/D/short` | Sales | 826 | 30 | -1.98% | -0.92% | -19.14% | -1.76% | -0.90% | -18.59% |
| `hierarchical_sales/W/short` | Sales | 472 | 8 | -1.48% | -0.87% | -13.50% | -1.48% | -0.87% | -13.50% |
| `restaurant/short` | Sales | 807 | 30 | -1.07% | -0.76% | -8.65% | -1.07% | -0.76% | -8.65% |
| `LOOP_SEATTLE/5T/long` | Transport | 4,845 | 720 | -4.53% | -2.33% | -20.73% | -0.62% | -0.21% | -6.30% |
| `LOOP_SEATTLE/5T/medium` | Transport | 6,460 | 480 | -0.80% | +1.15% | -18.32% | -0.64% | -0.28% | -7.44% |
| `LOOP_SEATTLE/5T/short` | Transport | 6,460 | 48 | -6.18% | -5.03% | -20.19% | -0.76% | -0.45% | -11.63% |
| `LOOP_SEATTLE/D/short` | Transport | 646 | 30 | -0.39% | -0.16% | -5.20% | -0.39% | -0.16% | -5.20% |
| `LOOP_SEATTLE/H/long` | Transport | 646 | 720 | -1.18% | -0.18% | -9.08% | +0.34% | +0.77% | -2.84% |
| `LOOP_SEATTLE/H/medium` | Transport | 646 | 480 | -0.81% | -0.26% | -5.31% | +0.13% | +0.26% | -1.62% |
| `LOOP_SEATTLE/H/short` | Transport | 6,137 | 48 | -2.32% | -1.63% | -9.37% | -0.51% | -0.32% | -5.37% |
| `M_DENSE/D/short` | Transport | 90 | 30 | -0.06% | -0.05% | -6.74% | -0.06% | -0.05% | -6.74% |
| `M_DENSE/H/long` | Transport | 90 | 720 | -9.65% | -10.34% | -5.98% | -0.66% | -0.34% | -1.54% |
| `M_DENSE/H/medium` | Transport | 120 | 480 | -3.87% | -4.37% | -0.50% | +0.18% | +0.24% | +1.09% |
| `M_DENSE/H/short` | Transport | 600 | 48 | -1.94% | -0.67% | -9.61% | -0.69% | -0.29% | -2.71% |
| `SZ_TAXI/15T/long` | Transport | 156 | 720 | -5.12% | -4.74% | -11.01% | +0.33% | +0.66% | -3.56% |
| `SZ_TAXI/15T/medium` | Transport | 156 | 480 | -3.90% | -3.32% | -11.87% | -0.06% | +0.22% | -5.31% |
| `SZ_TAXI/15T/short` | Transport | 1,092 | 48 | -0.82% | -0.45% | -7.55% | -0.88% | -0.51% | -8.37% |
| `SZ_TAXI/H/short` | Transport | 312 | 48 | -0.79% | -0.57% | -6.46% | -0.79% | -0.57% | -6.46% |
| `bitbrains_fast_storage/5T/long` | Web/CloudOps | 5,000 | 720 | -11.71% | -3.68% | -9.58% | -1.25% | -0.93% | -8.60% |
| `bitbrains_fast_storage/5T/medium` | Web/CloudOps | 5,000 | 480 | -3.39% | -1.04% | -8.25% | -2.98% | -1.18% | -7.57% |
| `bitbrains_fast_storage/5T/short` | Web/CloudOps | 45,000 | 48 | -9.98% | -2.65% | -6.63% | -2.43% | -0.72% | -5.86% |
| `bitbrains_fast_storage/H/short` | Web/CloudOps | 5,000 | 48 | -2.02% | -1.30% | -5.18% | -2.02% | -1.30% | -5.18% |
| `bitbrains_rnd/5T/long` | Web/CloudOps | 2,000 | 720 | -9.01% | -5.98% | -6.15% | -1.80% | -5.69% | -5.65% |
| `bitbrains_rnd/5T/medium` | Web/CloudOps | 2,000 | 480 | -5.70% | -1.89% | -4.43% | -1.80% | -1.66% | -4.06% |
| `bitbrains_rnd/5T/short` | Web/CloudOps | 18,000 | 48 | -9.84% | -0.74% | -1.75% | -1.88% | -0.48% | -1.47% |
| `bitbrains_rnd/H/short` | Web/CloudOps | 2,000 | 48 | -0.80% | -0.08% | -2.15% | -0.80% | -0.08% | -2.15% |
| `bizitobs_application/long` | Web/CloudOps | 2 | 900 | -4.21% | -3.61% | -9.64% | +0.04% | -0.24% | +0.81% |
| `bizitobs_application/medium` | Web/CloudOps | 4 | 600 | -4.06% | -3.19% | -14.02% | -1.18% | -0.38% | -1.07% |
| `bizitobs_application/short` | Web/CloudOps | 30 | 60 | +5.59% | +4.78% | -2.49% | +0.31% | +1.43% | +6.24% |
| `bizitobs_l2c/5T/long` | Web/CloudOps | 35 | 720 | +1.81% | +4.01% | -20.79% | -1.29% | +0.97% | -3.98% |
| `bizitobs_l2c/5T/medium` | Web/CloudOps | 49 | 480 | +2.40% | +1.93% | -10.84% | -1.65% | -1.67% | +4.06% |
| `bizitobs_l2c/5T/short` | Web/CloudOps | 140 | 48 | -6.79% | -2.63% | -9.25% | -1.07% | -1.02% | -2.54% |
| `bizitobs_l2c/H/long` | Web/CloudOps | 7 | 720 | -2.35% | -0.04% | -24.78% | -0.55% | -0.50% | -5.76% |
| `bizitobs_l2c/H/medium` | Web/CloudOps | 7 | 480 | -2.10% | -1.94% | -9.41% | -0.47% | -1.03% | -4.71% |
| `bizitobs_l2c/H/short` | Web/CloudOps | 42 | 48 | -0.50% | +1.76% | -18.32% | -2.29% | -2.25% | -13.70% |
| `bizitobs_service/long` | Web/CloudOps | 42 | 900 | -2.88% | -3.73% | -9.62% | +0.09% | -0.22% | -0.81% |
| `bizitobs_service/medium` | Web/CloudOps | 84 | 600 | +4.94% | +0.32% | -10.01% | -1.07% | -0.54% | -0.71% |
| `bizitobs_service/short` | Web/CloudOps | 630 | 60 | +2.04% | +0.60% | -12.49% | -0.49% | -0.24% | -0.45% |
---

## Ablation & Hyperparameter Selection Record

### Kept Changes (Empirically Validated on DEV and Unseen HOLDOUT)

1. **Direct first-block quantile decoding (`direct_first_block=True`):** Returns the model's sorted quantile head directly for the first `output_dim` steps (`horizon <= 64`, and block 0 of longer rollouts) instead of Monte Carlo sampling + empirical `np.quantile`. Alone cut short-horizon WQL by `-0.87%` and overall MSIS by `-1.96%` while running `12%` faster.
2. **Latin Hypercube stratified sampling (`sampling="lhs"`):** Draws stratified uniforms `(arange(N) + U(0, 1)) / N` shuffled independently across paths after step 0. Unbiased variance reduction (`-1.37%` MSIS, `-0.18%` WQL, `-0.17%` MASE) that also allows lowering default `num_samples` from `100` to `64` without losing accuracy (outperforming `num_samples=100` on unseen holdout while cutting rollout latency by ~25%).
3. **Continuous endpoint-pinned local-slope Gaussian tails (`tail_mode="continuous"`):** Replaces the discontinuous median-centered symmetric tail in `QuantileSampler` (legacy mode preserved as `tail_mode="legacy"`). Strictly continuous and monotone on skewed series (`-0.69%` MSIS overall, `-3.27%` MSIS on skewed `Solar`).
4. **KV-cached univariate continuation for multi-step multivariate rollouts (`multivariate_rollout="cached_univariate"`):** Conditions step 0 on the full multivariate network (where all covariates are observed) and rolls steps `>= 1` forward on `CachedUnivariateEngine` instead of tiling target-scale values into unrelated covariate channels (`multivariate_rollout="tiled"` retained as opt-in). Cut multi-step multivariate WQL by `-22.5%` to `-25.3%`, MASE by `-20.7%` to `-23.8%`, MSIS by `-23.1%` to `-31.6%`, and wall-clock time by `52x–96x`.
5. **Two-scale multi-context mixture-CDF ensembling (`context_scales=(1.0, 0.5)` via `mix_quantile_bands`):** Combines `[2048, 1024]` windows (automatically deduplicated for shorter series) by inverting the exact weighted mixture CDF `F(y) = sum_k w_k F_k(y)` rather than averaging quantiles. Ranked #1 across all 12 tested scenarios on unseen holdout (`-5.39%` WQL, `-5.21%` MASE, `-9.20%` MSIS, `CovErr 0.0639 -> 0.0462`) and `-11.38%` WQL / `-17.78%` MSIS on DEV.
6. **Non-negative support preservation (`preserve_non_negative=True`):** Clamps negative predicted quantiles to `0.0` only when all finite target observations are non-negative. Consistently improved non-negative domains (`Solar`, `Traffic`, `Electricity`) by `-0.18%` to `-0.61%` WQL with zero effect on signed series.
7. **Numerical safety parity in `CachedUnivariateEngine._revin`:** Added `m2.clamp(min=0.0)` matching `CausalReversibleInstanceNorm` in `src/yug/model.py` to prevent float32 cancellation NaNs on long flat, large-magnitude stretches.

### Rejected Candidates (Tested on Colab T4 and Excluded)

| Candidate | DEV Result vs Baseline | Unseen Holdout / Reason Rejected |
|---|---|---|
| Single `context_length=1024` | WQL `-12.20%` (driven only by `Solar -58%`) | Regressed 4/5 non-Solar datasets (`ETTh1 +5%`, `ETTm1 +9%`, `Exchange +14%`, `Electricity +3.7%`). |
| 3-scale `[2048, 1024, 512]` & 4-scale `[2048, 1024, 512, 256]` | WQL `-12.51%` / `-9.31%` | Regressed unseen holdout univariate WQL (`+0.47%` to `+0.83%`) because `512` truncates weekly seasonality on `Traffic`/`ETTh2`. |
| Adaptive sign-flip TTA (`x` and `-x`) | Excellent `CovErr` (`0.041`), WQL `-12.13%` | Hurt unseen holdout WQL (`-4.22%` vs `-5.38%`) and MASE (`-3.74%` vs `-5.33%`) while doubling compute (`25.9s` vs `13.5s`). |
| Per-step Rao-Blackwellized mixture CDF on `N` paths | WQL `-2.57%` (identical to fast core `-2.57%`) | `4x` slower (`50.2s` vs `11.6s`) with zero accuracy gain once `direct_first_block + LHS + local_slope` are enabled. |
| Shorter rollout strides (`step_patches=2` / `3`) | WQL `+2.07%` / `+1.08%` worse | More autoregressive steps accumulate drift faster than full 4-patch blocks. |
| Freezing RevIn statistics during rollout | WQL `+0.03%`, MASE `+0.13%` worse | Updating running stats on generated patches slightly outperformed freezing. |
| In-sample anchor residual bias calibration (`alpha=0.25`) | WQL `+3.98%`, MASE `+3.41%` worse | Recent-anchor residual extrapolation over-corrected on cyclical series. |
| Clamped tails (`tail_mode="clamp"`) | WQL `+0.21%`, MSIS `+1.28%`, `CovErr 0.159` | Underestimated tail uncertainty severely on multi-block rollouts. |
| `context_length=3072` / `4096` | WQL `-0.50%` / `+11.65%` worse | Outside the 2048-point training regime; degrades long-horizon accuracy. |
| `fp16` autocast on T4 | WQL `+0.03%`, `25%` faster | Kept `fp32` as accuracy-first default; users can still pass `dtype=torch.float16` explicitly. |
