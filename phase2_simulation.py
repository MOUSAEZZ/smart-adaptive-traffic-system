import math
import random
from dataclasses import dataclass
from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ==============================================================================
#  PHASE II: DISCRETE-EVENT SIMULATION, STATISTICAL & SENSITIVITY ANALYSIS
#  - Controller : Exact live_test_v8.3 logic vs. Fixed-Time Baseline (20s)
#  - Dataset    : 180 Paired Trials (60 Unbalanced, 60 Balanced, 60 Emergency)
#  - Sensitivity: 100% (Ideal), 95%, and 90% Detection Recall
#  - Outputs    : 2 clean CSV tables + 3 publication-ready 300-DPI PNG figures
# ==============================================================================

# -- Exact v8.3 Control Parameters ---------------------------------------------
MIN_GREEN_TIME       = 6.0
MAX_GREEN_TIME       = 27.0
FIRST_VEHICLE_TIME   = 3.0     # Startup lost time for 1st queued vehicle (s)
EXTRA_VEHICLE_TIME   = 2.0     # Saturation headway per additional vehicle (s)
EMERGENCY_BASE_TIME  = 5.0
STARVATION_LIMIT     = 2
TRANSITION_DELAY     = 3.5     # Amber safety clearance interval (s)
FALLBACK_GREEN_TIME  = 20.0    # Fixed-time baseline green duration (s)
SLEEP_IDLE_THRESHOLD = 2.0

# -- Measured AI & Verification Latency (ONNX 640 CPU Benchmark) ---------------
ONNX_INFERENCE_S         = 0.1548  # 154.8 ms mean inference latency (6.46 FPS)
STABILITY_THRESHOLD      = 0.4000  # Ambulance confirmation filter (s)
AMB_CONFIRM_DELAY        = STABILITY_THRESHOLD + ONNX_INFERENCE_S
INFERENCE_INTERVAL_TICKS = 2       # Perception refresh every 0.2s (~5 FPS)

# -- Intersection & Simulation Settings ----------------------------------------
NUM_LANES            = 4
LANE_CAPACITY        = 8       # Physical prototype capacity per lane
SIM_DURATION         = 300.0   # 5-minute window per trial (s)
DT                   = 0.1     # 100 ms simulation tick
TRIALS_PER_SCENARIO  = 60      # 60 x 3 = 180 total paired trials
RANDOM_SEED          = 42
RECALL_LEVELS        = [1.00, 0.95, 0.90]

# -- Emission & Fuel Constants (EPA / Argonne Light-Duty Idling Standard) ------
IDLE_FUEL_L_PER_SEC  = 0.70 / 3600.0   # ~0.0001944 L/s idling fuel burn
CO2_KG_PER_LITER     = 2.31            # kg CO2 per liter of gasoline


@dataclass
class Vehicle:
    arrival_time: float
    lane: int
    is_amb: bool = False


def calc_green_time(vehicle_count: int) -> float:
    if vehicle_count == 0:
        return MIN_GREEN_TIME
    t = FIRST_VEHICLE_TIME + (vehicle_count - 1) * EXTRA_VEHICLE_TIME
    return max(MIN_GREEN_TIME, min(MAX_GREEN_TIME, t))


def generate_arrivals(scenario: str, rng: random.Random) -> List[Vehicle]:
    """Generate one paired 300s vehicle arrival stream shared across all models."""
    if scenario == "Unbalanced":
        rates = [
            rng.uniform(0.13, 0.19),
            rng.uniform(0.04, 0.08),
            rng.uniform(0.005, 0.02),
            rng.uniform(0.000, 0.01),
        ]
        rng.shuffle(rates)
        n_ambs = 0
    elif scenario == "Balanced":
        base = rng.uniform(0.045, 0.065)
        rates = [base * rng.uniform(0.85, 1.15) for _ in range(NUM_LANES)]
        n_ambs = 0
    elif scenario == "Emergency":
        rates = [
            rng.uniform(0.09, 0.14),
            rng.uniform(0.04, 0.07),
            rng.uniform(0.02, 0.05),
            rng.uniform(0.01, 0.03),
        ]
        rng.shuffle(rates)
        n_ambs = rng.randint(2, 4)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    arrivals: List[Vehicle] = []
    for lane in range(NUM_LANES):
        lam = rates[lane]
        if lam <= 0:
            continue
        t = rng.expovariate(lam)
        while t < SIM_DURATION - 15.0:
            arrivals.append(Vehicle(arrival_time=round(t, 1), lane=lane, is_amb=False))
            t += rng.expovariate(lam)

    if n_ambs > 0:
        amb_times = sorted(rng.uniform(25.0, SIM_DURATION - 40.0) for _ in range(n_ambs))
        for at in amb_times:
            lane = rng.randrange(NUM_LANES)
            arrivals.append(Vehicle(arrival_time=round(at, 1), lane=lane, is_amb=True))

    arrivals.sort(key=lambda v: v.arrival_time)
    return arrivals


def simulate_fixed(arrivals: List[Vehicle]) -> Dict[str, float]:
    """Fixed-time Round-Robin baseline (20s green + 3.5s transition per lane)."""
    queues: List[List[Vehicle]] = [[] for _ in range(NUM_LANES)]
    waits: List[float] = []
    amb_waits: List[float] = []
    dropped = 0

    arr_idx = 0
    n_arr = len(arrivals)
    current_green = 0
    phase_start = 0.0
    next_depart = FIRST_VEHICLE_TIME
    steps = int(round(SIM_DURATION / DT))

    for step in range(steps + 1):
        t = round(step * DT, 1)

        while arr_idx < n_arr and arrivals[arr_idx].arrival_time <= t + 1e-9:
            v = arrivals[arr_idx]
            if len(queues[v.lane]) < LANE_CAPACITY:
                queues[v.lane].append(v)
            else:
                dropped += 1
            arr_idx += 1

        elapsed = t - phase_start

        if elapsed <= FALLBACK_GREEN_TIME + 1e-9:
            q = queues[current_green]
            if q and t >= next_depart - 1e-9:
                v = q.pop(0)
                w = max(0.0, t - v.arrival_time)
                waits.append(w)
                if v.is_amb:
                    amb_waits.append(w)
                next_depart = t + EXTRA_VEHICLE_TIME
            elif not q and t > next_depart:
                next_depart = t

        if elapsed >= (FALLBACK_GREEN_TIME + TRANSITION_DELAY) - 1e-9:
            current_green = (current_green + 1) % NUM_LANES
            phase_start = t
            next_depart = t + FIRST_VEHICLE_TIME if queues[current_green] else t

    for lane in range(NUM_LANES):
        for v in queues[lane]:
            w = max(0.0, SIM_DURATION - v.arrival_time)
            waits.append(w)
            if v.is_amb:
                amb_waits.append(w)

    return {
        "mean_wait_s": float(np.mean(waits)) if waits else 0.0,
        "total_wait_s": float(np.sum(waits)),
        "served_count": len(waits) - sum(len(q) for q in queues),
        "amb_mean_wait_s": float(np.mean(amb_waits)) if amb_waits else np.nan,
        "dropped": dropped,
    }


def simulate_adaptive_v83(
    arrivals: List[Vehicle],
    detection_recall: float = 1.0,
    obs_seed: int = 0,
) -> Dict[str, float]:
    """
    Exact discrete-event implementation of live_test_v8.3.
    Separates physical queue dynamics from AI perception so detection_recall < 1.0
    affects only controller observations, not physical vehicle departures.
    """
    obs_rng = random.Random(obs_seed)
    queues: List[List[Vehicle]] = [[] for _ in range(NUM_LANES)]
    waits: List[float] = []
    amb_waits: List[float] = []
    dropped = 0

    arr_idx = 0
    n_arr = len(arrivals)

    current_green = 0
    phase_start = 0.0
    current_duration = calc_green_time(0)
    skip_counts = [0, 0, 0, 0]
    amb_detect_start = [None, None, None, None]
    sleeping = False
    all_empty_since = None
    emergency_active = False

    preempt_pending_lane = None
    preempt_ready_time = None

    obs_cars = [0] * NUM_LANES
    obs_amb = [False] * NUM_LANES

    next_depart = 0.0
    steps = int(round(SIM_DURATION / DT))

    for step in range(steps + 1):
        t = round(step * DT, 1)

        # 1. Enqueue physical arrivals up to current tick
        while arr_idx < n_arr and arrivals[arr_idx].arrival_time <= t + 1e-9:
            v = arrivals[arr_idx]
            if len(queues[v.lane]) < LANE_CAPACITY:
                queues[v.lane].append(v)
            else:
                dropped += 1
            arr_idx += 1

        # 2. Refresh AI perception at inference rate (~5 FPS)
        if step % INFERENCE_INTERVAL_TICKS == 0:
            if detection_recall >= 1.0:
                obs_cars = [sum(1 for v in queues[i] if not v.is_amb) for i in range(NUM_LANES)]
                obs_amb = [any(v.is_amb for v in queues[i]) for i in range(NUM_LANES)]
            else:
                for i in range(NUM_LANES):
                    c_det = 0
                    a_det = False
                    for v in queues[i]:
                        if obs_rng.random() < detection_recall:
                            if v.is_amb:
                                a_det = True
                            else:
                                c_det += 1
                    obs_cars[i] = c_det
                    obs_amb[i] = a_det

        # 3. Ambulance stability + ONNX inference verification
        confirmed_amb = [False] * NUM_LANES
        for i in range(NUM_LANES):
            if obs_amb[i]:
                if amb_detect_start[i] is None:
                    amb_detect_start[i] = t
                if (t - amb_detect_start[i]) >= AMB_CONFIRM_DELAY - 1e-9:
                    confirmed_amb[i] = True
            else:
                amb_detect_start[i] = None

        any_amb = any(confirmed_amb)
        total_obs_vehicles = sum(obs_cars) + sum(1 for a in obs_amb if a)

        # 4. Complete pending emergency safety clearance interval
        if preempt_pending_lane is not None:
            if t >= preempt_ready_time - 1e-9:
                best_amb = preempt_pending_lane
                preempt_pending_lane = None
                preempt_ready_time = None
                skip_counts[best_amb] = 0
                current_green = best_amb
                current_duration = EMERGENCY_BASE_TIME + calc_green_time(obs_cars[best_amb])
                phase_start = t
                emergency_active = True
                next_depart = t + FIRST_VEHICLE_TIME if queues[current_green] else t
            continue

        # 5. Deep Sleep / Instant Wake-Up
        if sleeping:
            if total_obs_vehicles > 0 or any_amb:
                sleeping = False
                all_empty_since = None
                if any_amb:
                    wake_lane = next(i for i, a in enumerate(confirmed_amb) if a)
                    current_duration = EMERGENCY_BASE_TIME + calc_green_time(obs_cars[wake_lane])
                    emergency_active = True
                else:
                    wake_lane = max(range(NUM_LANES), key=lambda x: obs_cars[x])
                    current_duration = calc_green_time(obs_cars[wake_lane])
                    emergency_active = False
                current_green = wake_lane
                skip_counts[wake_lane] = 0
                phase_start = t
                next_depart = t + FIRST_VEHICLE_TIME if queues[current_green] else t
            continue
        else:
            if total_obs_vehicles == 0 and not any_amb:
                if all_empty_since is None:
                    all_empty_since = t
                elif (t - all_empty_since) >= SLEEP_IDLE_THRESHOLD - 1e-9:
                    sleeping = True
                    emergency_active = False
                    all_empty_since = None
                    continue
            else:
                all_empty_since = None

        elapsed = t - phase_start
        effective_duration = current_duration + TRANSITION_DELAY

        # 6. Physical vehicle discharge during green phase
        if elapsed <= current_duration + 1e-9:
            q = queues[current_green]
            if q and t >= next_depart - 1e-9:
                v = q.pop(0)
                w = max(0.0, t - v.arrival_time)
                waits.append(w)
                if v.is_amb:
                    amb_waits.append(w)
                next_depart = t + EXTRA_VEHICLE_TIME
            elif not q and t > next_depart:
                next_depart = t

        # 7. Release emergency lock after active emergency cycle completes
        if emergency_active and elapsed >= effective_duration - 1e-9:
            emergency_active = False

        # 8. Emergency Preemption Override (v8.3 lock + safety transition)
        amb_candidates = [i for i in range(NUM_LANES) if confirmed_amb[i] and i != current_green]
        if not emergency_active and amb_candidates:
            best_amb = max(amb_candidates, key=lambda i: skip_counts[i])
            preempt_pending_lane = best_amb
            preempt_ready_time = t + TRANSITION_DELAY
            continue

        # 9. Normal Cycle Decision Engine (Smart Round-Robin + Density Override)
        if elapsed >= effective_duration - 1e-9:
            for i in range(NUM_LANES):
                if i != current_green and obs_cars[i] > 0:
                    skip_counts[i] += 1

            waiting_lanes = [i for i in range(NUM_LANES) if i != current_green and obs_cars[i] > 0]

            starving_lane = -1
            max_skip = 0
            for i in waiting_lanes:
                if skip_counts[i] >= STARVATION_LIMIT and skip_counts[i] > max_skip:
                    max_skip = skip_counts[i]
                    starving_lane = i

            if starving_lane != -1:
                next_lane = starving_lane
            elif not waiting_lanes:
                if obs_cars[current_green] > 0:
                    next_lane = current_green
                else:
                    next_lane = (current_green + 1) % NUM_LANES
            else:
                next_seq = -1
                for offset in range(1, NUM_LANES):
                    probe = (current_green + offset) % NUM_LANES
                    if obs_cars[probe] > 0:
                        next_seq = probe
                        break

                max_lane = max(waiting_lanes, key=lambda x: obs_cars[x])
                if next_seq != -1 and max_lane != next_seq:
                    diff = obs_cars[max_lane] - obs_cars[next_seq]
                    next_lane = max_lane if diff >= 2 else next_seq
                else:
                    next_lane = next_seq

            skip_counts[next_lane] = 0
            current_green = next_lane
            current_duration = calc_green_time(obs_cars[current_green])
            phase_start = t
            next_depart = t + FIRST_VEHICLE_TIME if queues[current_green] else t

    for lane in range(NUM_LANES):
        for v in queues[lane]:
            w = max(0.0, SIM_DURATION - v.arrival_time)
            waits.append(w)
            if v.is_amb:
                amb_waits.append(w)

    return {
        "mean_wait_s": float(np.mean(waits)) if waits else 0.0,
        "total_wait_s": float(np.sum(waits)),
        "served_count": len(waits) - sum(len(q) for q in queues),
        "amb_mean_wait_s": float(np.mean(amb_waits)) if amb_waits else np.nan,
        "dropped": dropped,
    }


def cohens_d_pooled(x: np.ndarray, y: np.ndarray) -> float:
    """Pooled-SD Cohen's d (conservative effect size metric)."""
    sx = np.std(x, ddof=1)
    sy = np.std(y, ddof=1)
    s_pooled = math.sqrt((sx**2 + sy**2) / 2.0)
    return float((np.mean(x) - np.mean(y)) / s_pooled) if s_pooled > 0 else 0.0


def format_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Round fuel/CO2 columns to 4 decimals and all other floats to 2 decimals."""
    cleaned = df.copy()
    for col in cleaned.columns:
        if pd.api.types.is_float_dtype(cleaned[col]):
            decimals = 4 if ("fuel" in col.lower() or "co2" in col.lower()) else 2
            cleaned[col] = cleaned[col].round(decimals)
    return cleaned


def annotate_bars(ax, bars, errs, fmt="{:.1f}s", pad=1.2, bold=False):
    for bar, err in zip(bars, errs):
        y = bar.get_height() + err + pad
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            fmt.format(bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold" if bold else "normal",
        )


def main():
    # ==========================================================================
    #  RUN 180 PAIRED TRIALS ACROSS ALL DETECTION RECALL LEVELS
    # ==========================================================================
    rng = random.Random(RANDOM_SEED)
    scenarios = ["Unbalanced", "Balanced", "Emergency"]
    rows = []
    trial_id = 1

    for scen in scenarios:
        for _ in range(TRIALS_PER_SCENARIO):
            arrivals = generate_arrivals(scen, rng)
            res_fix = simulate_fixed(arrivals)
            res_100 = simulate_adaptive_v83(arrivals, detection_recall=1.00, obs_seed=trial_id * 100 + 1)
            res_95  = simulate_adaptive_v83(arrivals, detection_recall=0.95, obs_seed=trial_id * 100 + 2)
            res_90  = simulate_adaptive_v83(arrivals, detection_recall=0.90, obs_seed=trial_id * 100 + 3)

            def calc_red(base_val: float, test_val: float) -> float:
                return ((base_val - test_val) / base_val * 100.0) if base_val > 0 else 0.0

            wait_saved_s = res_fix["total_wait_s"] - res_100["total_wait_s"]
            fuel_saved_L = wait_saved_s * IDLE_FUEL_L_PER_SEC
            co2_saved_kg = fuel_saved_L * CO2_KG_PER_LITER

            rows.append({
                "Trial_ID": trial_id,
                "Scenario": scen,
                "Total_Vehicles": len(arrivals),
                "Fixed_Mean_Wait_s": res_fix["mean_wait_s"],
                "Adaptive_100_Wait_s": res_100["mean_wait_s"],
                "Adaptive_95_Wait_s": res_95["mean_wait_s"],
                "Adaptive_90_Wait_s": res_90["mean_wait_s"],
                "Red_100_Pct": calc_red(res_fix["mean_wait_s"], res_100["mean_wait_s"]),
                "Red_95_Pct": calc_red(res_fix["mean_wait_s"], res_95["mean_wait_s"]),
                "Red_90_Pct": calc_red(res_fix["mean_wait_s"], res_90["mean_wait_s"]),
                "Fixed_Amb_Wait_s": res_fix["amb_mean_wait_s"],
                "Adaptive_100_Amb_Wait_s": res_100["amb_mean_wait_s"],
                "Adaptive_95_Amb_Wait_s": res_95["amb_mean_wait_s"],
                "Adaptive_90_Amb_Wait_s": res_90["amb_mean_wait_s"],
                "Fixed_Dropped": res_fix["dropped"],
                "Adaptive_100_Dropped": res_100["dropped"],
                "Fuel_Saved_L_per_5min": fuel_saved_L,
                "CO2_Saved_kg_per_5min": co2_saved_kg,
            })
            trial_id += 1

    df = pd.DataFrame(rows)

    # ==========================================================================
    #  TABLE 1: PRIMARY STATISTICAL RESULTS (RAW UNROUNDED DATA)
    # ==========================================================================
    print("=" * 98)
    print("TABLE 1: PRIMARY PHASE II RESULTS (N = 180 PAIRED TRIALS | 300s | CAP = 8 | IDEAL 100% DETECTION)")
    print("=" * 98)
    print(f"{'Scenario':<12} | {'Fixed (s)':>13} | {'Adaptive (s)':>13} | {'Red.(%)':>8} | {'t-stat':>8} | {'p-value':>10} | {'Cohen d':>7}")
    print("-" * 98)

    for scen in scenarios + ["OVERALL"]:
        sub = df if scen == "OVERALL" else df[df["Scenario"] == scen]
        fx = sub["Fixed_Mean_Wait_s"].values
        ad = sub["Adaptive_100_Wait_s"].values
        t_stat, p_val = stats.ttest_rel(fx, ad)
        d_val = cohens_d_pooled(fx, ad)
        red_pct = (np.mean(fx) - np.mean(ad)) / np.mean(fx) * 100.0
        p_str = "< 0.0001" if p_val < 1e-4 else f"{p_val:.4f}"
        print(
            f"{scen:<12} | {np.mean(fx):>5.2f} +/- {np.std(fx, ddof=1):<4.2f} | "
            f"{np.mean(ad):>5.2f} +/- {np.std(ad, ddof=1):<4.2f} | {red_pct:>7.2f}% | "
            f"{t_stat:>8.2f} | {p_str:>10} | {d_val:>7.2f}"
        )

    g_unb = df[df["Scenario"] == "Unbalanced"]["Red_100_Pct"].values
    g_bal = df[df["Scenario"] == "Balanced"]["Red_100_Pct"].values
    g_emg = df[df["Scenario"] == "Emergency"]["Red_100_Pct"].values
    f_red, p_red = stats.f_oneway(g_unb, g_bal, g_emg)

    w_groups = [df[df["Scenario"] == s]["Adaptive_100_Wait_s"].values for s in scenarios]
    f_wait, p_wait = stats.f_oneway(*w_groups)

    print("=" * 98)
    print(f"One-Way ANOVA (Reduction % across 3 scenarios)   : F = {f_red:.2f}, p = {'< 0.0001' if p_red < 1e-4 else f'{p_red:.4f}'}")
    print(f"One-Way ANOVA (Adaptive Wait across 3 scenarios) : F = {f_wait:.2f}, p = {'< 0.0001' if p_wait < 1e-4 else f'{p_wait:.4f}'}")

    emg_df = df[df["Scenario"] == "Emergency"].dropna(subset=["Fixed_Amb_Wait_s", "Adaptive_100_Amb_Wait_s"])
    fx_amb = emg_df["Fixed_Amb_Wait_s"].values
    ad_amb = emg_df["Adaptive_100_Amb_Wait_s"].values
    t_amb, p_amb = stats.ttest_rel(fx_amb, ad_amb)
    d_amb = cohens_d_pooled(fx_amb, ad_amb)
    amb_red_pct = (np.mean(fx_amb) - np.mean(ad_amb)) / np.mean(fx_amb) * 100.0

    print(
        f"Ambulance EVP Wait (n={len(emg_df)}): Fixed = {np.mean(fx_amb):.2f} +/- {np.std(fx_amb, ddof=1):.2f}s | "
        f"Adaptive = {np.mean(ad_amb):.2f} +/- {np.std(ad_amb, ddof=1):.2f}s | "
        f"Red. = {amb_red_pct:.2f}% (t = {t_amb:.2f}, p {'< 0.0001' if p_amb < 1e-4 else f'= {p_amb:.4f}'}, d = {d_amb:.2f})"
    )

    mean_fuel_5min = df["Fuel_Saved_L_per_5min"].mean()
    mean_co2_5min = df["CO2_Saved_kg_per_5min"].mean()
    annual_fuel_L = mean_fuel_5min * 144 * 365
    annual_co2_kg = mean_co2_5min * 144 * 365

    print("-" * 98)
    print(f"Idling Fuel Saved (Avg per 5-min): {mean_fuel_5min:.4f} L | CO2 Reduced: {mean_co2_5min:.4f} kg")
    print(f"Extrapolated Annual Savings (1 intersection, 12h/day): {annual_fuel_L:,.1f} L fuel | {annual_co2_kg:,.1f} kg CO2")
    print(f"Overflow Check (Mean Dropped/Trial): Fixed = {df['Fixed_Dropped'].mean():.2f}, Adaptive = {df['Adaptive_100_Dropped'].mean():.2f}")

    # ==========================================================================
    #  TABLE 2: DETECTION RECALL SENSITIVITY ANALYSIS (100% vs. 95% vs. 90%)
    # ==========================================================================
    print("\n" + "=" * 98)
    print("TABLE 2: SENSITIVITY ANALYSIS UNDER IMPERFECT DETECTION (N = 180 OVERALL | EVP n = 60)")
    print("=" * 98)
    print(f"{'Recall Level':<16} | {'Mean Wait (s)':>13} | {'vs Fixed':>9} | {'t-stat':>8} | {'p-value':>10} | {'Cohen d':>7} | {'Amb Wait (s)':>13}")
    print("-" * 98)

    sens_rows = []
    fx_all = df["Fixed_Mean_Wait_s"].values

    for pct_lbl, col_w, col_a in [
        ("100% (Ideal)", "Adaptive_100_Wait_s", "Adaptive_100_Amb_Wait_s"),
        ("95% Recall",   "Adaptive_95_Wait_s",  "Adaptive_95_Amb_Wait_s"),
        ("90% Recall",   "Adaptive_90_Wait_s",  "Adaptive_90_Amb_Wait_s"),
    ]:
        ad_all = df[col_w].values
        t_s, p_s = stats.ttest_rel(fx_all, ad_all)
        d_s = cohens_d_pooled(fx_all, ad_all)
        red_s = (np.mean(fx_all) - np.mean(ad_all)) / np.mean(fx_all) * 100.0
        p_str = "< 0.0001" if p_s < 1e-4 else f"{p_s:.4f}"

        amb_vals = df[df["Scenario"] == "Emergency"][col_a].dropna().values
        amb_mean = float(np.mean(amb_vals))
        amb_std = float(np.std(amb_vals, ddof=1))

        print(
            f"{pct_lbl:<16} | {np.mean(ad_all):>5.2f} +/- {np.std(ad_all, ddof=1):<4.2f} | "
            f"{red_s:>8.2f}% | {t_s:>8.2f} | {p_str:>10} | {d_s:>7.2f} | "
            f"{amb_mean:>5.2f} +/- {amb_std:<4.2f}"
        )

        sens_rows.append({
            "Detection_Recall": pct_lbl,
            "Mean_Wait_s": round(float(np.mean(ad_all)), 2),
            "SD_Wait_s": round(float(np.std(ad_all, ddof=1)), 2),
            "Reduction_vs_Fixed_Pct": round(red_s, 2),
            "t_stat": round(float(t_s), 2),
            "p_value": p_str,
            "Cohens_d": round(d_s, 2),
            "Amb_Mean_Wait_s": round(amb_mean, 2),
            "Amb_SD_Wait_s": round(amb_std, 2),
        })

    print("=" * 98)
    sens_df = pd.DataFrame(sens_rows)

    # Save formatted CSV outputs matching the repository files
    format_dataframe(df).to_csv("phase2_180_trials_results_clean.csv", index=False)
    sens_df.to_csv("phase2_sensitivity_summary.csv", index=False)

    # ==========================================================================
    #  GENERATE REPORT-READY CHARTS (300 DPI)
    # ==========================================================================
    mpl_ver = tuple(int(p) for p in matplotlib.__version__.split(".")[:2])
    plt.rcParams.update({"font.size": 10})

    # Figure 1: Waiting Time & ANOVA Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    x, w = np.arange(len(scenarios)), 0.35

    fix_means = [df[df["Scenario"] == s]["Fixed_Mean_Wait_s"].mean() for s in scenarios]
    fix_stds  = [df[df["Scenario"] == s]["Fixed_Mean_Wait_s"].std() for s in scenarios]
    adp_means = [df[df["Scenario"] == s]["Adaptive_100_Wait_s"].mean() for s in scenarios]
    adp_stds  = [df[df["Scenario"] == s]["Adaptive_100_Wait_s"].std() for s in scenarios]

    b1 = ax1.bar(x - w / 2, fix_means, w, yerr=fix_stds, capsize=4, label="Fixed-Time (20s)", color="#C44E52", alpha=0.9)
    b2 = ax1.bar(x + w / 2, adp_means, w, yerr=adp_stds, capsize=4, label="Adaptive YOLOv8 (v8.3)", color="#55A868", alpha=0.9)
    annotate_bars(ax1, b1, fix_stds, "{:.1f}s", pad=1.0)
    annotate_bars(ax1, b2, adp_stds, "{:.1f}s", pad=1.0)
    ax1.set_ylim(0, max(m + s for m, s in zip(fix_means, fix_stds)) + 8)
    ax1.set_title("Mean Vehicle Waiting Time by Scenario (N = 180)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios)
    ax1.set_ylabel("Mean Waiting Time (seconds)")
    ax1.legend(loc="upper right")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    bp_kwargs = {"patch_artist": True}
    bp_kwargs["tick_labels" if mpl_ver >= (3, 9) else "labels"] = scenarios
    bp = ax2.boxplot([g_unb, g_bal, g_emg], **bp_kwargs)
    for patch, c in zip(bp["boxes"], ["#4C72B0", "#64B5CD", "#DD8452"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax2.set_title("Waiting Time Reduction (%) Distribution (ANOVA)")
    ax2.set_ylabel("Improvement over Fixed-Time (%)")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("phase2_waiting_time_comparison_clean.png", dpi=300)
    plt.close(fig)

    # Figure 2: Ambulance EVP & Hourly CO2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)
    amb_m = [np.mean(fx_amb), np.mean(ad_amb)]
    amb_s = [np.std(fx_amb, ddof=1), np.std(ad_amb, ddof=1)]
    amb_bars = ax1.bar(
        ["Fixed-Time\n(20s Cycle)", "Adaptive v8.3\n(EVP Enabled)"],
        amb_m, yerr=amb_s, capsize=5, color=["#C44E52", "#4C72B0"], width=0.48,
    )
    annotate_bars(ax1, amb_bars, amb_s, "{:.1f}s", pad=1.2, bold=True)
    ax1.set_ylim(0, max(m + s for m, s in zip(amb_m, amb_s)) + 8)
    ax1.set_title(f"Emergency Vehicle Waiting Time (EVP, -{amb_red_pct:.1f}%)")
    ax1.set_ylabel("Ambulance Waiting Time (seconds)")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    co2_by_scen = [df[df["Scenario"] == s]["CO2_Saved_kg_per_5min"].mean() * 12.0 for s in scenarios]
    c_bars = ax2.bar(scenarios, co2_by_scen, color=["#55A868", "#64B5CD", "#DD8452"], width=0.5)
    annotate_bars(ax2, c_bars, [0, 0, 0], "{:.2f} kg/h", pad=0.15)
    ax2.set_ylim(0, max(co2_by_scen) + 1.1)
    ax2.set_title("Conservative Hourly CO2 Savings per Intersection")
    ax2.set_ylabel("CO2 Reduced (kg / hour)")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("phase2_evp_and_emissions_clean.png", dpi=300)
    plt.close(fig)

    # Figure 3: Sensitivity Analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    means_s = [np.mean(fx_all), sens_df.loc[0, "Mean_Wait_s"], sens_df.loc[1, "Mean_Wait_s"], sens_df.loc[2, "Mean_Wait_s"]]
    stds_s  = [np.std(fx_all, ddof=1), sens_df.loc[0, "SD_Wait_s"], sens_df.loc[1, "SD_Wait_s"], sens_df.loc[2, "SD_Wait_s"]]
    s_bars = ax1.bar(
        ["Fixed-Time\n(20s)", "Adaptive\n100% Recall", "Adaptive\n95% Recall", "Adaptive\n90% Recall"],
        means_s, yerr=stds_s, capsize=4, color=["#C44E52", "#55A868", "#64B5CD", "#DD8452"], width=0.55,
    )
    annotate_bars(ax1, s_bars, stds_s, "{:.2f}s", pad=1.0)
    ax1.set_ylim(0, max(m + s for m, s in zip(means_s, stds_s)) + 6)
    ax1.set_title("Sensitivity Analysis: Overall Mean Wait Time (N = 180)")
    ax1.set_ylabel("Mean Waiting Time (seconds)")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    amb_means_s = [np.mean(fx_amb), sens_df.loc[0, "Amb_Mean_Wait_s"], sens_df.loc[1, "Amb_Mean_Wait_s"], sens_df.loc[2, "Amb_Mean_Wait_s"]]
    amb_stds_s  = [np.std(fx_amb, ddof=1), sens_df.loc[0, "Amb_SD_Wait_s"], sens_df.loc[1, "Amb_SD_Wait_s"], sens_df.loc[2, "Amb_SD_Wait_s"]]
    a_bars = ax2.bar(
        ["Fixed-Time\n(20s)", "EVP\n100% Recall", "EVP\n95% Recall", "EVP\n90% Recall"],
        amb_means_s, yerr=amb_stds_s, capsize=4, color=["#C44E52", "#4C72B0", "#64B5CD", "#DD8452"], width=0.55,
    )
    annotate_bars(ax2, a_bars, amb_stds_s, "{:.2f}s", pad=1.2)
    ax2.set_ylim(0, max(m + s for m, s in zip(amb_means_s, amb_stds_s)) + 8)
    ax2.set_title("Sensitivity Analysis: Ambulance EVP Wait Time (n = 60)")
    ax2.set_ylabel("Ambulance Waiting Time (seconds)")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("phase2_sensitivity_analysis_clean.png", dpi=300)
    plt.close(fig)

    print("\nSaved files:")
    print("  - phase2_180_trials_results_clean.csv")
    print("  - phase2_sensitivity_summary.csv")
    print("  - phase2_waiting_time_comparison_clean.png")
    print("  - phase2_evp_and_emissions_clean.png")
    print("  - phase2_sensitivity_analysis_clean.png")


if __name__ == "__main__":
    main()