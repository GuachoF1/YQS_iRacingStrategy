import math
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
from pace_model import PaceModel
from driver_roster import (
    DriverEntry,
    select_driver_for_stint,
    summarize_driver_times,
)


@dataclass
class StintConfig:
    stint_number: int
    laps: int
    fuel_loaded_l: float
    fuel_save_target_l: float
    change_tires: bool = True
    tire_age_start_laps: int = 0
    fuel_added_l: float = 0.0
    fuel_target_in_tank_l: float = 0.0
    driver_name: str = "Driver A"
    driver_id: int = 0
    driver_pace_delta_s: float = 0.0
    traffic_loss_s_per_lap: float = 0.0


@dataclass
class StrategyResult:
    strategy_name: str
    num_stops: int
    tire_changes: int
    total_laps: int
    total_race_time_s: float
    total_pit_time_s: float
    avg_race_lap_s: float
    avg_fuel_save_l: float
    delta_to_best_s: float = 0.0
    lap_diff_to_best: int = 0
    stints: List[StintConfig] = field(default_factory=list)
    lap_trace: list = field(default_factory=list)
    driver_summary: list = field(default_factory=list)


def interpolate_lico_point(fuel_curve, desired_save_l):
    if desired_save_l <= 1e-6:
        return 0.0, 0.0
    saves = np.array([pt["fuel_saved"] for pt in fuel_curve], dtype=float)
    losses = np.array([pt["time_loss"] for pt in fuel_curve], dtype=float)
    order = np.argsort(saves)
    saves, losses = saves[order], losses[order]
    if desired_save_l > float(saves[-1]) + 1e-6:
        return None, None
    return desired_save_l, float(np.interp(desired_save_l, saves, losses))


def simulate_stint_plan(
    stints, base_lap_time_s, base_fuel_burn_l, fuel_curve,
    current_fuel_l, tank_capacity_l, reserve_fuel_l,
    pit_lane_loss_s, refuel_rate_lps, tire_change_time_s,
    tires_concurrent, remaining_race_time_s,
    pace_model: PaceModel = None,
    roster: Optional[List[DriverEntry]] = None,
    driver_swap_time_s: float = 0.0,
):
    if pace_model is None:
        pace_model = PaceModel()

    total_time_s, total_pit_s, total_laps, total_saved = 0.0, 0.0, 0, 0.0
    tire_changes, fuel_on_board = 0, current_fuel_l
    lap_trace, executed_stints = [], []
    drive_time_by_id = {d.driver_id: 0.0 for d in (roster or [])}
    recent_driver_ids = []

    for idx, st in enumerate(stints):
        if total_time_s >= remaining_race_time_s:
            break

        assigned_drv = select_driver_for_stint(
            roster or [], idx, total_time_s, remaining_race_time_s,
            drive_time_by_id, recent_driver_ids
        )
        drv_burn_base = base_fuel_burn_l * assigned_drv.fuel_burn_multiplier
        is_driver_swap = (
            idx > 0 and len(recent_driver_ids) > 0
            and assigned_drv.driver_id != recent_driver_ids[-1]
        )

        pit_loss_s, fuel_add = 0.0, 0.0
        if idx > 0:
            rem_time = max(0.0, remaining_race_time_s - total_time_s)
            est_rem_laps = math.ceil(rem_time / base_lap_time_s) + 1
            actual_stint_laps_cap = min(st.laps, est_rem_laps)
            saved_preview, _ = interpolate_lico_point(
                fuel_curve, st.fuel_save_target_l
            )
            if saved_preview is None:
                return None

            needed_fuel = (
                actual_stint_laps_cap * (drv_burn_base - saved_preview)
                + reserve_fuel_l
            )
            if needed_fuel > tank_capacity_l + 1e-3:
                return None
            fuel_add = max(0.0, needed_fuel - fuel_on_board)

            refuel_s = fuel_add / max(refuel_rate_lps, 0.1)
            tires_s = tire_change_time_s if st.change_tires else 0.0
            swap_s = driver_swap_time_s if is_driver_swap else 0.0
            service_s = max(tires_s, swap_s)
            box_s = (
                max(refuel_s, service_s)
                if tires_concurrent else (refuel_s + service_s)
            )
            pit_loss_s = pit_lane_loss_s + box_s
            total_pit_s += pit_loss_s
            fuel_on_board += fuel_add
            if st.change_tires:
                tire_changes += 1

        tank_at_stint_start = fuel_on_board
        saved_l, lico_pen_s = interpolate_lico_point(
            fuel_curve, st.fuel_save_target_l
        )
        if saved_l is None:
            return None

        burn_l = drv_burn_base - saved_l
        laps_run_in_stint = 0
        stint_elapsed_s = 0.0

        for lap_i in range(st.laps):
            tire_age = st.tire_age_start_laps + lap_i
            drive_t = pace_model.predict_lap_time(
                base_lap_time_s=base_lap_time_s,
                lico_penalty_s=lico_pen_s,
                tire_age_laps=tire_age,
                fuel_in_tank_l=max(0.0, fuel_on_board - 0.5 * burn_l),
                driver_pace_delta_s=assigned_drv.pace_delta_s,
                traffic_loss_s=st.traffic_loss_s_per_lap,
            )

            lap_total_t = drive_t + (pit_loss_s if lap_i == 0 else 0.0)
            total_time_s += lap_total_t
            stint_elapsed_s += lap_total_t
            fuel_on_board -= burn_l
            total_laps += 1
            total_saved += saved_l
            laps_run_in_stint += 1

            lap_trace.append({
                "lap": total_laps, "stint": st.stint_number,
                "driver": assigned_drv.name,
                "tire_age": tire_age, "drive_time_s": drive_t,
                "lap_time_s": lap_total_t, "cum_time_s": total_time_s,
                "fuel_rem_l": fuel_on_board, "fuel_save_l": saved_l,
                "pit_stop": (idx > 0 and lap_i == 0),
            })

            if total_time_s >= remaining_race_time_s:
                break

        if fuel_on_board < reserve_fuel_l - 1e-3:
            return None

        drive_time_by_id[assigned_drv.driver_id] = (
            drive_time_by_id.get(assigned_drv.driver_id, 0.0) + stint_elapsed_s
        )
        recent_driver_ids.append(assigned_drv.driver_id)

        executed_stints.append(StintConfig(
            stint_number=st.stint_number, laps=laps_run_in_stint,
            fuel_loaded_l=round(laps_run_in_stint * burn_l, 2),
            fuel_save_target_l=st.fuel_save_target_l,
            change_tires=st.change_tires,
            tire_age_start_laps=st.tire_age_start_laps,
            fuel_added_l=round(fuel_add, 1),
            fuel_target_in_tank_l=round(tank_at_stint_start, 1),
            driver_name=assigned_drv.name,
            driver_id=assigned_drv.driver_id,
            driver_pace_delta_s=assigned_drv.pace_delta_s,
            traffic_loss_s_per_lap=st.traffic_loss_s_per_lap,
        ))
        if total_time_s >= remaining_race_time_s:
            break

    if total_time_s < remaining_race_time_s:
        return None

    avg_race_lap = total_time_s / max(total_laps, 1)
    for row in lap_trace:
        row["delta_vs_avg_s"] = row["cum_time_s"] - (row["lap"] * avg_race_lap)

    return {
        "num_stops": len(executed_stints) - 1,
        "total_laps": total_laps,
        "total_race_time_s": total_time_s,
        "total_pit_time_s": total_pit_s,
        "avg_race_lap_s": avg_race_lap,
        "avg_fuel_save_l": total_saved / max(total_laps, 1),
        "tire_changes": tire_changes,
        "stints": executed_stints,
        "lap_trace": lap_trace,
        "driver_summary": summarize_driver_times(
            roster or [], drive_time_by_id, total_time_s
        ),
    }
def evaluate_endurance_strategies(
    remaining_race_time_s, current_fuel_l, base_lap_time_s, base_fuel_burn_l,
    fuel_curve, tank_capacity_l, reserve_fuel_l=1.5, pit_lane_loss_s=38.0,
    refuel_rate_lps=2.4, tire_change_time_s=14.0, tires_concurrent=True,
    max_stint_laps_tires=None, pace_model: PaceModel = None,
    roster: Optional[List[DriverEntry]] = None, driver_swap_time_s: float = 0.0,
) -> List[StrategyResult]:
    usable_tank = max(tank_capacity_l - reserve_fuel_l, 1.0)
    usable_curr = max(current_fuel_l - reserve_fuel_l, 0.0)
    est_laps = max(1, math.ceil(remaining_race_time_s / base_lap_time_s))

    max_push_laps = int(math.floor(usable_tank / base_fuel_burn_l))
    if max_stint_laps_tires:
        max_push_laps = min(max_push_laps, max_stint_laps_tires)
    max_push_laps = max(1, max_push_laps)

    s1_push = min(max_push_laps, int(math.floor(usable_curr / base_fuel_burn_l)))
    base_stops = math.ceil(max(0, est_laps - s1_push) / max_push_laps)

    best_per_name = {}
    for num_stops in range(base_stops, max(-1, base_stops - 4), -1):
        num_stints = num_stops + 1
        if max_stint_laps_tires and est_laps > num_stints * max_stint_laps_tires:
            continue

        for target_laps in range(max(1, est_laps - 12), est_laps + 4):
            q, rem = divmod(target_laps, num_stints)
            if q <= 0:
                continue

            patterns = []
            bal_laps = [q + 1 if i < rem else q for i in range(num_stints)]
            if not max_stint_laps_tires or max(bal_laps) <= max_stint_laps_tires:
                total_save = max(
                    0.0,
                    target_laps * base_fuel_burn_l
                    - (usable_curr + num_stops * usable_tank),
                )
                patterns.append(
                    ("Uniform Save", bal_laps, [total_save / target_laps] * num_stints)
                )

            if num_stops > 0:
                hi_l = (max_stint_laps_tires or max_push_laps + 6) + 1
                for full_l in range(max_push_laps, hi_l):
                    splash_l = target_laps - num_stops * full_l
                    if 1 <= splash_l < full_l:
                        sp_laps = [full_l] * num_stops + [splash_l]
                        s1_save = max(0.0, base_fuel_burn_l - usable_curr / full_l)
                        full_save = max(0.0, base_fuel_burn_l - usable_tank / full_l)
                        sp_saves = [s1_save] + [full_save] * (num_stops - 1) + [0.0]
                        patterns.append(("Push Final Splash", sp_laps, sp_saves))

            tire_policies = [
                ("All New Tires", [True] * num_stints),
                (
                    "No Tires Splash",
                    [True] * max(1, num_stints - 1)
                    + ([False] if num_stints > 1 else []),
                ),
                ("Double-Stint Tires", [i % 2 == 0 for i in range(num_stints)]),
            ]

            for f_name, laps_list, saves in patterns:
                for t_name, tires in tire_policies:
                    stints, t_age = [], 0
                    for i in range(num_stints):
                        if i > 0 and tires[i]:
                            t_age = 0
                        stints.append(StintConfig(
                            stint_number=i + 1,
                            laps=laps_list[i],
                            fuel_loaded_l=laps_list[i] * (base_fuel_burn_l - saves[i]),
                            fuel_save_target_l=saves[i],
                            change_tires=tires[i],
                            tire_age_start_laps=t_age,
                        ))
                        t_age += laps_list[i]

                    sim = simulate_stint_plan(
                        stints, base_lap_time_s, base_fuel_burn_l, fuel_curve,
                        current_fuel_l, tank_capacity_l, reserve_fuel_l,
                        pit_lane_loss_s, refuel_rate_lps, tire_change_time_s,
                        tires_concurrent,
                        remaining_race_time_s=remaining_race_time_s,
                        pace_model=pace_model,
                        roster=roster,
                        driver_swap_time_s=driver_swap_time_s,
                    )
                    if sim is None:
                        continue

                    actual_stops = sim["num_stops"]
                    is_base = (
                        actual_stops == base_stops
                        and sim["avg_fuel_save_l"] < 1e-4
                        and t_name == "All New Tires"
                    )
                    label = (
                        "Full Push (Baseline)"
                        if is_base
                        else f"{actual_stops}-Stop | {f_name} | {t_name}"
                    )
                    cand = StrategyResult(
                        strategy_name=label,
                        num_stops=actual_stops,
                        tire_changes=sim["tire_changes"],
                        total_laps=sim["total_laps"],
                        total_race_time_s=round(sim["total_race_time_s"], 2),
                        total_pit_time_s=round(sim["total_pit_time_s"], 2),
                        avg_race_lap_s=round(sim["avg_race_lap_s"], 3),
                        avg_fuel_save_l=round(sim["avg_fuel_save_l"], 4),
                        stints=sim["stints"],
                        lap_trace=sim["lap_trace"],
                        driver_summary=sim["driver_summary"],
                    )
                    prev = best_per_name.get(label)
                    if prev is None or (
                        -cand.total_laps, cand.total_race_time_s
                    ) < (-prev.total_laps, prev.total_race_time_s):
                        best_per_name[label] = cand

    ranked = sorted(
        best_per_name.values(),
        key=lambda r: (-r.total_laps, r.total_race_time_s),
    )
    if ranked:
        best = ranked[0]
        for r in ranked:
            r.lap_diff_to_best = r.total_laps - best.total_laps
            r.delta_to_best_s = round(
                r.total_race_time_s - best.total_race_time_s, 2
            )
    return ranked
