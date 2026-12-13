import math
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
from strategy_solver.pace_model import PaceModel
from config.driver_roster import (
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


def reoptimize_constrained_plan(
    sandbox_stints: List[dict],
    remaining_race_time_s: float,
    base_lap_time_s: float,
    base_fuel_burn_l: float,
    fuel_curve: List[dict],
    tank_capacity_l: float,
    reserve_fuel_l: float,
    pit_lane_loss_s: float,
    refuel_rate_lps: float,
    tire_change_time_s: float,
    tires_concurrent: bool,
    max_stint_laps_tires: int,
    pace_model: PaceModel,
    roster: List[DriverEntry],
    driver_swap_time_s: float = 15.0,
) -> Optional[StrategyResult]:
    roster_by_id = {d.driver_id: d for d in roster}
    fallback_drv = roster[0] if roster else DriverEntry(driver_id=0, name="Driver A")

    last_pinned_idx = -1
    for idx, item in enumerate(sandbox_stints[:-1]):
        if any((item.get("_pins") or {}).values()):
            last_pinned_idx = idx

    best_result: Optional[StrategyResult] = None
    base_count = max(1, len(sandbox_stints))
    candidate_counts = sorted({c for c in range(max(1, base_count - 2), base_count + 4)})
    modes = ["even_split", "front_load", "back_load", "push_splash"]
    tire_modes = ["auto_new", "double_stint"]

    for target_stints, split_mode, tire_mode in [
        (c, m, tm) for c in candidate_counts for m in modes for tm in tire_modes
    ]:
        if target_stints <= last_pinned_idx:
            continue

        rem_s = remaining_race_time_s
        total_time_s, total_pit_s, total_laps, total_saved = 0.0, 0.0, 0, 0.0
        tire_changes, fuel_on_board = 0, tank_capacity_l
        lap_trace, executed_stints = [], []
        drive_time_by_id = {d.driver_id: 0.0 for d in roster}
        recent_driver_ids = []
        t_age = 0
        feasible = True

        for idx in range(target_stints):
            if total_time_s >= rem_s:
                break

            is_last = (idx == target_stints - 1)
            src = sandbox_stints[idx] if idx < len(sandbox_stints) else {}
            pins = (src.get("_pins") or {}) if not is_last else {}

            if pins.get("driver") and src.get("driver_id") is not None:
                drv = roster_by_id.get(int(src["driver_id"]), fallback_drv)
            else:
                drv = select_driver_for_stint(
                    roster, idx, total_time_s, rem_s, drive_time_by_id, recent_driver_ids
                )

            drv_full_burn = base_fuel_burn_l * drv.fuel_burn_multiplier
            is_swap = idx > 0 and len(recent_driver_ids) > 0 and drv.driver_id != recent_driver_ids[-1]

            if idx == 0:
                change_tires = False
            elif pins.get("tires"):
                change_tires = bool(src.get("change_tires", True))
            else:
                est_next = max(1, int((tank_capacity_l - reserve_fuel_l) / max(drv_full_burn, 0.1)))
                if tire_mode == "double_stint" and max_stint_laps_tires and (t_age + est_next) <= max_stint_laps_tires:
                    change_tires = False
                else:
                    change_tires = True

            if idx > 0 and change_tires:
                t_age = 0

            rem_stints_after = target_stints - idx
            est_avg_lap = max(base_lap_time_s + drv.pace_delta_s + 0.35, 1.0)
            est_rem_laps = max(1, int(math.ceil(max(0.0, rem_s - total_time_s) / est_avg_lap)))
            max_avail_fuel = float(src["start_fuel_l"]) if (pins.get("fuel") and src.get("start_fuel_l") is not None) else tank_capacity_l
            max_avail_fuel = min(tank_capacity_l, max_avail_fuel)
            if idx > 0 and max_avail_fuel < fuel_on_board - 0.05:
                feasible = False
                break
            max_usable = max_avail_fuel - reserve_fuel_l
            if max_usable <= 0.1:
                feasible = False
                break

            if pins.get("laps") and src.get("laps") is not None and not is_last:
                target_laps = max(1, int(src["laps"]))
            elif is_last:
                target_laps = est_rem_laps
            else:
                ideal_even = max(1, int(round(est_rem_laps / rem_stints_after)))
                max_push = max(1, int(max_usable // drv_full_burn))
                if split_mode == "even_split":
                    target_laps = ideal_even
                elif split_mode == "front_load":
                    target_laps = ideal_even + (1 if idx < target_stints - 2 else -1)
                elif split_mode == "back_load":
                    target_laps = ideal_even + (-1 if idx < target_stints - 2 else 1)
                else:
                    target_laps = max_push
                target_laps = max(1, target_laps)
                if not change_tires and max_stint_laps_tires and (t_age + target_laps) > max_stint_laps_tires:
                    target_laps = max(1, max_stint_laps_tires - t_age)

            req_burn = max_usable / max(1, target_laps)
            if req_burn >= drv_full_burn:
                req_save, actual_burn, lico_pen = 0.0, drv_full_burn, 0.0
            else:
                req_save = drv_full_burn - req_burn
                s_pt, l_pen = interpolate_lico_point(fuel_curve, req_save)
                if s_pt is None:
                    feasible = False
                    break
                actual_burn, lico_pen = drv_full_burn - s_pt, l_pen

            pit_loss_s, fuel_add = 0.0, 0.0
            if idx == 0:
                fuel_on_board = start_fuel
            else:
                fuel_add = max(0.0, start_fuel - fuel_on_board)
                refuel_s = fuel_add / max(refuel_rate_lps, 0.1)
                tires_s = tire_change_time_s if change_tires else 0.0
                swap_s = driver_swap_time_s if is_swap else 0.0
                srv_s = max(tires_s, swap_s)
                box_s = max(refuel_s, srv_s) if tires_concurrent else (refuel_s + srv_s)
                pit_loss_s = pit_lane_loss_s + box_s
                total_pit_s += pit_loss_s
                fuel_on_board = start_fuel
                if change_tires:
                    tire_changes += 1

            tank_start = fuel_on_board
            laps_run, stint_s = 0, 0.0
            lap_i = 0
            while is_last or lap_i < target_laps:
                if is_last and lap_i >= target_laps:
                    target_laps = lap_i + 1
                    if idx > 0 and tank_start < tank_capacity_l - 0.05:
                        extra = min(tank_capacity_l - tank_start, drv_full_burn + 0.15)
                        tank_start = round(min(tank_capacity_l, tank_start + extra), 1)
                        fuel_add += extra
                        fuel_on_board += extra
                        usable = tank_start - reserve_fuel_l
                        new_ref = fuel_add / max(refuel_rate_lps, 0.1)
                        new_box = max(new_ref, srv_s) if tires_concurrent else (new_ref + srv_s)
                        add_pit = (pit_lane_loss_s + new_box) - pit_loss_s
                        pit_loss_s += add_pit
                        total_pit_s += add_pit
                        total_time_s += add_pit
                        stint_s += add_pit
                    req_burn = usable / target_laps
                    if req_burn >= drv_full_burn:
                        req_save, actual_burn, lico_pen = 0.0, drv_full_burn, 0.0
                    else:
                        req_save = drv_full_burn - req_burn
                        s_pt, l_pen = interpolate_lico_point(fuel_curve, req_save)
                        if s_pt is None:
                            feasible = False
                            break
                        actual_burn, lico_pen = drv_full_burn - s_pt, l_pen

                drive_t = pace_model.predict_lap_time(
                    base_lap_time_s=base_lap_time_s,
                    lico_penalty_s=lico_pen,
                    tire_age_laps=t_age,
                    fuel_in_tank_l=max(0.0, fuel_on_board - 0.5 * actual_burn),
                    driver_pace_delta_s=drv.pace_delta_s,
                )
                lap_t = drive_t + (pit_loss_s if lap_i == 0 else 0.0)
                total_time_s += lap_t
                stint_s += lap_t
                fuel_on_board -= actual_burn
                total_laps += 1
                total_saved += req_save
                laps_run += 1
                t_age += 1
                lap_i += 1
                lap_trace.append({
                    "lap": total_laps, "stint": idx + 1, "driver": drv.name,
                    "tire_age": t_age - 1, "drive_time_s": drive_t, "lap_time_s": lap_t,
                    "cum_time_s": total_time_s, "fuel_rem_l": fuel_on_board,
                    "fuel_save_l": req_save, "pit_stop": (idx > 0 and lap_i == 0),
                })
                if total_time_s >= rem_s:
                    break

            if not feasible or fuel_on_board < reserve_fuel_l - 0.05:
                feasible = False
                break

            drive_time_by_id[drv.driver_id] = drive_time_by_id.get(drv.driver_id, 0.0) + stint_s
            recent_driver_ids.append(drv.driver_id)
            executed_stints.append(StintConfig(
                stint_number=idx + 1, laps=laps_run,
                fuel_loaded_l=round(laps_run * actual_burn, 2),
                fuel_save_target_l=round(req_save, 4),
                change_tires=change_tires, tire_age_start_laps=t_age - laps_run,
                fuel_added_l=round(fuel_add, 1), fuel_target_in_tank_l=round(tank_start, 1),
                driver_name=drv.name, driver_id=drv.driver_id,
                driver_pace_delta_s=drv.pace_delta_s,
            ))
            if total_time_s >= rem_s:
                break

        if not feasible or total_time_s < rem_s:
            continue

        cand = StrategyResult(
            strategy_name="Re-Optimized Around Pins",
            num_stops=len(executed_stints) - 1,
            tire_changes=tire_changes,
            total_laps=total_laps,
            total_race_time_s=round(total_time_s, 2),
            total_pit_time_s=round(total_pit_s, 2),
            avg_race_lap_s=round(total_time_s / max(total_laps, 1), 3),
            avg_fuel_save_l=round(total_saved / max(total_laps, 1), 4),
            delta_to_best_s=0.0,
            lap_diff_to_best=0,
            stints=executed_stints,
            lap_trace=lap_trace,
            driver_summary=summarize_driver_times(roster, drive_time_by_id, total_time_s),
        )
        if best_result is None or (cand.total_laps, -cand.total_race_time_s) > (best_result.total_laps, -best_result.total_race_time_s):
            best_result = cand

    return best_result
