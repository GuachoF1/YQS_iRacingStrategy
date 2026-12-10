import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class DriverEntry:
    driver_id: int
    name: str
    pace_delta_s: float = 0.0
    fuel_burn_multiplier: float = 1.0
    tire_deg_multiplier: float = 1.0
    max_consecutive_stints: int = 2
    min_rest_stints: int = 1
    unavailable_hours: List[Tuple[float, float]] = field(default_factory=list)
    target_share_weight: float = 1.0


def hydrate_roster_from_json(
    roster: List[DriverEntry],
    reference_base_lap_s: float,
    reference_fuel_burn_l: float,
    reference_tire_deg_s: float,
    db_path: str = "driver_profiles.json",
) -> List[DriverEntry]:
    """
    Updates DriverEntry pace/fuel/tire multipliers automatically from driver_profiles.json
    whenever a matching driver_id is found; otherwise keeps manual fallback values.
    """
    if not roster or not os.path.exists(db_path):
        return roster

    with open(db_path, "r", encoding="utf-8") as f:
        db = json.load(f)

    by_id = {}
    for entry in db.values():
        d_id = int(entry.get("driver_id", 0))
        if d_id > 0:
            by_id[d_id] = entry

    hydrated = []
    for drv in roster:
        rec = by_id.get(drv.driver_id)
        if rec:
            cal_base = float(rec.get("base_zero_fuel_lap_s", reference_base_lap_s))
            cal_burn = float(rec.get("median_fuel_burn_l", reference_fuel_burn_l))
            cal_deg = float(rec.get("tire_deg_s_per_lap", reference_tire_deg_s))

            pace_delta = cal_base - reference_base_lap_s
            burn_mult = (
                cal_burn / reference_fuel_burn_l
                if reference_fuel_burn_l > 0.1 else 1.0
            )
            deg_mult = (
                cal_deg / reference_tire_deg_s
                if reference_tire_deg_s > 1e-4 else 1.0
            )
            hydrated.append(DriverEntry(
                driver_id=drv.driver_id,
                name=rec.get("driver_name", drv.name),
                pace_delta_s=round(pace_delta, 3),
                fuel_burn_multiplier=round(burn_mult, 4),
                tire_deg_multiplier=round(deg_mult, 4),
                max_consecutive_stints=drv.max_consecutive_stints,
                min_rest_stints=drv.min_rest_stints,
                unavailable_hours=drv.unavailable_hours,
                target_share_weight=drv.target_share_weight,
            ))
        else:
            hydrated.append(drv)
    return hydrated


def is_driver_available(driver: DriverEntry, race_hour: float) -> bool:
    for start_h, end_h in driver.unavailable_hours:
        if start_h <= race_hour < end_h:
            return False
    return True
def select_driver_for_stint(
    roster: List[DriverEntry],
    stint_index: int,
    elapsed_race_time_s: float,
    total_race_time_s: float,
    drive_time_by_id: Dict[int, float],
    recent_driver_ids: List[int],
) -> DriverEntry:
    """
    Picks the best available driver for the upcoming stint by balancing:
    1. Hourly availability windows (e.g., sleep blocks)
    2. Max consecutive stints (veteran double/triple vs rookie single)
    3. Minimum rest stints after finishing a block
    4. Target drive-time share deficit (keeps fair-share compliance on track)
    """
    if not roster:
        return DriverEntry(driver_id=0, name="Driver A")

    race_hour = elapsed_race_time_s / 3600.0
    total_weight = sum(max(d.target_share_weight, 0.1) for d in roster)

    # Check if current driver can continue a multi-stint block
    if recent_driver_ids:
        curr_id = recent_driver_ids[-1]
        consec = 0
        for d_id in reversed(recent_driver_ids):
            if d_id == curr_id:
                consec += 1
            else:
                break
        curr_drv = next((d for d in roster if d.driver_id == curr_id), None)
        if curr_drv and consec < curr_drv.max_consecutive_stints:
            if is_driver_available(curr_drv, race_hour):
                target_s = total_race_time_s * (
                    curr_drv.target_share_weight / total_weight
                )
                if drive_time_by_id.get(curr_id, 0.0) < target_s * 1.05:
                    return curr_drv

    candidates = []
    for drv in roster:
        if not is_driver_available(drv, race_hour):
            continue

        # Check consecutive limit
        consec = 0
        for d_id in reversed(recent_driver_ids):
            if d_id == drv.driver_id:
                consec += 1
            else:
                break
        if consec >= drv.max_consecutive_stints:
            continue

        # Check rest requirement if driver drove recently
        if drv.driver_id in recent_driver_ids and consec == 0:
            last_idx = len(recent_driver_ids) - 1 - recent_driver_ids[::-1].index(drv.driver_id)
            stints_rested = (len(recent_driver_ids) - 1) - last_idx
            if stints_rested < drv.min_rest_stints:
                continue

        target_s = total_race_time_s * (drv.target_share_weight / total_weight)
        deficit_s = target_s - drive_time_by_id.get(drv.driver_id, 0.0)
        candidates.append((deficit_s, -drv.pace_delta_s, drv))

    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return candidates[0][2]

    # Fallback if all drivers are resting/unavailable: pick lowest drive time
    return min(roster, key=lambda d: drive_time_by_id.get(d.driver_id, 0.0))


def summarize_driver_times(
    roster: List[DriverEntry],
    drive_time_by_id: Dict[int, float],
    total_race_time_s: float,
) -> List[dict]:
    if not roster:
        return []
    n_drivers = len(roster)
    # iRacing special event fair share = 1 / N of equal share (i.e. 1 / (N * 4) or >= 25% of equal share)
    min_fair_share_pct = (100.0 / n_drivers) * 0.25
    summary = []
    for drv in roster:
        driven_s = drive_time_by_id.get(drv.driver_id, 0.0)
        pct = (driven_s / max(total_race_time_s, 1.0)) * 100.0
        summary.append({
            "driver_id": drv.driver_id,
            "name": drv.name,
            "driven_s": round(driven_s, 1),
            "share_pct": round(pct, 1),
            "fair_share_ok": pct >= min_fair_share_pct,
        })
    return summary
