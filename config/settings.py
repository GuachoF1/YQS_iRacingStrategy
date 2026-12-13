import json
import os
from dataclasses import dataclass, field
from typing import List, Optional
from config.driver_roster import DriverEntry

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("PITWALL_DATA_DIR", BASE_DIR)



@dataclass
class CarTrackProfile:
    name: str
    LICO_PROFILE_ID: str
    RACE_DURATION_MIN: float
    TANK_CAPACITY_L: float
    RESERVE_FUEL_L: float
    PIT_LANE_LOSS_S: float
    REFUEL_RATE_LPS: float
    TIRE_CHANGE_TIME_S: float
    TIRES_CONCURRENT_WITH_FUEL: bool
    MAX_STINT_LAPS_TIRES: Optional[int]
    TARGET_FUEL_SAVE_PER_LAP: float
    MAX_LICO_TARGET_L: float = 0.60
    OUTLAP_WARMUP_PENALTY_S: float = 1.2
    TIRE_DEG_LINEAR_S_PER_LAP: float = 0.035
    TIRE_CLIFF_LAP: int = 45
    TIRE_CLIFF_EXTRA_S_PER_LAP: float = 0.08
    FUEL_WEIGHT_PENALTY_S_PER_L: float = 0.0035
    REF_TRACK_TEMP_C: float = 28.0
    CURRENT_TRACK_TEMP_C: float = 28.0
    TEMP_SENSITIVITY_S_PER_C: float = 0.0
    WEATHER_PACE_MULTIPLIER: float = 1.0
    DRIVER_SWAP_TIME_S: float = 15.0
    TEAM_ROSTER: List[DriverEntry] = field(default_factory=list)
    favorite_strategy: dict = field(default_factory=dict)


def load_active_profile(
    events_path=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config/events_config.json"),
        members_path: str = os.path.join(DATA_DIR, "config/team_members.json"),
) -> CarTrackProfile:
    with open(events_path, "r", encoding="utf-8") as f:
        ev_data = json.load(f)

    members_by_id = {}
    if os.path.exists(members_path):
        with open(members_path, "r", encoding="utf-8") as f:
            for m in json.load(f):
                members_by_id[int(m["driver_id"])] = m

    active_key = ev_data["active_event_key"]
    raw = dict(ev_data["events"][active_key])
    participants = raw.pop("participants", [])

    roster = []
    for p in participants:
        if not p.get("participating", True):
            continue
        d_id = int(p["driver_id"])
        m = members_by_id.get(d_id, {})
        roster.append(DriverEntry(
            driver_id=d_id,
            name=m.get("name", f"Driver {d_id}"),
            pace_delta_s=float(m.get("default_pace_delta_s", 0.0)),
            max_consecutive_stints=int(p.get("max_consecutive_stints", m.get("default_max_consecutive_stints", 2))),
            min_rest_stints=int(p.get("min_rest_stints", m.get("default_min_rest_stints", 1))),
            unavailable_hours=[tuple(w) for w in p.get("unavailable_hours", [])],
            target_share_weight=float(p.get("target_share_weight", 1.0)),
        ))

    return CarTrackProfile(**raw, TEAM_ROSTER=roster)


ACTIVE_PROFILE = load_active_profile()
