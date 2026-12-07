from dataclasses import dataclass
from typing import Optional


@dataclass
class CarTrackProfile:
    # Profile Metadata
    name: str
    cache_file: str

    # --- USER-CONFIGURABLE TELEMETRY & RACE PARAMETERS ---
    IBT_FILE_PATH: str
    RACE_DURATION_MIN: float
    TANK_CAPACITY_L: float
    RESERVE_FUEL_L: float
    PIT_LANE_LOSS_S: float
    REFUEL_RATE_LPS: float
    TIRE_CHANGE_TIME_S: float
    TIRES_CONCURRENT_WITH_FUEL: bool
    MAX_STINT_LAPS_TIRES: Optional[int]
    TARGET_FUEL_SAVE_PER_LAP: float

    # --- USER-CONFIGURABLE COASTING DECELERATION PHYSICS ---
    ROLLING_DECEL: float
    DRAG_COEFF: float

    # --- USER-CONFIGURABLE PACE, TIRE & FUEL-WEIGHT PARAMETERS ---
    MAX_LICO_TARGET_L: float = 0.60
    OUTLAP_WARMUP_PENALTY_S: float = 1.2
    TIRE_DEG_LINEAR_S_PER_LAP: float = 0.035
    TIRE_CLIFF_LAP: int = 45
    TIRE_CLIFF_EXTRA_S_PER_LAP: float = 0.08
    FUEL_WEIGHT_PENALTY_S_PER_L: float = 0.0035

    # --- USER-CONFIGURABLE ENVIRONMENT HOOKS ---
    REF_TRACK_TEMP_C: float = 28.0
    CURRENT_TRACK_TEMP_C: float = 28.0
    TEMP_SENSITIVITY_S_PER_C: float = 0.0
    WEATHER_PACE_MULTIPLIER: float = 1.0

PROFILES = {
    "spa_12h_992_cup": CarTrackProfile(
        name="12h of Spa — Porsche 992 GT3 Cup",
        cache_file="cache_spa_992cup.pkl",
        IBT_FILE_PATH="C:/Users/Guacho/Documents/iRacing/telemetry/porsche9922cup_spa 2024 combined 2026-11-28 20-53-35.ibt",
        RACE_DURATION_MIN=12 * 60,
        TANK_CAPACITY_L=110.0,
        RESERVE_FUEL_L=0.5,
        PIT_LANE_LOSS_S=37.0,
        REFUEL_RATE_LPS=2.5,
        TIRE_CHANGE_TIME_S=20.0,
        TIRES_CONCURRENT_WITH_FUEL=False,
        MAX_STINT_LAPS_TIRES=65,
        TARGET_FUEL_SAVE_PER_LAP=0.35,
        MAX_LICO_TARGET_L=0.60,
        ROLLING_DECEL=0.34622,
        DRAG_COEFF=0.0005628,
        OUTLAP_WARMUP_PENALTY_S=1.2,
        TIRE_DEG_LINEAR_S_PER_LAP=0.035,
        TIRE_CLIFF_LAP=45,
        TIRE_CLIFF_EXTRA_S_PER_LAP=0.08,
        FUEL_WEIGHT_PENALTY_S_PER_L=0.0035,
    ),
    "daytona_24h_p217_lmp2": CarTrackProfile(
        name="24h of Daytona — Dallara P217 LMP2",
        cache_file="cache_daytona_p217.pkl",
        IBT_FILE_PATH="C:/Users/Guacho/Documents/iRacing/telemetry/dallarap217_daytona road 2026.ibt",
        RACE_DURATION_MIN=24 * 60,
        TANK_CAPACITY_L=75.0,
        RESERVE_FUEL_L=0.5,
        PIT_LANE_LOSS_S=31.0,
        REFUEL_RATE_LPS=2.8,
        TIRE_CHANGE_TIME_S=12.5,
        TIRES_CONCURRENT_WITH_FUEL=True,
        MAX_STINT_LAPS_TIRES=85,
        TARGET_FUEL_SAVE_PER_LAP=0.25,
        MAX_LICO_TARGET_L=0.50,
        ROLLING_DECEL=0.42,
        DRAG_COEFF=0.00072,
        OUTLAP_WARMUP_PENALTY_S=1.0,
        TIRE_DEG_LINEAR_S_PER_LAP=0.015,
        TIRE_CLIFF_LAP=60,
        TIRE_CLIFF_EXTRA_S_PER_LAP=0.05,
        FUEL_WEIGHT_PENALTY_S_PER_L=0.0030,
    ),
}

# --- SELECT ACTIVE PROFILE ---
ACTIVE_PROFILE_KEY = "spa_12h_992_cup"
ACTIVE_PROFILE = PROFILES[ACTIVE_PROFILE_KEY]
