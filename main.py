import os
import pickle
from config.settings import ACTIVE_PROFILE
from telemetry.ibt_parser import extract_fastest_lap_from_ibt
from strategy_solver.physics_sim import optimize_equimarginal_lico
from strategy_solver.pace_model import PaceModel
from config.driver_roster import hydrate_roster_from_json
from strategy_solver.strategy_optimizer import evaluate_endurance_strategies
from pitwall.visualizer import (
    plot_validation_charts,
    plot_strategy_comparison,
)

FORCE_RECOMPUTE = 1


def format_hms(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def main():
    cfg = ACTIVE_PROFILE
    print(f"=== iRacing Endurance Optimizer: {cfg.name} ===")

    if os.path.exists(cfg.cache_file) and not FORCE_RECOMPUTE:
        print(f"Loading cached telemetry & LiCo physics from {cfg.cache_file}...")
        with open(cfg.cache_file, "rb") as f:
            cache = pickle.load(f)
        df_lap = cache["df_lap"]
        fastest_time = cache["fastest_time"]
        base_fuel_burn = cache["base_fuel_burn"]
        opt_res = cache["opt_res"]
        fuel_curve = cache["fuel_curve"]
    else:
        print(f"Parsing telemetry from: {cfg.IBT_FILE_PATH}")
        df_lap, fastest_time, base_fuel_burn = (
            extract_fastest_lap_from_ibt(cfg.IBT_FILE_PATH)
        )
        print("Computing equimarginal Lift-and-Coast curve...")
        opt_res, fuel_curve = optimize_equimarginal_lico(
            lap_df=df_lap,
            target_fuel_save_per_lap=cfg.TARGET_FUEL_SAVE_PER_LAP,
            rolling_decel=cfg.ROLLING_DECEL,
            drag_coeff=cfg.DRAG_COEFF,
            mode="zone",
            max_target_l=cfg.MAX_LICO_TARGET_L,
            steps=12,
        )
        with open(cfg.cache_file, "wb") as f:
            pickle.dump({
                "df_lap": df_lap,
                "fastest_time": fastest_time,
                "base_fuel_burn": base_fuel_burn,
                "opt_res": opt_res,
                "fuel_curve": fuel_curve,
            }, f)

    pace_model = PaceModel(
        outlap_warmup_s=cfg.OUTLAP_WARMUP_PENALTY_S,
        linear_deg_s_per_lap=cfg.TIRE_DEG_LINEAR_S_PER_LAP,
        cliff_start_lap=cfg.TIRE_CLIFF_LAP,
        cliff_extra_s_per_lap=cfg.TIRE_CLIFF_EXTRA_S_PER_LAP,
        fuel_weight_penalty_s_per_l=cfg.FUEL_WEIGHT_PENALTY_S_PER_L,
        ref_track_temp_c=cfg.REF_TRACK_TEMP_C,
        current_track_temp_c=cfg.CURRENT_TRACK_TEMP_C,
        temp_sensitivity_s_per_c=cfg.TEMP_SENSITIVITY_S_PER_C,
        weather_multiplier=cfg.WEATHER_PACE_MULTIPLIER,
    )

    roster = hydrate_roster_from_json(
        cfg.TEAM_ROSTER,
        reference_base_lap_s=fastest_time,
        reference_fuel_burn_l=base_fuel_burn,
        reference_tire_deg_s=cfg.TIRE_DEG_LINEAR_S_PER_LAP,
    )

    print("Evaluating endurance stint strategies with driver rotation...")
    strategies = evaluate_endurance_strategies(
        remaining_race_time_s=cfg.RACE_DURATION_MIN * 60.0,
        current_fuel_l=cfg.TANK_CAPACITY_L,
        base_lap_time_s=fastest_time,
        base_fuel_burn_l=base_fuel_burn,
        fuel_curve=fuel_curve,
        tank_capacity_l=cfg.TANK_CAPACITY_L,
        reserve_fuel_l=cfg.RESERVE_FUEL_L,
        pit_lane_loss_s=cfg.PIT_LANE_LOSS_S,
        refuel_rate_lps=cfg.REFUEL_RATE_LPS,
        tire_change_time_s=cfg.TIRE_CHANGE_TIME_S,
        tires_concurrent=cfg.TIRES_CONCURRENT_WITH_FUEL,
        max_stint_laps_tires=cfg.MAX_STINT_LAPS_TIRES,
        pace_model=pace_model,
        roster=roster,
        driver_swap_time_s=cfg.DRIVER_SWAP_TIME_S,
    )

    print("\n=== TOP ENDURANCE STRATEGIES ===")
    for idx, s in enumerate(strategies[:10], start=1):
        lap_str = (
            f"{s.lap_diff_to_best:+d} L"
            if s.lap_diff_to_best != 0 else "0 L"
        )
        print(
            f"#{idx:02d} {s.strategy_name:<42} | "
            f"Laps: {s.total_laps} ({lap_str}) | "
            f"Time: {format_hms(s.total_race_time_s)} "
            f"(+{s.delta_to_best_s:.1f}s) | "
            f"Stops: {s.num_stops} | Tires: {s.tire_changes} | "
            f"Save: {s.avg_fuel_save_l:.3f} L/lap"
        )

    if strategies and strategies[0].driver_summary:
        best_s = strategies[0]
        print(f"\n=== DRIVER ROTATION SUMMARY (#1: {best_s.strategy_name}) ===")
        for d in best_s.driver_summary:
            status = "OK" if d["fair_share_ok"] else "LOW SHARE!"
            print(
                f"  {d['name']:<20} | "
                f"Drive Time: {format_hms(d['driven_s'])} "
                f"({d['share_pct']:.1f}%) | Fair-Share: {status}"
            )

    plot_validation_charts(
        lap_df=df_lap,
        opt_res=opt_res,
        fuel_curve=fuel_curve,
        target_fuel_save=cfg.TARGET_FUEL_SAVE_PER_LAP,
    )
    plot_strategy_comparison(strategies)


if __name__ == "__main__":
    main()
