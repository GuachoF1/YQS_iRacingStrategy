import os
import pickle
from config import ACTIVE_PROFILE as cfg
from ibt_parser import extract_fastest_lap_from_ibt
from physics_sim import optimize_equimarginal_lico
from strategy_optimizer import evaluate_endurance_strategies
from visualizer import plot_validation_charts, plot_strategy_comparison, format_hms
from pace_model import PaceModel

FORCE_RECOMPUTE = False  # Set True when changing IBT file or physics_sim.py


def main():
    print(f"[Profile] Active Event: {cfg.name}")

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

    if not FORCE_RECOMPUTE and os.path.exists(cfg.cache_file):
        with open(cfg.cache_file, "rb") as f:
            lap_df, fastest_time, ref_fuel_burn, opt_res, fuel_curve = pickle.load(f)
        print(f"[Cache] Loaded precomputed telemetry & physics curve from {cfg.cache_file}")
    else:
        lap_df, fastest_time, ref_fuel_burn = extract_fastest_lap_from_ibt(cfg.IBT_FILE_PATH)
        opt_res, fuel_curve = optimize_equimarginal_lico(
            lap_df,
            target_fuel_save_per_lap=cfg.TARGET_FUEL_SAVE_PER_LAP,
            rolling_decel=cfg.ROLLING_DECEL,
            drag_coeff=cfg.DRAG_COEFF,
            mode="zone",
            max_target_l=cfg.MAX_LICO_TARGET_L,
            steps=16,
        )
        with open(cfg.cache_file, "wb") as f:
            pickle.dump((lap_df, fastest_time, ref_fuel_burn, opt_res, fuel_curve), f)

    strategies = evaluate_endurance_strategies(
        remaining_race_time_s=cfg.RACE_DURATION_MIN * 60.0,
        current_fuel_l=cfg.TANK_CAPACITY_L,
        base_lap_time_s=fastest_time,
        base_fuel_burn_l=ref_fuel_burn,
        fuel_curve=fuel_curve,
        tank_capacity_l=cfg.TANK_CAPACITY_L,
        reserve_fuel_l=cfg.RESERVE_FUEL_L,
        pit_lane_loss_s=cfg.PIT_LANE_LOSS_S,
        refuel_rate_lps=cfg.REFUEL_RATE_LPS,
        tire_change_time_s=cfg.TIRE_CHANGE_TIME_S,
        tires_concurrent=cfg.TIRES_CONCURRENT_WITH_FUEL,
        max_stint_laps_tires=cfg.MAX_STINT_LAPS_TIRES,
        pace_model=pace_model,
    )

    print(f"\n--- ENDURANCE STRATEGY RANKING ({cfg.name} | {cfg.RACE_DURATION_MIN:.0f} MIN) ---")
    for rank, st in enumerate(strategies[:10], start=1):
        gap_str = "OPTIMAL" if rank == 1 else (
            f"+{st.delta_to_best_s:.2f}s" if st.lap_diff_to_best == 0 else f"{st.lap_diff_to_best} Lap(s)"
        )
        print(f"#{rank:02d} {st.strategy_name:<46} | "
              f"Total: {st.total_laps} Laps in {format_hms(st.total_race_time_s)} | "
              f"Avg Save: {st.avg_fuel_save_l:.3f} L/lap | "
              f"Gap: {gap_str}")

    plot_validation_charts(lap_df, opt_res, fuel_curve, cfg.TARGET_FUEL_SAVE_PER_LAP)
    plot_strategy_comparison(strategies)


if __name__ == "__main__":
    main()
