import datetime
import json
import os
import pickle
import re
import numpy as np
from pathlib import Path

from telemetry.ibt_parser import extract_fastest_lap_from_ibt
from strategy_solver.physics_sim import optimize_equimarginal_lico
from pitwall.visualizer import plot_validation_charts

DATA_ROOT = Path(os.environ.get("PITWALL_DATA_DIR", Path(__file__).resolve().parent.parent))
LICO_PROFILES_DIR = DATA_ROOT / "data/lico_profiles"
LICO_INDEX_FILE = LICO_PROFILES_DIR / "index.json"


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def load_lico_index() -> dict:
    if LICO_INDEX_FILE.exists():
        try:
            with open(LICO_INDEX_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def load_lico_profile(profile_id: str) -> dict:
    json_path = LICO_PROFILES_DIR / f"{profile_id}.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"LiCo profile '{profile_id}' not found at {json_path}. "
            f"Run 'python lico_builder.py' first to generate and save this combo."
        )
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def render_saved_lico_plot_html(profile_id: str, preview_target_save_l: float = 0.50) -> str:
    """Renders the interactive LiCo validation plots as standalone HTML without needing the .ibt file."""
    chart_json_path = LICO_PROFILES_DIR / f"{profile_id}_charts.json"
    if not chart_json_path.exists():
        raise FileNotFoundError(
            f"Chart data '{chart_json_path}' not found. Recompute this LiCo profile once to generate chart data."
        )
    with open(chart_json_path, "r", encoding="utf-8") as f:
        c_data = json.load(f)

    import pandas as pd
    df_lap = pd.DataFrame(c_data["lap_trace"])
    slider_pts = c_data["chart_curve"]
    init_idx = min(
        range(len(slider_pts)),
        key=lambda i: abs(slider_pts[i]["fuel_saved"] - preview_target_save_l),
    ) if slider_pts else 0
    init_pt = slider_pts[init_idx] if slider_pts else {}
    opt_res = {
        "sim_speed": np.asarray(init_pt.get("sim_speed", df_lap["Speed"].values)),
        "coasting_mask": np.asarray(init_pt.get("coasting_mask", np.zeros(len(df_lap), dtype=bool)), dtype=bool),
        "zone_summaries": init_pt.get("zone_summaries", []),
        "total_fuel_saved": init_pt.get("fuel_saved", 0.0),
        "total_time_loss": init_pt.get("time_loss", 0.0),
    }
    return plot_validation_charts(
        lap_df=df_lap,
        opt_res=opt_res,
        fuel_curve=slider_pts,
        target_fuel_save=preview_target_save_l,
        return_html=True,
    )


def build_and_save_lico_profile(
    ibt_file_path: str,
    car_name: str,
    track_name: str,
    setup_name: str,
    track_condition: str,  # "Dry", "Damp", or "Wet"
    rolling_decel: float,
    drag_coeff: float,
    max_lico_target_l: float = 1.50,
    preview_target_save_l: float = 0.50,
    steps: int = 31,  # 0.05 L/lap resolution from 0.00 to 1.50 L/lap
    profile_id: str | None = None,
    show_charts: bool = True,
    save_telemetry_cache: bool = False,
) -> str:
    LICO_PROFILES_DIR.mkdir(parents=True, exist_ok=True)

    cond_clean = track_condition.strip().capitalize()
    if not profile_id:
        profile_id = _slugify(f"{track_name}_{car_name}_{setup_name}_{cond_clean}")

    print(f"=== Building LiCo Profile: {profile_id} ===")
    print(f"Combo: {car_name} @ {track_name} | Setup: {setup_name} | Condition: {cond_clean}")
    print(f"Parsing telemetry: {ibt_file_path}")

    df_lap, fastest_time, base_fuel_burn = extract_fastest_lap_from_ibt(ibt_file_path)

    print(f"Computing equimarginal Lift-and-Coast Pareto curve (0.00 -> {max_lico_target_l:.2f} L/lap, {steps} steps)...")
    opt_res, fuel_curve = optimize_equimarginal_lico(
        lap_df=df_lap,
        target_fuel_save_per_lap=preview_target_save_l,
        rolling_decel=rolling_decel,
        drag_coeff=drag_coeff,
        mode="zone",
        max_target_l=max_lico_target_l,
        steps=steps,
    )

    # Deduplicate plateau points once physical coasting ceiling is reached
    trimmed_curve = []
    chart_curve = []
    for pt in fuel_curve:
        if trimmed_curve and abs(pt["fuel_saved"] - trimmed_curve[-1]["fuel_saved"]) < 1e-5:
            continue
        clean_pt = {
            "name": pt["name"],
            "target_fuel_l": round(float(pt["target_fuel_l"]), 4),
            "fuel_saved": round(float(pt["fuel_saved"]), 5),
            "time_loss": round(float(pt["time_loss"]), 5),
        }
        trimmed_curve.append(clean_pt)
        chart_pt = dict(clean_pt)
        if "sim_speed" in pt:
            chart_pt["sim_speed"] = np.round(np.asarray(pt["sim_speed"]), 3).tolist()
        if "coasting_mask" in pt:
            chart_pt["coasting_mask"] = np.asarray(pt["coasting_mask"], dtype=bool).tolist()
        if "zone_summaries" in pt:
            chart_pt["zone_summaries"] = pt["zone_summaries"]
        chart_curve.append(chart_pt)

    physical_max_save_l = trimmed_curve[-1]["fuel_saved"] if trimmed_curve else 0.0
    label = f"{car_name} — {track_name} [{setup_name} | {cond_clean}]"

    metadata = {
        "profile_id": profile_id,
        "label": label,
        "car_name": car_name,
        "track_name": track_name,
        "setup_name": setup_name,
        "track_condition": cond_clean,
        "rolling_decel": float(rolling_decel),
        "drag_coeff": float(drag_coeff),
        "requested_max_lico_l": float(max_lico_target_l),
        "max_lico_target_l": round(physical_max_save_l, 4),
        "curve_points": len(trimmed_curve),
        "fastest_time_s": round(float(fastest_time), 4),
        "base_fuel_burn_l": round(float(base_fuel_burn), 4),
        "source_ibt": os.path.basename(ibt_file_path),
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    }

    profile_payload = {
        "metadata": metadata,
        "fastest_time": float(fastest_time),
        "base_fuel_burn": float(base_fuel_burn),
        "fuel_curve": trimmed_curve,
    }

    json_path = LICO_PROFILES_DIR / f"{profile_id}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(profile_payload, f, indent=2)

    # Save compact JSON chart payload so teammates can view plots online without the raw .ibt file
    lap_cols = [c for c in ("LapDist", "Speed", "Lat", "Lon") if c in df_lap.columns]
    lap_trace_dict = {
        c: np.round(df_lap[c].values, 6 if c in ("Lat", "Lon") else 3).tolist()
        for c in lap_cols
    }
    chart_json_path = LICO_PROFILES_DIR / f"{profile_id}_charts.json"
    with open(chart_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "lap_trace": lap_trace_dict,
            "chart_curve": chart_curve,
        }, f)

    if save_telemetry_cache:
        pkl_path = LICO_PROFILES_DIR / f"{profile_id}_charts.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump({"df_lap": df_lap, "opt_res": opt_res, "fuel_curve": trimmed_curve}, f)

    index = load_lico_index()
    index[profile_id] = metadata
    with open(LICO_INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    print(
        f"[SAVED] '{label}' -> {json_path}\n"
        f"        Physical Max Coasting Save: {physical_max_save_l:.3f} L/lap "
        f"({len(trimmed_curve)} Pareto points)"
    )

    if show_charts:
        plot_validation_charts(
            lap_df=df_lap,
            opt_res=opt_res,
            fuel_curve=chart_curve,
            target_fuel_save=preview_target_save_l,
        )

    return profile_id


if __name__ == "__main__":
    # --- CONFIGURE YOUR PRE-RACE TEST COMBO HERE & RUN ONCE ---
    build_and_save_lico_profile(
        ibt_file_path="C:/Users/Guacho/Documents/iRacing/telemetry/porsche9922cup_spa 2024 combined 2026-11-28 20-53-35.ibt",
        car_name="Porsche 992 GT3 Cup",
        track_name="Spa",
        setup_name="Endurance Baseline",
        track_condition="Dry",       # "Dry", "Damp", or "Wet"
        rolling_decel=0.34622,
        drag_coeff=0.0005628,
        max_lico_target_l=1.50,
        preview_target_save_l=0.50,
        steps=31,
        profile_id="spa_992cup_endurance_dry",
        show_charts=True,
        save_telemetry_cache=False,
    )
