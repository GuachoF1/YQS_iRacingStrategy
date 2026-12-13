import glob
import json
import os
import irsdk
import numpy as np
import pandas as pd

DRIVER_DB_FILE = "driver_profiles.json"


def _extract_ibt_metadata(ibt: irsdk.IBT):
    driver_id, driver_name, car_name, track_name = 0, "Unknown Driver", "Unknown Car", "Unknown Track"
    try:
        weekend = ibt.get_header_data("WeekendInfo") or {}
        track_name = weekend.get("TrackDisplayName", "Unknown Track")
        driver_info = ibt.get_header_data("DriverInfo") or {}
        car_idx = driver_info.get("DriverCarIdx", 0)
        for d in driver_info.get("Drivers", []):
            if d.get("CarIdx") == car_idx:
                driver_id = int(d.get("UserID", 0))
                driver_name = str(d.get("UserName", "Unknown Driver"))
                car_name = str(d.get("CarScreenNameShort", d.get("CarPath", "Unknown Car")))
                break
    except Exception:
        pass
    return driver_id, driver_name, car_name, track_name


def load_single_ibt(ibt_file_path: str) -> pd.DataFrame:
    ibt = irsdk.IBT()
    ibt.open(ibt_file_path)
    driver_id, driver_name, car_name, track_name = _extract_ibt_metadata(ibt)

    channels = [
        "Lap", "LapDist", "Speed", "Throttle", "Brake",
        "FuelLevel", "FuelUsePerHour", "OnPitRoad", "TrackTempCrew",
        "PlayerCarMyIncidentCount"
    ]
    available = set(ibt.var_headers_names)
    data = {ch: ibt.get_all(ch) for ch in channels if ch in available}
    ibt.close()

    df = pd.DataFrame(data)
    if df.empty or "Lap" not in df.columns:
        return pd.DataFrame()

    df["source_file"] = os.path.basename(ibt_file_path)
    df["driver_id"] = driver_id
    df["driver_name"] = driver_name
    df["car_name"] = car_name
    df["track_name"] = track_name
    return df


def fit_coasting_constants(dfs: list[pd.DataFrame]):
    v_sq_samples, decel_samples = [], []

    for df in dfs:
        if df.empty or not {"Speed", "Throttle", "Brake"}.issubset(df.columns):
            continue
        speed = df["Speed"].values
        throttle = df["Throttle"].values
        brake = df["Brake"].values
        on_pit = df["OnPitRoad"].values if "OnPitRoad" in df.columns else np.zeros(len(df), dtype=bool)

        mask = (throttle < 0.02) & (brake < 0.01) & (speed > 25.0) & (~on_pit)
        in_seg, start = False, 0
        for i in range(len(mask)):
            if mask[i] and not in_seg:
                in_seg, start = True, i
            elif (not mask[i] or i == len(mask) - 1) and in_seg:
                in_seg = False
                if i - start >= 150:
                    seg_v = speed[start + 15:i - 10]
                    if len(seg_v) > 30:
                        dv = np.diff(seg_v)
                        decel = -dv * 60.0
                        v_mid_sq = (0.5 * (seg_v[:-1] + seg_v[1:])) ** 2
                        valid = (decel > 0.2) & (decel < 15.0)
                        v_sq_samples.extend(v_mid_sq[valid])
                        decel_samples.extend(decel[valid])

    if len(v_sq_samples) < 60:
        return None, None

    coeffs = np.polyfit(np.array(v_sq_samples), np.array(decel_samples), deg=1)
    drag_coeff = float(np.clip(coeffs[0], 0.0001, 0.0020))
    rolling_decel = float(np.clip(coeffs[1], 0.15, 3.0))
    return rolling_decel, drag_coeff

def extract_outing_laps(df: pd.DataFrame, outing_id: int) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    rows = []
    tire_age = 0
    for lap_num, grp in df.groupby("Lap"):
        if lap_num <= 0:
            continue
        dist_span = grp["LapDist"].max() - grp["LapDist"].min()
        if dist_span < 1200:
            continue

        on_pit = grp["OnPitRoad"].any() if "OnPitRoad" in grp.columns else False
        is_outlap = bool(on_pit and grp["LapDist"].iloc[0] < 300)
        is_inlap = bool(on_pit and not is_outlap)

        has_inc = False
        if "PlayerCarMyIncidentCount" in grp.columns:
            has_inc = bool(grp["PlayerCarMyIncidentCount"].iloc[-1] > grp["PlayerCarMyIncidentCount"].iloc[0])

        lap_time_s = len(grp) / 60.0
        fuel_start = float(grp["FuelLevel"].iloc[0]) if "FuelLevel" in grp.columns else 0.0
        fuel_end = float(grp["FuelLevel"].iloc[-1]) if "FuelLevel" in grp.columns else 0.0

        rows.append({
            "outing_id": outing_id,
            "file": grp["source_file"].iloc[0],
            "driver_id": int(grp["driver_id"].iloc[0]),
            "driver_name": str(grp["driver_name"].iloc[0]),
            "car_name": str(grp["car_name"].iloc[0]),
            "track_name": str(grp["track_name"].iloc[0]),
            "lap": int(lap_num),
            "tire_age": tire_age,
            "lap_time_s": lap_time_s,
            "fuel_avg_l": 0.5 * (fuel_start + fuel_end),
            "fuel_burn_l": max(0.0, fuel_start - fuel_end),
            "is_outlap": is_outlap,
            "is_inlap": is_inlap,
            "has_incident": has_inc,
        })
        tire_age += 1

    return pd.DataFrame(rows)


def calibrate_from_ibt_folder(folder_or_file_path: str):
    if os.path.isdir(folder_or_file_path):
        ibt_files = sorted(glob.glob(os.path.join(folder_or_file_path, "*.ibt")))
    else:
        ibt_files = [folder_or_file_path]

    if not ibt_files:
        raise FileNotFoundError(f"No .ibt files found in: {folder_or_file_path}")

    dfs = [load_single_ibt(p) for p in ibt_files]
    all_laps = pd.concat([extract_outing_laps(df, idx) for idx, df in enumerate(dfs)], ignore_index=True)

    db = {}
    if os.path.exists(DRIVER_DB_FILE):
        with open(DRIVER_DB_FILE, "r", encoding="utf-8") as f:
            db = json.load(f)

    # Group by (driver_id, car_name, track_name) so teammate .ibt files in the same folder stay separate
    for (driver_id, car_name, track_name), grp_laps in all_laps.groupby(["driver_id", "car_name", "track_name"]):
        driver_name = str(grp_laps["driver_name"].iloc[0])
        driver_files = set(grp_laps["file"].unique())
        driver_dfs = [df for df in dfs if not df.empty and df["source_file"].iloc[0] in driver_files]

        rolling_decel, drag_coeff = fit_coasting_constants(driver_dfs)
        temps = [df["TrackTempCrew"].median() for df in driver_dfs if "TrackTempCrew" in df.columns]
        track_temp = float(np.median(temps)) if temps else 28.0

        clean_flying = grp_laps[(~grp_laps["is_outlap"]) & (~grp_laps["is_inlap"]) & (~grp_laps["has_incident"])].copy()
        med_pace = clean_flying["lap_time_s"].median()
        clean_flying = clean_flying[clean_flying["lap_time_s"] <= med_pace * 1.035].copy()

        warmup_deltas = []
        for o_id, o_grp in grp_laps.groupby("outing_id"):
            outlaps = o_grp[(o_grp["is_outlap"]) & (~o_grp["has_incident"])]
            lap1 = clean_flying[(clean_flying["outing_id"] == o_id) & (clean_flying["tire_age"] == 1)]
            if not outlaps.empty and not lap1.empty:
                warmup_deltas.append(float(outlaps["lap_time_s"].iloc[0] - lap1["lap_time_s"].iloc[0]))
        outlap_penalty = float(np.median(warmup_deltas)) if warmup_deltas else 1.20

        fuel_span = clean_flying["fuel_avg_l"].max() - clean_flying["fuel_avg_l"].min() if len(clean_flying) >= 2 else 0.0
        tire_span = clean_flying["tire_age"].max() - clean_flying["tire_age"].min() if len(clean_flying) >= 2 else 0

        if len(clean_flying) >= 6 and fuel_span > 5.0 and tire_span >= 4:
            X = np.column_stack([
                np.ones(len(clean_flying)),
                clean_flying["fuel_avg_l"].values,
                clean_flying["tire_age"].values,
            ])
            y = clean_flying["lap_time_s"].values
            beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            base_lap_s = float(beta[0])
            fuel_pen_s_per_l = float(np.clip(beta[1], 0.0, 0.025))
            tire_deg_s_per_lap = float(np.clip(beta[2], 0.0, 0.300))
        else:
            base_lap_s = float(clean_flying["lap_time_s"].min())
            fuel_pen_s_per_l = None
            tire_deg_s_per_lap = None

        avg_burn_l = float(clean_flying[clean_flying["fuel_burn_l"] > 0.1]["fuel_burn_l"].median())

        print("\n==================================================================")
        print(f" CALIBRATION REPORT | Driver: {driver_name} (iRacing ID: {driver_id})")
        print(f" Combo: {car_name} @ {track_name} | {len(driver_files)} .ibt file(s) | {len(clean_flying)} clean laps")
        print("==================================================================")
        for o_id, o_grp in clean_flying.groupby("outing_id"):
            print(f"  Outing #{o_id+1} ({o_grp['file'].iloc[0]}): {len(o_grp)} flying laps | "
                  f"Fuel {o_grp['fuel_avg_l'].max():.1f}L -> {o_grp['fuel_avg_l'].min():.1f}L | "
                  f"Best {o_grp['lap_time_s'].min():.3f}s")
        print("------------------------------------------------------------------")
        print(f"# Zero-Fuel Base Lap: {base_lap_s:.3f} s | Median Burn: {avg_burn_l:.3f} L/lap")
        if rolling_decel is not None:
            print(f"ROLLING_DECEL={rolling_decel:.5f},")
            print(f"DRAG_COEFF={drag_coeff:.7f},")
        else:
            print("# Coasting: Add one >=2.5s zero-throttle straight coast-down .ibt to fit ROLLING_DECEL & DRAG_COEFF")
        print(f"OUTLAP_WARMUP_PENALTY_S={outlap_penalty:.3f},")
        if tire_deg_s_per_lap is not None:
            print(f"TIRE_DEG_LINEAR_S_PER_LAP={tire_deg_s_per_lap:.4f},")
            print(f"FUEL_WEIGHT_PENALTY_S_PER_L={fuel_pen_s_per_l:.5f},")
        else:
            print("# Fuel/Tire Fit: Need at least 2 outings with fuel span > 5L & >=5 laps")
        print(f"REF_TRACK_TEMP_C={track_temp:.1f},")
        print("==================================================================\n")

        if tire_deg_s_per_lap is not None:
            key = f"{driver_id}_{car_name}_{track_name}"
            db[key] = {
                "driver_id": int(driver_id),
                "driver_name": driver_name,
                "car": car_name,
                "track": track_name,
                "track_temp_c": round(track_temp, 1),
                "base_zero_fuel_lap_s": round(base_lap_s, 3),
                "median_fuel_burn_l": round(avg_burn_l, 3),
                "outlap_warmup_s": round(outlap_penalty, 3),
                "tire_deg_s_per_lap": round(tire_deg_s_per_lap, 4),
                "fuel_weight_s_per_l": round(fuel_pen_s_per_l, 5),
                "rolling_decel": round(rolling_decel, 5) if rolling_decel else None,
                "drag_coeff": round(drag_coeff, 7) if drag_coeff else None,
            }

    if db:
        with open(DRIVER_DB_FILE, "w", encoding="utf-8") as f:
            json.dump(db, f, indent=2)
        print(f"[Saved] Updated {DRIVER_DB_FILE} with {len(db)} calibrated driver profile(s).")


if __name__ == "__main__":
    TEST_TELEMETRY_PATH = "C:/Users/Guacho/Documents/iRacing/telemetry/calibration_runs"
    calibrate_from_ibt_folder(TEST_TELEMETRY_PATH)
