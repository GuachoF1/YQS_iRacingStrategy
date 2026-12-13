import json
import os
import threading
import time
import tkinter as tk
from tkinter import ttk
import winsound
import irsdk
import numpy as np
import pandas as pd

DRIVER_DB_FILE = "driver_profiles.json"


def get_active_driver_identity(ir: irsdk.IRSDK):
    try:
        driver_info = ir["DriverInfo"]
        car_idx = ir["PlayerCarIdx"]
        for d in driver_info.get("Drivers", []):
            if d.get("CarIdx") == car_idx:
                return int(d.get("UserID", 0)), str(d.get("UserName", "Unknown Driver"))
    except Exception:
        pass
    return 0, "Unknown Driver"


def get_track_and_car_names(ir: irsdk.IRSDK):
    try:
        weekend = ir["WeekendInfo"]
        driver_info = ir["DriverInfo"]
        car_idx = ir["PlayerCarIdx"]
        track = weekend.get("TrackDisplayName", "Unknown Track")
        car = "Unknown Car"
        for d in driver_info.get("Drivers", []):
            if d.get("CarIdx") == car_idx:
                car = d.get("CarScreenNameShort", d.get("CarPath", "Unknown Car"))
                break
        return car, track
    except Exception:
        return "Unknown Car", "Unknown Track"


def fit_coasting_r2(v_sq_list, decel_list):
    if len(v_sq_list) < 90:
        return None, None, 0.0
    x = np.array(v_sq_list, dtype=float)
    y = np.array(decel_list, dtype=float)
    coeffs = np.polyfit(x, y, deg=1)
    y_pred = np.polyval(coeffs, x)
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = max(0.0, 1.0 - (ss_res / max(ss_tot, 1e-9)))
    drag_coeff = float(np.clip(coeffs[0], 0.0001, 0.0020))
    rolling_decel = float(np.clip(coeffs[1], 0.15, 3.0))
    return rolling_decel, drag_coeff, r2

def compute_coach_state(
    driver_id, driver_name, car_name, track_name,
    laps, v_sq_samples, decel_samples, track_temp
):
    df = pd.DataFrame(laps)
    rolling_decel, drag_coeff, coast_r2 = fit_coasting_r2(
        v_sq_samples, decel_samples
    )

    if not df.empty:
        clean = df[
            (~df["is_outlap"]) & (~df["is_inlap"]) & (~df["has_incident"])
        ].copy()
    else:
        clean = pd.DataFrame()

    if not clean.empty:
        med = clean["lap_time_s"].median()
        clean = clean[clean["lap_time_s"] <= med * 1.035].copy()

    warmup_deltas = []
    if not df.empty:
        for o_id, grp in df.groupby("outing_id"):
            out_l = grp[(grp["is_outlap"]) & (~grp["has_incident"])]
            lap1 = clean[
                (clean["outing_id"] == o_id) & (clean["tire_age"] == 1)
            ]
            if not out_l.empty and not lap1.empty:
                delta = float(
                    out_l["lap_time_s"].iloc[0] - lap1["lap_time_s"].iloc[0]
                )
                warmup_deltas.append(delta)
    outlap_pen = float(np.median(warmup_deltas)) if warmup_deltas else None

    fuel_span = (
        float(clean["fuel_avg_l"].max() - clean["fuel_avg_l"].min())
        if len(clean) >= 2 else 0.0
    )
    max_tire_age = int(clean["tire_age"].max()) if not clean.empty else 0
    base_lap_s, fuel_pen, tire_deg, r2_pace = None, None, None, 0.0

    if len(clean) >= 6 and fuel_span >= 20.0 and max_tire_age >= 10:
        X = np.column_stack([
            np.ones(len(clean)),
            clean["fuel_avg_l"].values,
            clean["tire_age"].values,
        ])
        y = clean["lap_time_s"].values
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        y_pred = X @ beta
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2_pace = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-9))
        base_lap_s = float(beta[0])
        fuel_pen = float(np.clip(beta[1], 0.0, 0.025))
        tire_deg = float(np.clip(beta[2], 0.0, 0.300))

    burn_mask = (
        (clean["fuel_burn_l"] > 0.1) if not clean.empty else pd.Series(dtype=bool)
    )
    avg_burn = (
        float(clean[burn_mask]["fuel_burn_l"].median())
        if not clean.empty and burn_mask.any() else 0.0
    )

    c_pct = (
        min(100, int((len(v_sq_samples) / 90.0) * 100))
        if coast_r2 < 0.85 else 100
    )
    o_pct = 100 if outlap_pen is not None else 0
    f_pct = min(100, int((fuel_span / 25.0) * 100))
    t_pct = min(100, int((max_tire_age / 12.0) * 100))

    c_ok = rolling_decel is not None and coast_r2 >= 0.85
    o_ok = outlap_pen is not None
    f_ok = fuel_span >= 25.0 and len(clean) >= 6
    t_ok = max_tire_age >= 12 and len(clean) >= 8

    if not o_ok:
        instruction = "STEP 1: Leave pits cleanly (0x) and complete 1 push lap."
        banner_bg = "#1d4ed8"
    elif not c_ok:
        instruction = (
            "STEP 2: On main straight at top speed, lift throttle 100% "
            "for 3s (NO BRAKE)."
        )
        banner_bg = "#b45309"
    elif not f_ok:
        instruction = (
            "STEP 3: Reset to garage -> LOW FUEL (~15L) + NEW TIRES -> "
            "Run 5 clean push laps."
        )
        banner_bg = "#1d4ed8"
    elif not t_ok:
        rem = 12 - max_tire_age
        instruction = (
            f"STEP 4: Reset to garage -> FULL FUEL + NEW TIRES -> "
            f"Run {rem} more steady laps (no LiCo)."
        )
        banner_bg = "#1d4ed8"
    else:
        instruction = (
            f"ALL DONE! Profile saved for {driver_name} (R2={r2_pace:.2f}). "
            f"Close overlay anytime."
        )
        banner_bg = "#15803d"
        winsound.Beep(1000, 300)

    if base_lap_s is not None and f_ok and t_ok:
        db = {}
        if os.path.exists(DRIVER_DB_FILE):
            with open(DRIVER_DB_FILE, "r", encoding="utf-8") as f:
                db = json.load(f)
        key = f"{driver_id}_{car_name}_{track_name}"
        db[key] = {
            "driver_id": driver_id,
            "driver_name": driver_name,
            "car": car_name,
            "track": track_name,
            "track_temp_c": round(track_temp, 1),
            "base_zero_fuel_lap_s": round(base_lap_s, 3),
            "median_fuel_burn_l": round(avg_burn, 3),
            "outlap_warmup_s": round(outlap_pen or 1.2, 3),
            "tire_deg_s_per_lap": round(tire_deg, 4),
            "fuel_weight_s_per_l": round(fuel_pen, 5),
            "rolling_decel": round(rolling_decel, 5) if rolling_decel else None,
            "drag_coeff": round(drag_coeff, 7) if drag_coeff else None,
        }
        with open(DRIVER_DB_FILE, "w", encoding="utf-8") as f:
            json.dump(db, f, indent=2)

    out_lbl = f"DONE (+{outlap_pen:.2f}s)" if o_ok else "Pending"
    coast_lbl = f"DONE (R2={coast_r2:.2f})" if c_ok else f"{c_pct}%"

    return {
        "header": f"{driver_name} (ID: {driver_id}) | {car_name} @ {track_name}",
        "sub": (
            f"Clean Laps: {len(clean)} | Fuel Span: {fuel_span:.1f}L | "
            f"Max Stint: {max_tire_age}L | Temp: {track_temp:.1f}C"
        ),
        "instruction": instruction,
        "banner_bg": banner_bg,
        "bars": [
            (f"1. Outlap Warmup: {out_lbl}", o_pct),
            (f"2. Coast-Down Aero: {coast_lbl}", c_pct),
            (f"3. Fuel Weight Span: {fuel_span:.1f} / 25.0 L", f_pct),
            (f"4. Tire Wear Stint: {max_tire_age} / 12 laps", t_pct),
        ],
    }

class CalibratorOverlay:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("iRacing Test Coach")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.90)
        self.root.geometry("470x255+40+40")
        self.root.configure(bg="#111827")

        top_bar = tk.Frame(self.root, bg="#1f2937", height=28)
        top_bar.pack(fill="x")
        title_lbl = tk.Label(
            top_bar,
            text="  iRACING TEST COACH (Drag here to move)",
            bg="#1f2937",
            fg="#9ca3af",
            font=("Segoe UI", 9, "bold"),
        )
        title_lbl.pack(side="left", pady=4)
        close_btn = tk.Button(
            top_bar,
            text=" X ",
            bg="#991b1b",
            fg="white",
            bd=0,
            font=("Segoe UI", 9, "bold"),
            command=self.root.destroy,
        )
        close_btn.pack(side="right", padx=4, pady=2)

        for widget in (top_bar, title_lbl):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._on_drag)

        self.lbl_header = tk.Label(
            self.root,
            text="Waiting for iRacing live session...",
            bg="#111827",
            fg="#f9fafb",
            font=("Segoe UI", 10, "bold"),
        )
        self.lbl_header.pack(anchor="w", padx=12, pady=(8, 2))

        self.lbl_sub = tk.Label(
            self.root,
            text="Launch solo practice in Borderless Windowed mode.",
            bg="#111827",
            fg="#9ca3af",
            font=("Segoe UI", 9),
        )
        self.lbl_sub.pack(anchor="w", padx=12, pady=(0, 8))

        self.lbl_banner = tk.Label(
            self.root,
            text="CONNECTING TO iRACING...",
            bg="#374151",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            wraplength=440,
            justify="left",
            padx=10,
            pady=8,
        )
        self.lbl_banner.pack(fill="x", padx=12, pady=(0, 10))

        self.bar_widgets = []
        bar_names = [
            "1. Outlap Warmup",
            "2. Coast-Down Aero",
            "3. Fuel Weight Span",
            "4. Tire Wear Stint",
        ]
        for text in bar_names:
            row = tk.Frame(self.root, bg="#111827")
            row.pack(fill="x", padx=12, pady=2)
            lbl = tk.Label(
                row, text=text, bg="#111827", fg="#e5e7eb",
                font=("Segoe UI", 9), width=28, anchor="w"
            )
            lbl.pack(side="left")
            pb = ttk.Progressbar(
                row, length=210, mode="determinate", maximum=100
            )
            pb.pack(side="right")
            self.bar_widgets.append((lbl, pb))

        self.state_lock = threading.Lock()
        self.latest_state = None
        threading.Thread(target=self._telemetry_worker, daemon=True).start()
        self.root.after(200, self._refresh_ui)

    def _start_drag(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event):
        x = self.root.winfo_x() + (event.x - self._drag_x)
        y = self.root.winfo_y() + (event.y - self._drag_y)
        self.root.geometry(f"+{x}+{y}")

    def _refresh_ui(self):
        with self.state_lock:
            st = self.latest_state
        if st:
            self.lbl_header.config(text=st["header"])
            self.lbl_sub.config(text=st["sub"])
            self.lbl_banner.config(text=st["instruction"], bg=st["banner_bg"])
            for (lbl, pb), (b_text, b_val) in zip(
                self.bar_widgets, st["bars"]
            ):
                lbl.config(text=b_text)
                pb["value"] = b_val
        self.root.after(250, self._refresh_ui)

    def _telemetry_worker(self):
        ir = irsdk.IRSDK()
        while not ir.startup():
            time.sleep(1.0)

        driver_id, driver_name = get_active_driver_identity(ir)
        car_name, track_name = get_track_and_car_names(ir)
        laps, v_sq_samples, decel_samples, coast_v_buf = [], [], [], []
        outing_id, tire_age, prev_lap, lap_start_inc = 0, 0, -1, 0
        was_on_track, lap_touched_pit, lap_start_fuel = False, False, None

        with self.state_lock:
            self.latest_state = compute_coach_state(
                driver_id, driver_name, car_name, track_name,
                laps, v_sq_samples, decel_samples, float(ir["TrackTempCrew"])
            )

        while ir.is_connected:
            ir.freeze_var_buffer_latest()
            on_track = bool(ir["IsOnTrack"])
            on_pit = bool(ir["OnPitRoad"])
            curr_lap = int(ir["Lap"])
            fuel_now = float(ir["FuelLevel"])
            inc_now = int(ir["PlayerCarMyIncidentCount"])
            track_temp = float(ir["TrackTempCrew"])

            if on_track and not was_on_track:
                outing_id += 1
                tire_age = 0
                prev_lap = curr_lap
                lap_start_fuel = fuel_now
                lap_start_inc = inc_now
                lap_touched_pit = on_pit
            was_on_track = on_track

            if not on_track:
                time.sleep(0.05)
                continue

            if on_pit:
                lap_touched_pit = True

            speed = float(ir["Speed"])
            throttle = float(ir["Throttle"])
            brake = float(ir["Brake"])
            if throttle < 0.02 and brake < 0.01 and speed > 25.0 and not on_pit:
                coast_v_buf.append(speed)
            else:
                if len(coast_v_buf) >= 50:
                    seg = np.array(coast_v_buf[4:-3])
                    dv = np.diff(seg)
                    decel = -dv * 20.0
                    v_mid_sq = (0.5 * (seg[:-1] + seg[1:])) ** 2
                    valid = (decel > 0.2) & (decel < 15.0)
                    v_sq_samples.extend(v_mid_sq[valid].tolist())
                    decel_samples.extend(decel[valid].tolist())
                    with self.state_lock:
                        self.latest_state = compute_coach_state(
                            driver_id, driver_name, car_name, track_name,
                            laps, v_sq_samples, decel_samples, track_temp
                        )
                coast_v_buf = []

            if curr_lap > prev_lap and prev_lap > 0:
                last_lap_t = float(ir["LapLastLapTime"])
                if last_lap_t > 10.0 and lap_start_fuel is not None:
                    laps.append({
                        "outing_id": outing_id,
                        "lap": prev_lap,
                        "tire_age": tire_age,
                        "lap_time_s": last_lap_t,
                        "fuel_avg_l": 0.5 * (lap_start_fuel + fuel_now),
                        "fuel_burn_l": max(0.0, lap_start_fuel - fuel_now),
                        "is_outlap": bool(tire_age == 0 and lap_touched_pit),
                        "is_inlap": bool(tire_age > 0 and on_pit),
                        "has_incident": bool(inc_now > lap_start_inc),
                    })
                    with self.state_lock:
                        self.latest_state = compute_coach_state(
                            driver_id, driver_name, car_name, track_name,
                            laps, v_sq_samples, decel_samples, track_temp
                        )
                tire_age += 1
                prev_lap = curr_lap
                lap_start_fuel = fuel_now
                lap_start_inc = inc_now
                lap_touched_pit = on_pit

            time.sleep(0.05)

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    CalibratorOverlay().run()
