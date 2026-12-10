import json
import os
import pickle
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from config import load_active_profile
from ibt_parser import extract_fastest_lap_from_ibt
from physics_sim import optimize_equimarginal_lico
from pace_model import PaceModel
from driver_roster import DriverEntry, hydrate_roster_from_json, summarize_driver_times
from strategy_optimizer import (
    StintConfig,
    StrategyResult,
    evaluate_endurance_strategies,
    interpolate_lico_point,
)

STATE = {}


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_STRATEGIES_FILE = os.path.join(BASE_DIR, "saved_strategies.json")


def get_saved_strategies():
    if os.path.exists(SAVED_STRATEGIES_FILE):
        try:
            with open(SAVED_STRATEGIES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_strategy(name, stints):
    data = get_saved_strategies()
    data[name] = stints
    with open(SAVED_STRATEGIES_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def delete_strategy(name):
    data = get_saved_strategies()
    if name in data:
        del data[name]
        with open(SAVED_STRATEGIES_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


def format_hms(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def format_laptime(seconds: float) -> str:
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m:d}:{s:06.3f}"


def serialize_strategy(strat, rank=1):
    cfg = STATE["cfg"]
    trace_by_stint = {}
    for row in strat.lap_trace:
        trace_by_stint.setdefault(row["stint"], []).append(row)

    stints_out = []
    for st in strat.stints:
        s_rows = trace_by_stint.get(st.stint_number, [])
        start_t = (
            0.0 if st.stint_number == 1 or not s_rows
            else s_rows[0]["cum_time_s"] - s_rows[0]["lap_time_s"]
        )
        end_t = s_rows[-1]["cum_time_s"] if s_rows else 0.0
        clean_t = (
            float(sum(r["drive_time_s"] for r in s_rows) / len(s_rows))
            if s_rows else 0.0
        )
        burn_per_lap = st.fuel_loaded_l / max(st.laps, 1)
        start_fuel = (
            cfg.TANK_CAPACITY_L if st.stint_number == 1
            else st.fuel_target_in_tank_l
        )

        stints_out.append({
            "stint_number": st.stint_number,
            "driver_id": st.driver_id,
            "driver_name": st.driver_name,
            "window": f"{format_hms(start_t)} -> {format_hms(end_t)}",
            "laps": st.laps,
            "start_fuel_l": round(start_fuel, 1),
            "burn_per_lap": round(burn_per_lap, 3),
            "lap_time": format_laptime(clean_t),
            "pit_fuel": (
                f"Start {start_fuel:.1f}L" if st.stint_number == 1
                else f"+{st.fuel_added_l:.1f}L -> {start_fuel:.1f}L"
            ),
            "change_tires": bool(st.change_tires),
        })

    return {
        "rank": rank,
        "name": strat.strategy_name,
        "total_laps": strat.total_laps,
        "total_time": format_hms(strat.total_race_time_s),
        "total_time_s": strat.total_race_time_s,
        "pit_stops": max(len(strat.stints) - 1, 0),
        "tire_changes": strat.tire_changes,
        "delta_to_best_s": strat.delta_to_best_s,
        "lap_diff_to_best": strat.lap_diff_to_best,
        "driver_summary": strat.driver_summary,
        "stints": stints_out,
    }


def recompute_all():
    cfg = load_active_profile()
    if os.path.exists(cfg.cache_file):
        with open(cfg.cache_file, "rb") as f:
            cache = pickle.load(f)
        df_lap = cache["df_lap"]
        fastest_time = cache["fastest_time"]
        base_fuel_burn = cache["base_fuel_burn"]
        fuel_curve = cache["fuel_curve"]
    else:
        df_lap, fastest_time, base_fuel_burn = (
            extract_fastest_lap_from_ibt(cfg.IBT_FILE_PATH)
        )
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

    STATE["cfg"] = cfg
    STATE["fastest_time"] = fastest_time
    STATE["base_fuel_burn"] = base_fuel_burn
    STATE["fuel_curve"] = fuel_curve
    STATE["pace_model"] = pace_model
    STATE["roster"] = roster
    STATE["strategies"] = strategies

def simulate_custom_stints(custom_stints_payload):
    cfg = STATE["cfg"]
    roster_by_id = {d.driver_id: d for d in STATE["roster"]}
    fallback_drv = (
        STATE["roster"][0] if STATE["roster"]
        else DriverEntry(driver_id=0, name="Driver A")
    )

    rem_race_s = cfg.RACE_DURATION_MIN * 60.0
    total_time_s, total_pit_s, total_laps, total_saved = 0.0, 0.0, 0, 0.0
    tire_changes, fuel_on_board = 0, cfg.TANK_CAPACITY_L
    lap_trace, executed_stints = [], []
    drive_time_by_id = {d.driver_id: 0.0 for d in STATE["roster"]}
    t_age = 0

    for idx, item in enumerate(custom_stints_payload):
        if total_time_s >= rem_race_s:
            break

        is_last_stint = (idx == len(custom_stints_payload) - 1)
        stint_num = idx + 1
        laps_planned = max(1, int(item["laps"]))
        start_fuel_req = float(item.get("start_fuel_l", cfg.TANK_CAPACITY_L))
        change_tires = bool(item.get("change_tires", True)) if idx > 0 else False
        if idx > 0 and change_tires:
            t_age = 0

        d_id = int(item.get("driver_id", fallback_drv.driver_id))
        drv = roster_by_id.get(d_id, fallback_drv)
        drv_full_push_burn = STATE["base_fuel_burn"] * drv.fuel_burn_multiplier
        is_swap = idx > 0 and d_id != int(custom_stints_payload[idx - 1].get("driver_id", d_id))

        if start_fuel_req > cfg.TANK_CAPACITY_L + 0.05:
            return {"ok": False, "error": f"Stint {stint_num}: Start Fuel ({start_fuel_req:.1f}L) exceeds tank ({cfg.TANK_CAPACITY_L:.1f}L)."}

        usable_fuel = start_fuel_req - cfg.RESERVE_FUEL_L
        if usable_fuel <= 0.1:
            return {"ok": False, "error": f"Stint {stint_num}: Start Fuel ({start_fuel_req:.1f}L) is below reserve ({cfg.RESERVE_FUEL_L:.1f}L)."}

        def compute_burn_for_laps(target_laps):
            t_burn = usable_fuel / max(1, target_laps)
            if t_burn >= drv_full_push_burn:
                return 0.0, drv_full_push_burn, 0.0
            r_save = drv_full_push_burn - t_burn
            s_pt, l_pen = interpolate_lico_point(STATE["fuel_curve"], r_save)
            if s_pt is None:
                return None, None, None
            return r_save, drv_full_push_burn - s_pt, l_pen

        effective_target_laps = laps_planned
        if is_last_stint:
            est_rem_s = max(0.0, rem_race_s - total_time_s)
            est_min_laps = max(1, int(-(-est_rem_s // max(STATE["fastest_time"] + drv.pace_delta_s, 1.0))))
            effective_target_laps = max(laps_planned, est_min_laps)

        req_save_l, actual_burn_l, lico_pen = compute_burn_for_laps(effective_target_laps)
        if req_save_l is None:
            min_burn = drv_full_push_burn - cfg.MAX_LICO_TARGET_L
            target_burn_l = usable_fuel / effective_target_laps
            return {
                "ok": False,
                "error": (
                    f"Stint {stint_num}: {effective_target_laps}L needed to reach race end on {start_fuel_req:.1f}L "
                    f"requires {target_burn_l:.3f} L/lap (min achievable: {min_burn:.3f} L/lap). Add a stint or fuel."
                ),
            }

        pit_loss_s, fuel_add = 0.0, 0.0
        if idx == 0:
            fuel_on_board = start_fuel_req
        else:
            if start_fuel_req < fuel_on_board - 0.05:
                return {"ok": False, "error": f"Stint {stint_num}: Start Fuel ({start_fuel_req:.1f}L) < remaining tank ({fuel_on_board:.1f}L)."}
            fuel_add = max(0.0, start_fuel_req - fuel_on_board)
            refuel_s = fuel_add / max(cfg.REFUEL_RATE_LPS, 0.1)
            tires_s = cfg.TIRE_CHANGE_TIME_S if change_tires else 0.0
            swap_s = cfg.DRIVER_SWAP_TIME_S if is_swap else 0.0
            srv_s = max(tires_s, swap_s)
            box_s = max(refuel_s, srv_s) if cfg.TIRES_CONCURRENT_WITH_FUEL else (refuel_s + srv_s)
            pit_loss_s = cfg.PIT_LANE_LOSS_S + box_s
            total_pit_s += pit_loss_s
            fuel_on_board = start_fuel_req
            if change_tires:
                tire_changes += 1

        tank_start = fuel_on_board
        laps_run, stint_s = 0, 0.0

        lap_i = 0
        while is_last_stint or lap_i < laps_planned:
            if is_last_stint and lap_i >= effective_target_laps:
                effective_target_laps = lap_i + 1
                new_save, new_burn, new_pen = compute_burn_for_laps(effective_target_laps)
                if new_save is None:
                    return {
                        "ok": False,
                        "error": f"Stint {stint_num} cannot stretch fuel to reach the checkered flag. Click '+ Stint' or add fuel.",
                    }
                req_save_l, actual_burn_l, lico_pen = new_save, new_burn, new_pen

            drive_t = STATE["pace_model"].predict_lap_time(
                base_lap_time_s=STATE["fastest_time"],
                lico_penalty_s=lico_pen,
                tire_age_laps=t_age,
                fuel_in_tank_l=max(0.0, fuel_on_board - 0.5 * actual_burn_l),
                driver_pace_delta_s=drv.pace_delta_s,
            )
            lap_t = drive_t + (pit_loss_s if lap_i == 0 else 0.0)
            total_time_s += lap_t
            stint_s += lap_t
            fuel_on_board -= actual_burn_l
            total_laps += 1
            total_saved += req_save_l
            laps_run += 1
            t_age += 1
            lap_i += 1
            lap_trace.append({
                "lap": total_laps, "stint": stint_num, "driver": drv.name,
                "tire_age": t_age - 1, "drive_time_s": drive_t, "lap_time_s": lap_t,
                "cum_time_s": total_time_s, "fuel_rem_l": fuel_on_board,
                "fuel_save_l": req_save_l, "pit_stop": (idx > 0 and lap_i == 0),
            })
            if total_time_s >= rem_race_s:
                break

        if fuel_on_board < cfg.RESERVE_FUEL_L - 0.05:
            return {"ok": False, "error": f"Stint {stint_num} runs out of fuel after {laps_run} laps."}

        drive_time_by_id[drv.driver_id] = drive_time_by_id.get(drv.driver_id, 0.0) + stint_s
        executed_stints.append(StintConfig(
            stint_number=stint_num, laps=laps_run,
            fuel_loaded_l=round(laps_run * actual_burn_l, 2),
            fuel_save_target_l=round(req_save_l, 4),
            change_tires=change_tires, tire_age_start_laps=t_age - laps_run,
            fuel_added_l=round(fuel_add, 1), fuel_target_in_tank_l=round(tank_start, 1),
            driver_name=drv.name, driver_id=drv.driver_id,
            driver_pace_delta_s=drv.pace_delta_s,
        ))
        if total_time_s >= rem_race_s:
            break

    if total_time_s < rem_race_s:
        short_s = rem_race_s - total_time_s
        return {"ok": False, "error": f"Plan finishes {short_s:.0f}s ({format_hms(short_s)}) BEFORE checkered flag. Add laps or click '+ Stint'."}

    best = STATE["strategies"][0]
    res = StrategyResult(
        strategy_name="Custom Pit Wall Plan",
        num_stops=len(executed_stints) - 1,
        tire_changes=tire_changes,
        total_laps=total_laps,
        total_race_time_s=round(total_time_s, 2),
        total_pit_time_s=round(total_pit_s, 2),
        avg_race_lap_s=round(total_time_s / max(total_laps, 1), 3),
        avg_fuel_save_l=round(total_saved / max(total_laps, 1), 4),
        delta_to_best_s=round(total_time_s - best.total_race_time_s, 2),
        lap_diff_to_best=total_laps - best.total_laps,
        stints=executed_stints,
        lap_trace=lap_trace,
        driver_summary=summarize_driver_times(STATE["roster"], drive_time_by_id, total_time_s),
    )
    return {"ok": True, "strategy": serialize_strategy(res, rank=0)}


def get_full_bootstrap_json():
    cfg = STATE["cfg"]
    with open("team_members.json", "r", encoding="utf-8") as f:
        members = json.load(f)
    with open("events_config.json", "r", encoding="utf-8") as f:
        events_cfg = json.load(f)
    cal_ids = set()
    if os.path.exists("driver_profiles.json"):
        with open("driver_profiles.json", "r", encoding="utf-8") as f:
            for rec in json.load(f).values():
                cal_ids.add(int(rec.get("driver_id", 0)))

    return {
        "tank_capacity_l": cfg.TANK_CAPACITY_L,
        "reserve_fuel_l": cfg.RESERVE_FUEL_L,
        "members": members,
        "calibrated_ids": list(cal_ids),
        "events_cfg": events_cfg,
        "active_roster": [
            {"driver_id": d.driver_id, "name": d.name, "pace_delta_s": d.pace_delta_s}
            for d in STATE["roster"]
        ],
        "strategies": [
            serialize_strategy(s, rank=i + 1)
            for i, s in enumerate(STATE["strategies"][:10])
        ],
    }


class PitWallHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, obj, code=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/api/bootstrap":
            self._send_json(get_full_bootstrap_json())
        elif self.path == "/api/list_saved":
            self._send_json(get_saved_strategies())
        else:
            with open("pitwall.html", "rb") as f:
                raw = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        try:
            if self.path == "/api/simulate_custom":
                self._send_json(simulate_custom_stints(body.get("stints", [])))
            elif self.path == "/api/save_custom_strategy":
                save_strategy(body.get("name", ""), body.get("stints", []))
                self._send_json({"ok": True, "saved": get_saved_strategies()})
            elif self.path == "/api/delete_custom_strategy":
                delete_strategy(body.get("name", ""))
                self._send_json({"ok": True, "saved": get_saved_strategies()})
            elif self.path == "/api/save_config":
                with open("team_members.json", "w", encoding="utf-8") as f:
                    json.dump(body["members"], f, indent=2)
                with open("events_config.json", "w", encoding="utf-8") as f:
                    json.dump(body["events_cfg"], f, indent=2)
                recompute_all()
                self._send_json(get_full_bootstrap_json())
        except Exception as e:
            print(f"[POST ERROR] {self.path}: {e}")


def run_pitwall_server(port: int = 8765):
    print("Initializing Interactive Pit Wall Engine...")
    recompute_all()
    server = ThreadingHTTPServer(("127.0.0.1", port), PitWallHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"Pit Wall live at {url} (Press Ctrl+C in PyCharm to stop)")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    server.serve_forever()


if __name__ == "__main__":
    run_pitwall_server()
