import base64
import hmac
import json
import os
import shutil
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from config.settings import load_active_profile
from telemetry.lico_builder import (
    LICO_INDEX_FILE,
    LICO_PROFILES_DIR,
    build_and_save_lico_profile,
    load_lico_index,
    load_lico_profile,
    render_saved_lico_plot_html,
)
from strategy_solver.pace_model import PaceModel
from config.driver_roster import DriverEntry, hydrate_roster_from_json, summarize_driver_times
from strategy_solver.strategy_optimizer import (
    StintConfig,
    StrategyResult,
    evaluate_endurance_strategies,
    interpolate_lico_point,
    reoptimize_constrained_plan,
)

STATE = {}


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("PITWALL_DATA_DIR", BASE_DIR)
SAVED_STRATEGIES_FILE = os.path.join(DATA_DIR, "data/saved_strategies.json")
EVENTS_CONFIG_FILE = os.path.join(DATA_DIR, "config/events_config.json")
TEAM_MEMBERS_FILE = os.path.join(DATA_DIR, "config/team_members.json")
DRIVER_PROFILES_FILE = os.path.join(DATA_DIR, "driver_profiles.json")

PITWALL_OWNER_PASSWORD = os.environ.get("PITWALL_OWNER_PASSWORD", "").strip()
PITWALL_DRIVER_PASSWORD = os.environ.get("PITWALL_DRIVER_PASSWORD", "").strip()

# Extensible permission matrix — add new roles or adjust flags here anytime
ROLE_PERMISSIONS = {
    "Team owner": {
        "simulate": True,
        "save_new": True,
        "build_lico": True,
        "overwrite_existing": True,
        "delete": True,
        "edit_roster": True,
        "set_favorite": True,
    },
    "Driver": {
        "simulate": True,
        "save_new": True,
        "build_lico": True,
        "overwrite_existing": False,
        "delete": False,
        "edit_roster": False,
        "set_favorite": False,
    },
}


def ensure_data_dir_seeded():
    """Seeds persistent cloud disk (PITWALL_DATA_DIR) with repo defaults on first boot."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.abspath(DATA_DIR) == os.path.abspath(BASE_DIR):
        return
    for fname in ("config/events_config.json", "config/team_members.json", "driver_profiles.json", "data/saved_strategies.json"):
        src = os.path.join(BASE_DIR, fname)
        dst = os.path.join(DATA_DIR, fname)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
    src_lico = os.path.join(BASE_DIR, "data/lico_profiles")
    dst_lico = os.path.join(DATA_DIR, "data/lico_profiles")
    if os.path.isdir(src_lico) and not os.path.exists(dst_lico):
        shutil.copytree(src_lico, dst_lico)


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


def serialize_strategy(strat, rank=1, ref_avg_lap_s=None):
    cfg = STATE["cfg"]
    trace_by_stint = {}
    for row in strat.lap_trace:
        trace_by_stint.setdefault(row["stint"], []).append(row)

    if ref_avg_lap_s is None:
        best_s = STATE["strategies"][0] if STATE.get("strategies") else strat
        ref_avg_lap_s = best_s.total_race_time_s / max(best_s.total_laps, 1)

    delta_laps = [int(r["lap"]) for r in strat.lap_trace]
    delta_vals = [round(float(r["cum_time_s"] - r["lap"] * ref_avg_lap_s), 2) for r in strat.lap_trace]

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
        end_fuel = s_rows[-1]["fuel_rem_l"] if s_rows else max(0.0, start_fuel - st.fuel_loaded_l)
        pit_loss_s = (
            max(0.0, s_rows[0]["lap_time_s"] - s_rows[0]["drive_time_s"])
            if (st.stint_number > 1 and s_rows) else 0.0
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
            "tire_age_start": int(st.tire_age_start_laps),
            "tire_age_end": int(st.tire_age_start_laps + st.laps),
            "fuel_end_l": round(float(end_fuel), 2),
            "fuel_save_l": round(float(st.fuel_save_target_l), 3),
            "pit_loss_s": round(float(pit_loss_s), 1),
            "pace_delta_s": round(float(st.driver_pace_delta_s), 2),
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
        "ref_avg_lap_s": round(float(ref_avg_lap_s), 3),
        "lap_delta_trace": {"laps": delta_laps, "deltas": delta_vals},
    }


def recompute_all():
    cfg = load_active_profile()
    lico_data = load_lico_profile(cfg.LICO_PROFILE_ID)
    fastest_time = lico_data["fastest_time"]
    base_fuel_burn = lico_data["base_fuel_burn"]
    fuel_curve = lico_data["fuel_curve"]
    cfg.MAX_LICO_TARGET_L = float(lico_data.get("metadata", {}).get("max_lico_target_l", cfg.MAX_LICO_TARGET_L))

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

        # Auto-optimize final stint fuel load to exact fuel needed for remaining race distance (up to tank cap)
        if is_last_stint:
            est_rem_s = max(0.0, rem_race_s - total_time_s)
            avg_est_lap_s = max(STATE["fastest_time"] + drv.pace_delta_s + 0.35, 1.0)
            est_laps_to_flag = max(laps_planned, int(-(-est_rem_s // avg_est_lap_s)))
            ideal_fuel_l = min(cfg.TANK_CAPACITY_L, est_laps_to_flag * drv_full_push_burn + cfg.RESERVE_FUEL_L + 0.25)
            if idx > 0:
                start_fuel_req = round(max(fuel_on_board, ideal_fuel_l), 1)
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
                # If final stop wasn't full yet, add fuel at the pit stop first before forcing LiCo
                if idx > 0 and tank_start < cfg.TANK_CAPACITY_L - 0.05:
                    extra_needed = min(cfg.TANK_CAPACITY_L - tank_start, drv_full_push_burn + 0.15)
                    tank_start = round(min(cfg.TANK_CAPACITY_L, tank_start + extra_needed), 1)
                    fuel_add += extra_needed
                    fuel_on_board += extra_needed
                    usable_fuel = tank_start - cfg.RESERVE_FUEL_L
                    new_refuel_s = fuel_add / max(cfg.REFUEL_RATE_LPS, 0.1)
                    new_box_s = max(new_refuel_s, srv_s) if cfg.TIRES_CONCURRENT_WITH_FUEL else (new_refuel_s + srv_s)
                    added_pit_s = (cfg.PIT_LANE_LOSS_S + new_box_s) - pit_loss_s
                    pit_loss_s += added_pit_s
                    total_pit_s += added_pit_s
                    total_time_s += added_pit_s
                    stint_s += added_pit_s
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


def get_full_bootstrap_json(role: str = "Team owner"):
    cfg = STATE["cfg"]
    with open(TEAM_MEMBERS_FILE, "r", encoding="utf-8") as f:
        members = json.load(f)
    with open(EVENTS_CONFIG_FILE, "r", encoding="utf-8") as f:
        events_cfg = json.load(f)
    cal_ids = set()
    if os.path.exists(DRIVER_PROFILES_FILE):
        with open(DRIVER_PROFILES_FILE, "r", encoding="utf-8") as f:
            for rec in json.load(f).values():
                cal_ids.add(int(rec.get("driver_id", 0)))

    return {
        "role": role,
        "permissions": ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["Driver"]),
        "role_matrix": ROLE_PERMISSIONS,
        "base_fuel_burn_l": round(float(STATE["base_fuel_burn"]), 4),
        "tank_capacity_l": cfg.TANK_CAPACITY_L,
        "reserve_fuel_l": cfg.RESERVE_FUEL_L,
        "members": members,
        "calibrated_ids": list(cal_ids),
        "events_cfg": events_cfg,
        "lico_profiles": load_lico_index(),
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

    def _get_auth_role(self) -> str | None:
        if not PITWALL_OWNER_PASSWORD and not PITWALL_DRIVER_PASSWORD:
            return "Team owner"
        auth_hdr = self.headers.get("Authorization", "")
        if auth_hdr.startswith("Basic "):
            try:
                decoded = base64.b64decode(auth_hdr[6:]).decode("utf-8")
                _, pwd = decoded.split(":", 1)
                if PITWALL_OWNER_PASSWORD and hmac.compare_digest(pwd, PITWALL_OWNER_PASSWORD):
                    return "Team owner"
                if PITWALL_DRIVER_PASSWORD and hmac.compare_digest(pwd, PITWALL_DRIVER_PASSWORD):
                    return "Driver"
            except Exception:
                pass
        msg = b"Authentication required for YQS iRacing Pit Wall."
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="YQS iRacing Pit Wall"')
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(msg)))
        self.end_headers()
        self.wfile.write(msg)
        return None

    def _send_json(self, obj, code=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        role = self._get_auth_role()
        if not role:
            return
        parsed = urlparse(self.path)
        if parsed.path == "/api/bootstrap":
            self._send_json(get_full_bootstrap_json(role=role))
        elif parsed.path == "/api/list_saved":
            self._send_json(get_saved_strategies())
        elif parsed.path == "/api/plotly.js":
            from plotly.offline import get_plotlyjs
            raw = get_plotlyjs().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif parsed.path == "/api/lico_plot":
            qs = parse_qs(parsed.query)
            pid = qs.get("profile_id", [""])[0]
            target_save = float(qs.get("target_save_l", [STATE["cfg"].TARGET_FUEL_SAVE_PER_LAP])[0])
            try:
                html_str = render_saved_lico_plot_html(pid, target_save)
            except Exception as ex:
                html_str = f"<html><body style='font-family:sans-serif;padding:24px;'><h3>Could not load LiCo plot</h3><p>{ex}</p></body></html>"
            raw = html_str.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        else:
            with open(os.path.join(BASE_DIR, "pitwall/static/pitwall.html"), "rb") as f:
                raw = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    def do_POST(self):
        role = self._get_auth_role()
        if not role:
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        perms = ROLE_PERMISSIONS.get(role, {})
        try:
            if self.path == "/api/simulate_custom":
                self._send_json(simulate_custom_stints(body.get("stints", [])))
            elif self.path == "/api/reoptimize_sandbox":
                cfg = STATE["cfg"]
                in_stints = body.get("stints", [])
                res = reoptimize_constrained_plan(
                    sandbox_stints=in_stints,
                    remaining_race_time_s=cfg.RACE_DURATION_MIN * 60.0,
                    base_lap_time_s=STATE["fastest_time"],
                    base_fuel_burn_l=STATE["base_fuel_burn"],
                    fuel_curve=STATE["fuel_curve"],
                    tank_capacity_l=cfg.TANK_CAPACITY_L,
                    reserve_fuel_l=cfg.RESERVE_FUEL_L,
                    pit_lane_loss_s=cfg.PIT_LANE_LOSS_S,
                    refuel_rate_lps=cfg.REFUEL_RATE_LPS,
                    tire_change_time_s=cfg.TIRE_CHANGE_TIME_S,
                    tires_concurrent=cfg.TIRES_CONCURRENT_WITH_FUEL,
                    max_stint_laps_tires=cfg.MAX_STINT_LAPS_TIRES,
                    pace_model=STATE["pace_model"],
                    roster=STATE["roster"],
                    driver_swap_time_s=cfg.DRIVER_SWAP_TIME_S,
                )
                if res is None:
                    self._send_json({"ok": False, "error": "No feasible strategy satisfies all pinned constraints. Try unpinning a stint or adjusting fuel/laps."})
                    return
                best = STATE["strategies"][0]
                res.delta_to_best_s = round(res.total_race_time_s - best.total_race_time_s, 2)
                res.lap_diff_to_best = res.total_laps - best.total_laps
                ser = serialize_strategy(res, rank=0)
                for i, st in enumerate(ser["stints"]):
                    if i < len(ser["stints"]) - 1 and i < len(in_stints):
                        st["_pins"] = in_stints[i].get("_pins") or {}
                    else:
                        st["_pins"] = {}
                self._send_json({"ok": True, "strategy": ser})
            elif self.path == "/api/set_favorite":
                if not perms.get("set_favorite"):
                    self._send_json({"ok": False, "error": f"Role '{role}' cannot set the race favourite strategy."}, code=403)
                    return
                with open(EVENTS_CONFIG_FILE, "r", encoding="utf-8") as f:
                    ev_cfg = json.load(f)
                akey = ev_cfg["active_event_key"]
                ev_cfg["events"][akey]["favorite_strategy"] = {
                    "source": body.get("source", "baseline"),
                    "name": body.get("name", ""),
                }
                with open(EVENTS_CONFIG_FILE, "w", encoding="utf-8") as f:
                    json.dump(ev_cfg, f, indent=2)
                self._send_json({"ok": True, "favorite_strategy": ev_cfg["events"][akey]["favorite_strategy"]})
            elif self.path == "/api/save_custom_strategy":
                if not perms.get("save_new"):
                    self._send_json({"ok": False, "error": f"Role '{role}' cannot save strategies."}, code=403)
                    return
                strat_name = body.get("name", "").strip()
                if not perms.get("overwrite_existing") and strat_name in get_saved_strategies():
                    self._send_json(
                        {"ok": False, "error": f"Role '{role}' cannot overwrite existing strategy '{strat_name}'. Use a new name."},
                        code=403,
                    )
                    return
                save_strategy(strat_name, body.get("stints", []))
                self._send_json({"ok": True, "saved": get_saved_strategies()})
            elif self.path == "/api/delete_custom_strategy":
                if not perms.get("delete"):
                    self._send_json({"ok": False, "error": f"Role '{role}' cannot delete strategies."}, code=403)
                    return
                delete_strategy(body.get("name", ""))
                self._send_json({"ok": True, "saved": get_saved_strategies()})
            elif self.path == "/api/build_lico":
                if not perms.get("build_lico"):
                    self._send_json({"ok": False, "error": f"Role '{role}' cannot create LiCo profiles."}, code=403)
                    return
                req_pid = (body.get("profile_id") or "").strip()
                if not perms.get("overwrite_existing") and req_pid and req_pid in load_lico_index():
                    self._send_json(
                        {"ok": False, "error": f"Role '{role}' cannot overwrite existing profile '{req_pid}'. Leave Profile ID blank to create a new one."},
                        code=403,
                    )
                    return
                ibt_b64 = body.get("ibt_base64", "")
                ibt_name = body.get("ibt_filename", "upload.ibt")
                ibt_path = body.get("ibt_path", "").strip()
                tmp_path = None
                if ibt_b64:
                    raw_bytes = base64.b64decode(ibt_b64)
                    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".ibt", prefix="pitwall_")
                    os.close(tmp_fd)
                    with open(tmp_path, "wb") as tf:
                        tf.write(raw_bytes)
                    ibt_path = tmp_path
                if not ibt_path or not os.path.exists(ibt_path):
                    self._send_json({"ok": False, "error": "Please select a valid .ibt telemetry file."}, code=400)
                    return
                try:
                    pid = build_and_save_lico_profile(
                        ibt_file_path=ibt_path,
                        car_name=body.get("car_name", "Unknown Car"),
                        track_name=body.get("track_name", "Unknown Track"),
                        setup_name=body.get("setup_name", "Baseline"),
                        track_condition=body.get("track_condition", "Dry"),
                        rolling_decel=float(body.get("rolling_decel", 0.35)),
                        drag_coeff=float(body.get("drag_coeff", 0.00056)),
                        max_lico_target_l=float(body.get("max_lico_target_l", 1.50)),
                        preview_target_save_l=float(body.get("preview_target_save_l", 0.50)),
                        steps=31,
                        profile_id=body.get("profile_id") or None,
                        show_charts=bool(body.get("show_charts", False)),
                    )
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)
                    self._send_json({"ok": True, "profile_id": pid, "lico_profiles": load_lico_index()})
                except Exception as ex:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)
                    self._send_json({"ok": False, "error": str(ex)}, code=400)
            elif self.path == "/api/delete_lico_profile":
                if not perms.get("delete"):
                    self._send_json({"ok": False, "error": f"Role '{role}' cannot delete LiCo profiles."}, code=403)
                    return
                pid = body.get("profile_id", "")
                idx = load_lico_index()
                if pid in idx:
                    del idx[pid]
                    with open(LICO_INDEX_FILE, "w", encoding="utf-8") as f:
                        json.dump(idx, f, indent=2)
                for suffix in (".json", "_charts.json", "_charts.pkl"):
                    p = LICO_PROFILES_DIR / f"{pid}{suffix}"
                    if p.exists():
                        p.unlink()
                self._send_json({"ok": True, "lico_profiles": idx})
            elif self.path == "/api/save_config":
                if not perms.get("edit_roster"):
                    self._send_json({"ok": False, "error": f"Role '{role}' cannot edit team roster or event settings."}, code=403)
                    return
                with open(TEAM_MEMBERS_FILE, "w", encoding="utf-8") as f:
                    json.dump(body["members"], f, indent=2)
                with open(EVENTS_CONFIG_FILE, "w", encoding="utf-8") as f:
                    json.dump(body["events_cfg"], f, indent=2)
                recompute_all()
                self._send_json(get_full_bootstrap_json(role=role))
        except Exception as e:
            print(f"[POST ERROR] {self.path}: {e}")


def run_pitwall_server(port: int | None = None):
    print("Initializing Interactive Pit Wall Engine...")
    ensure_data_dir_seeded()
    recompute_all()
    env_port = os.environ.get("PORT")
    bind_port = int(env_port) if env_port else (port or 8765)
    bind_host = "0.0.0.0" if env_port else "127.0.0.1"
    server = ThreadingHTTPServer((bind_host, bind_port), PitWallHandler)
    url = f"http://{bind_host}:{bind_port}"
    print(f"Pit Wall live at {url}")
    if bind_host == "127.0.0.1":
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    server.serve_forever()


if __name__ == "__main__":
    run_pitwall_server()
