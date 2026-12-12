import numpy as np

def detect_gls_indices(lap_df, brake_threshold=0.01, min_zone_gap_m=150.0):

    speed = lap_df['Speed'].values
    dist = lap_df['LapDist'].values
    n = len(speed)

    if 'Brake' in lap_df.columns:
        braking = lap_df['Brake'].values > brake_threshold
    else:
        dt = np.maximum(np.diff(dist, prepend=dist[0]) / np.maximum(speed, 1.0), 1e-4)
        accel = np.gradient(speed) / dt
        braking = accel < -4.5

    gls_indices = []
    for i in range(1, n):
        if braking[i] and not braking[i - 1]:
            gls_indices.append(i)

    if not gls_indices or gls_indices[-1] < n - 5:
        gls_indices.append(n - 1)

    return np.array(gls_indices, dtype=int)

def compute_perturbation_sensitivity(lap_df, rolling_decel, drag_coeff, pulse_duration=0.10):
    speed = lap_df['Speed'].values
    dist = lap_df['LapDist'].values
    n = len(speed)
    gls_indices = detect_gls_indices(lap_df)
    sensitivity = np.full(n, np.nan)

    for i in range(n - 2):
        next_gls_candidates = gls_indices[gls_indices > i + 1]
        if len(next_gls_candidates) == 0:
            continue
        end_idx = next_gls_candidates[0]

        if 'Brake' in lap_df.columns and lap_df['Brake'].values[i] > 0.05:
            continue

        decel_i = rolling_decel + drag_coeff * (speed[i] ** 2)
        v_perturbed = max(speed[i] - decel_i * pulse_duration, 1.0)

        sim_seg = speed[i:end_idx + 1].copy()
        sim_seg[0] = v_perturbed
        v_curr = v_perturbed

        for k in range(1, len(sim_seg)):
            ds = max(dist[i + k] - dist[i + k - 1], 0.0)
            ref_dv2 = speed[i + k] ** 2 - speed[i + k - 1] ** 2
            v_next = np.sqrt(max(v_curr ** 2 + ref_dv2, 1.0))
            if v_next >= speed[i + k]:
                sim_seg[k] = speed[i + k]
                break
            sim_seg[k] = v_next
            v_curr = v_next

        ds_arr = np.diff(dist[i:end_idx + 1])
        v_ref_mid = 0.5 * (speed[i:end_idx] + speed[i + 1:end_idx + 1])
        v_sim_mid = 0.5 * (sim_seg[:-1] + sim_seg[1:])
        sensitivity[i] = max(
            np.sum(ds_arr / np.maximum(v_sim_mid, 1.0)) - np.sum(ds_arr / np.maximum(v_ref_mid, 1.0)),
            0.0
        )

    return sensitivity, gls_indices

def find_apex_index(brake_idx, next_brake_idx, speed_ref):
    """
    Finds the true deepest minimum speed (green arrow) of a corner or multi-apex complex
    by tracking the running minimum after `brake_idx` until the car accelerates back up
    by at least 5.0 m/s (+18 km/h) on the exit straight.
    """
    n = len(speed_ref)
    limit = min(next_brake_idx, n - 1)
    if limit <= brake_idx + 1:
        return min(brake_idx + 1, n - 1)

    min_idx = brake_idx + 1
    min_val = speed_ref[min_idx]

    for i in range(brake_idx + 1, limit + 1):
        if speed_ref[i] < min_val:
            min_val = speed_ref[i]
            min_idx = i
        elif speed_ref[i] > min_val + 5.0:
            # Car has clearly exited the corner complex and is accelerating down the next straight
            break

    return min_idx

def propagate_coast_segment(start_idx, b_idx, apex_idx, speed_ref, dist, rolling_decel, drag_coeff):
    """
    Integrates coasting from `start_idx` continuously downward until it intersects
    the reference braking trace anywhere down to the true corner complex apex (`apex_idx`).
    """
    sim_seg = speed_ref[start_idx:apex_idx + 1].copy()
    v_curr = speed_ref[start_idx]
    coast_end_idx = start_idx
    intersected = False

    for k in range(1, len(sim_seg)):
        global_idx = start_idx + k
        ds = max(dist[global_idx] - dist[global_idx - 1], 0.0)
        if ds <= 0:
            continue

        if not intersected:
            decel = rolling_decel + drag_coeff * (v_curr ** 2)
            v_next_sq = max(v_curr ** 2 - 2.0 * decel * ds, 1.0)
            v_next = np.sqrt(v_next_sq)

            if global_idx < b_idx:
                if v_next > speed_ref[global_idx]:
                    v_next = speed_ref[global_idx]
                sim_seg[k] = v_next
                v_curr = v_next
                coast_end_idx = global_idx
            else:
                # Keep coasting until the reference braking trace drops to our coasting speed
                if v_next >= speed_ref[global_idx]:
                    intersected = True
                    sim_seg[k] = speed_ref[global_idx]
                    v_curr = speed_ref[global_idx]
                    coast_end_idx = global_idx
                else:
                    if v_next < speed_ref[apex_idx] - 0.50:
                        return None, 0.0, start_idx, "too_early"
                    sim_seg[k] = v_next
                    v_curr = v_next
                    coast_end_idx = global_idx
        else:
            sim_seg[k] = speed_ref[global_idx]

    if not intersected:
        return None, 0.0, start_idx, "too_early"

    ds_arr = np.diff(dist[start_idx:apex_idx + 1])
    v_ref_mid = 0.5 * (speed_ref[start_idx:apex_idx] + speed_ref[start_idx + 1:apex_idx + 1])
    v_sim_mid = 0.5 * (sim_seg[:-1] + sim_seg[1:])

    dt_ref = np.sum(ds_arr / np.maximum(v_ref_mid, 1.0))
    dt_sim = np.sum(ds_arr / np.maximum(v_sim_mid, 1.0))
    time_loss = max(dt_sim - dt_ref, 0.0)

    return sim_seg, time_loss, coast_end_idx, "ok"

def build_zone_profiles(lap_df, rolling_decel, drag_coeff, idle_fuel_lps=0.002):
    speed = lap_df['Speed'].values
    dist = lap_df['LapDist'].values
    throttle = lap_df['Throttle'].values if 'Throttle' in lap_df.columns else np.ones(len(speed))
    fuel_flow = lap_df['FuelFlowLPS'].values if 'FuelFlowLPS' in lap_df.columns else np.full(len(speed), 0.030)
    gls_indices = detect_gls_indices(lap_df)

    brake_points = [idx for idx in gls_indices if idx < len(speed) - 5]

    zones = []
    for j, b_idx in enumerate(brake_points):
        prev_apex = brake_points[j - 1] if j > 0 else 0
        next_b = brake_points[j + 1] if (j + 1) < len(brake_points) else len(speed) - 1
        apex_idx = find_apex_index(b_idx, next_b, speed)
        if b_idx - prev_apex > 15:
            zones.append((prev_apex, b_idx, apex_idx))

    zone_profiles = []
    for z_start, b_idx, apex_idx in zones:
        # Find where the driver was still on full throttle right before `b_idx`
        ref_lift_idx = b_idx
        while ref_lift_idx > z_start and throttle[ref_lift_idx] < 0.80:
            ref_lift_idx -= 1

        profile = []
        # Step backward from the driver's natural lift point toward previous braking zone
        for idx in range(ref_lift_idx - 1, z_start, -1):
            sim_seg, time_loss, coast_end_idx, status = propagate_coast_segment(
                idx, b_idx, apex_idx, speed, dist, rolling_decel, drag_coeff
            )
            if status == "too_early":
                break  # Reached physical apex speed limit for this corner
            if status != "ok" or time_loss < 0.002:
                continue

            # Fuel saved from new lift point `idx` up to the new delayed braking point `coast_end_idx`
            ds_coast = np.diff(dist[idx:coast_end_idx + 1])
            v_ref_coast = 0.5 * (speed[idx:coast_end_idx] + speed[idx + 1:coast_end_idx + 1])
            dt_ref_coast = ds_coast / np.maximum(v_ref_coast, 1.0)
            ff_coast = fuel_flow[idx:coast_end_idx]
            fuel_saved = float(np.sum(np.maximum(ff_coast - idle_fuel_lps, 0.0) * dt_ref_coast))

            if fuel_saved <= 0.001:
                continue

            profile.append({
                "start_idx": idx,
                "end_idx": apex_idx,
                "brake_idx": b_idx,
                "coast_end_idx": coast_end_idx,
                "lift_dist_m": float(dist[b_idx] - dist[idx]),
                "new_brake_dist_m": float(dist[coast_end_idx]),
                "fuel_saved": fuel_saved,
                "time_loss": time_loss,
                "sim_seg": sim_seg,
            })

        for m in range(len(profile)):
            if m == 0:
                df = profile[m]["fuel_saved"]
                dt = max(profile[m]["time_loss"], 1e-6)
            else:
                df = profile[m]["fuel_saved"] - profile[m - 1]["fuel_saved"]
                dt = max(profile[m]["time_loss"] - profile[m - 1]["time_loss"], 1e-6)
            profile[m]["marginal_eff"] = df / dt
            profile[m]["zone_eff"] = profile[m]["fuel_saved"] / max(profile[m]["time_loss"], 1e-6)

        zone_profiles.append(profile)

    return zones, zone_profiles

def solve_for_fuel_target(lap_df, target_fuel_save_per_lap, zone_profiles, mode="zone"):
    """
    mode="zone"     -> equalizes average zone efficiency (fuel_saved / time_loss) across all active zones
    mode="marginal" -> equalizes marginal efficiency (dFuel / dTime) across all active zones
    """
    speed = lap_df['Speed'].values
    dist = lap_df['LapDist'].values
    n = len(speed)
    eff_key = "zone_eff" if mode == "zone" else "marginal_eff"

    if target_fuel_save_per_lap <= 0.0:
        return {
            "sim_speed": speed.copy(),
            "coasting_mask": np.zeros(n, dtype=bool),
            "zone_summaries": [],
            "total_fuel_saved": 0.0,
            "total_time_loss": 0.0,
        }

    # Find realistic upper bound from actual data
    all_effs = [step[eff_key] for prof in zone_profiles for step in prof if step[eff_key] < 100.0]
    high_eff = max(all_effs) * 1.1 if all_effs else 50.0
    low_eff = 0.0
    best_selection = [None] * len(zone_profiles)

    for _ in range(50):
        mid_eff = 0.5 * (low_eff + high_eff)
        total_fuel = 0.0
        current_selection = []

        for profile in zone_profiles:
            # Find all steps that meet or exceed the efficiency threshold `mid_eff`
            valid_steps = [step for step in profile if step[eff_key] >= mid_eff]
            chosen = valid_steps[-1] if valid_steps else None
            current_selection.append(chosen)
            if chosen is not None:
                total_fuel += chosen["fuel_saved"]

        best_selection = current_selection
        if total_fuel < target_fuel_save_per_lap:
            high_eff = mid_eff
        else:
            low_eff = mid_eff

    sim_speed = speed.copy()
    coasting_mask = np.zeros(n, dtype=bool)
    zone_summaries = []
    total_fuel_saved = 0.0
    total_time_loss = 0.0

    for z_idx, sel in enumerate(best_selection):
        if sel is not None:
            s_i, e_i, c_i = sel["start_idx"], sel["end_idx"], sel["coast_end_idx"]
            sim_speed[s_i:e_i + 1] = sel["sim_seg"]
            coasting_mask[s_i:c_i + 1] = True
            total_fuel_saved += sel["fuel_saved"]
            total_time_loss += sel["time_loss"]

            zone_summaries.append({
                "zone_id": z_idx + 1,
                "brake_dist_m": round(float(dist[e_i]), 1),
                "lift_before_brake_m": round(float(sel["lift_dist_m"]), 1),
                "fuel_saved_L": round(sel["fuel_saved"], 4),
                "time_loss_s": round(sel["time_loss"], 4),
                "zone_efficiency_L_per_s": round(sel["zone_eff"], 3),
                "marginal_efficiency_L_per_s": round(sel["marginal_eff"], 3),
            })

    return {
        "sim_speed": sim_speed,
        "coasting_mask": coasting_mask,
        "zone_summaries": zone_summaries,
        "total_fuel_saved": total_fuel_saved,
        "total_time_loss": total_time_loss,
    }

def optimize_equimarginal_lico(
    lap_df,
    target_fuel_save_per_lap,
    rolling_decel,
    drag_coeff,
    mode="zone",
    max_target_l=0.45,
    steps=12,
):
    print(f"[Physics Sim] Coasting Model -> Rolling Decel: {rolling_decel:.5f} m/s2 | Drag Coeff: {drag_coeff:.7f}")

    sensitivity, _ = compute_perturbation_sensitivity(lap_df, rolling_decel, drag_coeff)
    _, zone_profiles = build_zone_profiles(lap_df, rolling_decel, drag_coeff)

    target_res = solve_for_fuel_target(lap_df, target_fuel_save_per_lap, zone_profiles, mode=mode)
    target_res["sensitivity"] = sensitivity
    target_res["rolling_decel"] = rolling_decel
    target_res["drag_coeff"] = drag_coeff

    fuel_curve = []
    for target_f in np.linspace(0.0, max_target_l, steps):
        pt = solve_for_fuel_target(lap_df, float(target_f), zone_profiles, mode=mode)
        fuel_curve.append({
            "name": f"Save_{target_f:.2f}L" if target_f > 0 else "Push_0.00L",
            "target_fuel_l": float(target_f),
            "time_loss": pt["total_time_loss"],
            "fuel_saved": pt["total_fuel_saved"],
            "sim_speed": pt["sim_speed"],
            "coasting_mask": pt["coasting_mask"],
            "zone_summaries": pt["zone_summaries"],
        })

    return target_res, fuel_curve

