import json
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import os
import tempfile
import webbrowser

def _serialize_strategies_for_web(top_strategies):
    payload = []
    for idx, strat in enumerate(top_strategies):
        trace_by_stint = {}
        for row in strat.lap_trace:
            trace_by_stint.setdefault(row["stint"], []).append(row)

        stints_data = []
        for st in strat.stints:
            s_rows = trace_by_stint[st.stint_number]
            start_t = 0.0 if st.stint_number == 1 else s_rows[0]["cum_time_s"] - s_rows[0]["lap_time_s"]
            end_t = s_rows[-1]["cum_time_s"]
            start_lap = s_rows[0]["lap"]
            end_lap = s_rows[-1]["lap"]
            clean_lap_t = float(np.mean([r["drive_time_s"] for r in s_rows]))
            burn_per_lap = st.fuel_loaded_l / max(st.laps, 1)

            stints_data.append({
                "stint": f"Stint {st.stint_number}",
                "driver": st.driver_name,
                "window": f"{format_hms(start_t)} → {format_hms(end_t)}",
                "laps": f"L{start_lap}–L{end_lap} ({st.laps}L)",
                "fuel_burn": f"{burn_per_lap:.3f} L/lap (-{st.fuel_save_target_l:.3f})",
                "lap_time": format_laptime(clean_lap_t),
                "pit_fuel": (
                    "Start Full" if st.stint_number == 1
                    else f"Fill to {st.fuel_target_in_tank_l:.1f} L (+{st.fuel_added_l:.1f} L)"
                ),
                "tires": (
                    "Start Set" if st.stint_number == 1
                    else ("NEW TIRES" if st.change_tires else "KEEP TIRES")
                )
            })

        delta_label = (
            "OPTIMAL" if idx == 0
            else (f"+{strat.delta_to_best_s:.1f}s" if strat.lap_diff_to_best == 0 else f"{strat.lap_diff_to_best} Lap(s)")
        )
        payload.append({
            "rank": idx + 1,
            "name": strat.strategy_name,
            "color": STRATEGY_COLORS[idx % len(STRATEGY_COLORS)],
            "total_laps": strat.total_laps,
            "total_time": format_hms(strat.total_race_time_s),
            "total_time_s": strat.total_race_time_s,
            "delta_label": delta_label,
            "pit_stops": max(len(strat.stints) - 1, 0),
            "stints": stints_data
        })
    return payload


def open_side_by_side_stint_dashboard(top_strategies):
    data_json = json.dumps(_serialize_strategies_for_web(top_strategies))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>iRacing Pit Wall — Side-by-Side Stint Comparison</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f4f6f9; color: #1a1d20; margin: 0; padding: 20px; }}
  h1 {{ font-size: 20px; margin: 0 0 14px 0; }}
  .summary-bar {{ background: #fff; border-radius: 8px; padding: 12px 18px; margin-bottom: 18px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); display: flex; justify-content: space-between; align-items: center; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; align-items: start; }}
  .card {{ background: #fff; border-radius: 8px; box-shadow: 0 2px 6px rgba(0,0,0,0.08); overflow: hidden; }}
  .card-header {{ padding: 14px 16px; color: #fff; display: flex; flex-direction: column; gap: 8px; }}
  select {{ padding: 8px 10px; font-size: 14px; font-weight: 600; border-radius: 5px; border: none; width: 100%; cursor: pointer; }}
  .meta {{ font-size: 13px; opacity: 0.95; display: flex; gap: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th {{ background: #2b3035; color: #fff; padding: 9px 6px; text-align: center; font-weight: 600; }}
  td {{ padding: 8px 6px; text-align: center; border-bottom: 1px solid #e9ecef; }}
  tr:nth-child(even) td {{ background: #f8f9fa; }}
  .tire-new {{ color: #198754; font-weight: 700; }}
  .tire-keep {{ color: #6c757d; }}
  @media (max-width: 1200px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
  <h1>3. Side-by-Side Stint-by-Stint Pit Wall Comparison</h1>
  <div class="summary-bar" id="diffBar"></div>
  <div class="grid">
    <div class="card">
      <div class="card-header" id="headerA">
        <select id="selectA" onchange="render()"></select>
        <div class="meta" id="metaA"></div>
      </div>
      <table>
        <thead>
          <tr><th>Stint</th><th>Driver</th><th>Race Clock</th><th>Lap Span</th><th>Fuel / Lap</th><th>Target Lap</th><th>Pit Fuel</th><th>Tires</th></tr>
        </thead>
        <tbody id="bodyA"></tbody>
      </table>
    </div>
    <div class="card">
      <div class="card-header" id="headerB">
        <select id="selectB" onchange="render()"></select>
        <div class="meta" id="metaB"></div>
      </div>
      <table>
        <thead>
          <tr><th>Stint</th><th>Driver</th><th>Race Clock</th><th>Lap Span</th><th>Fuel / Lap</th><th>Target Lap</th><th>Pit Fuel</th><th>Tires</th></tr>
        </thead>
        <tbody id="bodyB"></tbody>
      </table>
    </div>
  </div>

<script>
const STRATEGIES = {data_json};

function init() {{
  const selA = document.getElementById("selectA");
  const selB = document.getElementById("selectB");
  STRATEGIES.forEach((s, i) => {{
    const label = `#${{s.rank}} ${{s.name}} (${{s.total_laps}}L | ${{s.delta_label}})`;
    selA.add(new Option(label, i));
    selB.add(new Option(label, i));
  }});
  selA.value = 0;
  selB.value = STRATEGIES.length > 1 ? 1 : 0;
  render();
}}

function renderSide(idx, headerId, metaId, bodyId) {{
  const s = STRATEGIES[idx];
  document.getElementById(headerId).style.backgroundColor = s.color;
  document.getElementById(metaId).innerHTML =
    `<span><strong>Total:</strong> ${{s.total_laps}} Laps in ${{s.total_time}}</span>` +
    `<span><strong>Pit Stops:</strong> ${{s.pit_stops}}</span>` +
    `<span><strong>Gap to #1:</strong> ${{s.delta_label}}</span>`;

  const tbody = document.getElementById(bodyId);
  tbody.innerHTML = s.stints.map(st => `
    <tr>
      <td><strong>${{st.stint}}</strong></td>
      <td><strong>${{st.driver}}</strong></td>
      <td>${{st.window}}</td>
      <td>${{st.laps}}</td>
      <td>${{st.fuel_burn}}</td>
      <td>${{st.lap_time}}</td>
      <td>${{st.pit_fuel}}</td>
      <td class="${{st.tires === 'NEW TIRES' ? 'tire-new' : 'tire-keep'}}">${{st.tires}}</td>
    </tr>
  `).join("");
}}

function render() {{
  const idxA = parseInt(document.getElementById("selectA").value, 10);
  const idxB = parseInt(document.getElementById("selectB").value, 10);
  renderSide(idxA, "headerA", "metaA", "bodyA");
  renderSide(idxB, "headerB", "metaB", "bodyB");

  const a = STRATEGIES[idxA];
  const b = STRATEGIES[idxB];
  const lapDiff = a.total_laps - b.total_laps;
  const timeDiff = a.total_time_s - b.total_time_s;
  const comparison = lapDiff !== 0
    ? `<strong>#${{a.rank}} ${{a.name}}</strong> completes <strong>${{Math.abs(lapDiff)}} ${{lapDiff > 0 ? 'more' : 'fewer'}} lap(s)</strong> than <strong>#${{b.rank}} ${{b.name}}</strong>`
    : `<strong>#${{a.rank}} ${{a.name}}</strong> is <strong>${{Math.abs(timeDiff).toFixed(1)}}s ${{timeDiff <= 0 ? 'faster' : 'slower'}}</strong> than <strong>#${{b.rank}} ${{b.name}}</strong> (${{a.pit_stops}} vs ${{b.pit_stops}} stops)`;
  document.getElementById("diffBar").innerHTML = `<span><strong>Head-to-Head Delta:</strong> ${{comparison}}</span>`;
}}

init();
</script>
</body>
</html>"""

    out_path = os.path.join(tempfile.gettempdir(), "iracing_stint_comparison.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    webbrowser.open(f"file://{out_path}")

def compute_track_xy(lap_df):
    if 'Lat' in lap_df.columns and 'Lon' in lap_df.columns:
        lat, lon = lap_df['Lat'].values, lap_df['Lon'].values
        if np.std(lat) > 1e-7 and np.std(lon) > 1e-7:
            lat0, lon0 = np.mean(lat), np.mean(lon)
            x = (lon - lon0) * 111320.0 * np.cos(np.radians(lat0))
            y = (lat - lat0) * 111320.0
            return x, y
    return None, None


def _build_map_lico_segments(tx_full, ty_full, mask):
    """Full-resolution (x, y) coordinates with None separators so short coasting zones never vanish."""
    if tx_full is None or mask is None:
        return [], []
    m = np.asarray(mask, dtype=bool)
    xs, ys = [], []
    in_seg = False
    for i in range(len(m)):
        if m[i]:
            xs.append(round(float(tx_full[i]), 1))
            ys.append(round(float(ty_full[i]), 1))
            in_seg = True
        elif in_seg:
            xs.append(None)
            ys.append(None)
            in_seg = False
    return xs, ys


def _build_zone_overlays(dist_full, tx_full, ty_full, mask, zones, base_annotations, title_text, has_map):
    """Builds dynamic Plotly shapes (orange vrects) & annotations (speed labels + map Z-callouts) for a slider point."""
    shapes = []
    annotations = [dict(a) for a in base_annotations]
    if annotations:
        annotations[0]["text"] = title_text

    if mask is None:
        return shapes, annotations

    m = np.asarray(mask, dtype=bool)
    z_list = zones or []
    in_zone, s_idx, z_i = False, 0, 0
    for i in range(len(m)):
        if m[i] and not in_zone:
            in_zone, s_idx = True, i
        elif not m[i] and in_zone:
            in_zone = False
            info = z_list[z_i] if z_i < len(z_list) else None
            z_i += 1
            shapes.append({
                "type": "rect",
                "xref": "x",
                "yref": "y domain",
                "x0": float(dist_full[s_idx]),
                "x1": float(dist_full[i]),
                "y0": 0.0,
                "y1": 1.0,
                "fillcolor": "#ff7f0e",
                "opacity": 0.16,
                "layer": "below",
                "line": {"width": 0},
            })
            if info:
                annotations.append({
                    "x": 0.5 * (float(dist_full[s_idx]) + float(dist_full[i])),
                    "y": 1.0,
                    "xref": "x",
                    "yref": "y domain",
                    "text": f"<b>{info['zone_efficiency_L_per_s']:.2f} L/s</b><br>({info['lift_before_brake_m']:.0f}m)",
                    "showarrow": False,
                    "yanchor": "top",
                    "font": {"size": 9, "color": "#b35900"},
                })
                if has_map and tx_full is not None:
                    mi = (s_idx + i) // 2
                    annotations.append({
                        "x": float(tx_full[mi]),
                        "y": float(ty_full[mi]),
                        "xref": "x2",
                        "yref": "y2",
                        "text": f"Z{info['zone_id']:02d}: {info['zone_efficiency_L_per_s']:.2f}",
                        "showarrow": True,
                        "arrowhead": 0,
                        "ax": 16,
                        "ay": -12,
                        "font": {"size": 9, "color": "#b35900"},
                        "bgcolor": "rgba(255,255,255,0.85)",
                    })
    return shapes, annotations


def plot_validation_charts(lap_df, opt_res, fuel_curve, target_fuel_save, return_html=False):
    step = 4
    dist_full = lap_df['LapDist'].values
    dist = dist_full[::step]
    ref_kmh = (lap_df['Speed'].values * 3.6)[::step]
    sim_kmh = (opt_res['sim_speed'] * 3.6)[::step]
    coasting = opt_res['coasting_mask']
    zones = opt_res["zone_summaries"]
    tx_full, ty_full = compute_track_xy(lap_df)
    has_map = tx_full is not None

    # Build slider steps from Pareto points (falls back to single opt_res point if sim_speed not attached)
    slider_pts = [pt for pt in fuel_curve if "sim_speed" in pt]
    if not slider_pts:
        slider_pts = [{
            "target_fuel_l": target_fuel_save,
            "fuel_saved": opt_res["total_fuel_saved"],
            "time_loss": opt_res["total_time_loss"],
            "sim_speed": opt_res["sim_speed"],
            "coasting_mask": opt_res["coasting_mask"],
            "zone_summaries": opt_res.get("zone_summaries", []),
        }]

    init_idx = min(
        range(len(slider_pts)),
        key=lambda i: abs(slider_pts[i]["fuel_saved"] - target_fuel_save),
    )
    init_pt = slider_pts[init_idx]
    init_sim_kmh = (np.asarray(init_pt["sim_speed"]) * 3.6)[::step]
    init_title = (
        f"Speed Trace (Target: {init_pt['target_fuel_l']:.2f} L | "
        f"Saved: {init_pt['fuel_saved']:.3f} L | +{init_pt['time_loss']:.3f}s)"
    )

    if has_map:
        tx, ty = tx_full[::step], ty_full[::step]
        fig = make_subplots(
            rows=2, cols=2,
            specs=[[{"colspan": 1}, {"rowspan": 2}], [{"colspan": 1}, None]],
            subplot_titles=(
                init_title,
                "Circuit Map & LiCo Zones (Hover Synced)",
                "Pareto Frontier: Fuel Saved vs. Time Lost (Log X-Axis)"
            ),
            column_widths=[0.62, 0.38], row_heights=[0.58, 0.42],
            horizontal_spacing=0.06, vertical_spacing=0.14
        )
    else:
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=(init_title, "Pareto Frontier: Fuel Saved vs. Time Lost (Log X-Axis)"),
            row_heights=[0.60, 0.40],
            vertical_spacing=0.14,
        )

    fig.add_trace(go.Scatter(x=dist, y=ref_kmh, name="Reference", mode="lines", line=dict(color="#1f77b4", width=2.2), zorder=2), row=1, col=1)
    fig.add_trace(go.Scatter(x=dist, y=init_sim_kmh, name="LiCo Sim", mode="lines", line=dict(color="#ff7f0e", width=2, dash="solid"), zorder=1), row=1, col=1)

    valid_pts = [pt for pt in fuel_curve if pt["time_loss"] > 0]
    fig.add_trace(go.Scatter(
        x=[p["time_loss"] for p in valid_pts], y=[p["fuel_saved"] for p in valid_pts],
        name="Pareto Frontier", mode="lines+markers", marker=dict(size=8, color="#2ca02c"), line=dict(color="#2ca02c", width=2)
    ), row=2, col=1)

    star_trace_idx = len(fig.data)
    fig.add_trace(go.Scatter(
        x=[max(init_pt["time_loss"], 1e-4)], y=[init_pt["fuel_saved"]],
        name="Selected Target", mode="markers", marker=dict(size=14, color="#d62728", symbol="star")
    ), row=2, col=1)

    if has_map:
        track_idx = len(fig.data)
        fig.add_trace(go.Scatter(x=tx, y=ty, name="Track", mode="lines", line=dict(color="#aeb6bf", width=5)), row=1, col=2)

        init_lx, init_ly = _build_map_lico_segments(tx_full, ty_full, init_pt.get("coasting_mask", coasting))
        map_lico_idx = len(fig.data)
        fig.add_trace(go.Scatter(
            x=init_lx, y=init_ly, name="Active LiCo Zones", mode="lines",
            line=dict(color="#ff7f0e", width=8), connectgaps=False, hoverinfo="skip"
        ), row=1, col=2)

        fig.add_trace(go.Scatter(x=[tx[0]], y=[ty[0]], name="Start/Finish", mode="markers", marker=dict(size=10, color="#111", symbol="square")), row=1, col=2)
        cursor_idx = len(fig.data)
        fig.add_trace(go.Scatter(x=[tx[0]], y=[ty[0]], mode="markers", marker=dict(size=13, color="#d62728", line=dict(color="white", width=2)), showlegend=False, hoverinfo="skip"), row=1, col=2)

        fig.update_xaxes(visible=False, scaleanchor="y2", scaleratio=1, row=1, col=2)
        fig.update_yaxes(visible=False, row=1, col=2)

    base_annotations = [a.to_plotly_json() for a in fig.layout.annotations]
    init_shapes, init_annotations = _build_zone_overlays(
        dist_full, tx_full, ty_full,
        init_pt.get("coasting_mask", coasting),
        init_pt.get("zone_summaries", zones),
        base_annotations, init_title, has_map,
    )
    fig.update_layout(shapes=init_shapes, annotations=init_annotations)

    # Interactive slider updating speed trace, Pareto star, map segments, shaded vrects, and efficiency labels
    steps_ui, slider_js_data = [], []
    for pt in slider_pts:
        s_kmh = np.round((np.asarray(pt["sim_speed"]) * 3.6)[::step], 2).tolist()
        t_loss = max(float(pt["time_loss"]), 1e-4)
        f_save = float(pt["fuel_saved"])
        new_title = (
            f"Speed Trace (Target: {pt['target_fuel_l']:.2f} L | "
            f"Saved: {f_save:.3f} L | +{pt['time_loss']:.3f}s)"
        )
        p_mask = pt.get("coasting_mask")
        p_zones = pt.get("zone_summaries", [])
        lx, ly = _build_map_lico_segments(tx_full, ty_full, p_mask) if has_map else ([], [])
        p_shapes, p_annots = _build_zone_overlays(
            dist_full, tx_full, ty_full, p_mask, p_zones,
            base_annotations, new_title, has_map,
        )
        slider_js_data.append({
            "s_kmh": s_kmh,
            "t_loss": t_loss,
            "f_save": f_save,
            "title": new_title,
            "lx": lx,
            "ly": ly,
            "shapes": p_shapes,
            "annotations": p_annots,
        })
        steps_ui.append(dict(
            method="skip",
            label=f"{f_save:.2f}L",
            args=[],
        ))

    sliders = [dict(
        active=init_idx,
        currentvalue={"prefix": "LiCo Fuel Saving Target: ", "font": {"size": 13}},
        pad={"t": 55, "b": 10},
        steps=steps_ui,
    )] if len(steps_ui) > 1 else []

    spike_style = dict(showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1, spikecolor="#6c757d", spikedash="dash")
    fig.update_xaxes(title_text="Track Distance (m)", **spike_style, row=1, col=1)
    fig.update_xaxes(title_text="Lap Time Lost (s — Log Scale)", type="log", **spike_style, row=2, col=1)
    fig.update_yaxes(title_text="Speed (km/h)", range=[0, max(ref_kmh) * 1.14], **spike_style, row=1, col=1)
    fig.update_yaxes(title_text="Fuel Saved (L/lap)", **spike_style, row=2, col=1)
    fig.update_layout(
        height=920, template="plotly_white", hovermode="closest",
        sliders=sliders,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    if not has_map:
        if return_html:
            return fig.to_html(full_html=True, include_plotlyjs="cdn")
        fig.show()
        return

    post_script = f"""
    var gd = document.getElementsByClassName('plotly-graph-div')[0];
    var tx = {json.dumps(np.round(tx, 1).tolist())}, ty = {json.dumps(np.round(ty, 1).tolist())};
    var SLIDER_DATA = {json.dumps(slider_js_data)};
    var busy = false, lastIdx = -1;

    gd.on('plotly_sliderchange', function(e) {{
        var idx = (e.step && typeof e.step._index === 'number') ? e.step._index : e.slider.active;
        var d = SLIDER_DATA[idx];
        if (!d) return;
        Plotly.restyle(gd, {{y: [d.s_kmh]}}, [1]);
        Plotly.restyle(gd, {{x: [[d.t_loss]], y: [[d.f_save]]}}, [{star_trace_idx}]);
        Plotly.restyle(gd, {{x: [d.lx], y: [d.ly]}}, [{map_lico_idx}]);
        Plotly.relayout(gd, {{shapes: d.shapes, annotations: d.annotations}});
    }});

    gd.on('plotly_hover', function(d) {{
        var p = d.points[0];
        if ((p.curveNumber === 0 || p.curveNumber === 1 || p.curveNumber === {track_idx}) && !busy && p.pointIndex !== lastIdx) {{
            busy = true; lastIdx = p.pointIndex;
            requestAnimationFrame(function() {{
                Plotly.restyle(gd, {{x: [[tx[lastIdx]]], y: [[ty[lastIdx]]]}}, [{cursor_idx}]).then(function() {{
                    if (p.curveNumber === {track_idx}) {{
                        Plotly.Fx.hover(gd, [{{curveNumber: 0, pointNumber: lastIdx}}, {{curveNumber: 1, pointNumber: lastIdx}}]);
                    }}
                    busy = false;
                }});
            }});
        }}
    }});
    """
    if return_html:
        html_out = fig.to_html(full_html=True, include_plotlyjs="cdn")
        return html_out.replace("</body>", f"<script>{post_script}</script></body>")
    fig.show(post_script=post_script)

def format_hms(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def format_laptime(seconds):
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m:d}:{s:06.3f}"


STRATEGY_COLORS = [
    "#2ca02c",  # #1 Optimal (Green)
    "#1f77b4",  # #2 (Blue)
    "#ff7f0e",  # #3 (Orange)
    "#9467bd",  # #4 (Purple)
    "#17becf",  # #5 (Cyan)
    "#e377c2",  # #6 (Pink)
    "#8c564b",  # #7 (Brown)
    "#7f7f7f",  # #8 (Gray)
]


def plot_strategy_comparison(strategies):
    if not strategies:
        return
    top = strategies[:8]
    best = top[0]
    ref_avg_lap = best.total_race_time_s / max(best.total_laps, 1)

    # --- FIGURE 1: Color-Synced Ranking Bar Chart + Lap-by-Lap Cumulative Delta ---
    fig_charts = make_subplots(
        rows=2, cols=1,
        subplot_titles=(
            "1. Strategy Ranking: Total Laps & Gap to #1 Optimal",
            f"2. Lap-by-Lap Cumulative Delta vs. #1 Optimal Avg Race Pace ({ref_avg_lap:.3f}s/lap)"
        ),
        vertical_spacing=0.16,
        row_heights=[0.46, 0.54]
    )

    # Panel 1: Horizontal Bar Chart (reversed so #1 Optimal sits at top)
    rev_indices = list(reversed(range(len(top))))
    labels = [f"#{i+1} {top[i].strategy_name}" for i in rev_indices]
    x_vals = [
        top[i].delta_to_best_s if top[i].lap_diff_to_best == 0 else abs(top[i].delta_to_best_s)
        for i in rev_indices
    ]
    bar_text = [
        f"  {top[i].total_laps}L | {format_hms(top[i].total_race_time_s)} | "
        + ("OPTIMAL" if i == 0 else (f"+{top[i].delta_to_best_s:.1f}s" if top[i].lap_diff_to_best == 0 else f"{top[i].lap_diff_to_best} Lap(s)"))
        for i in rev_indices
    ]
    bar_colors = [STRATEGY_COLORS[i % len(STRATEGY_COLORS)] for i in rev_indices]

    fig_charts.add_trace(go.Bar(
        x=x_vals, y=labels, orientation="h",
        text=bar_text, textposition="outside",
        marker_color=bar_colors, showlegend=False
    ), row=1, col=1)

    # Panel 2: Lap-by-Lap Delta vs #1 Optimal Predicted Average Race Pace (Synced Colors)
    # Iterate 0 -> len(top)-1 so legend lists #1 Optimal first on the left
    for idx in range(len(top)):
        strat = top[idx]
        laps = [r["lap"] for r in strat.lap_trace]
        deltas = [r["cum_time_s"] - (r["lap"] * ref_avg_lap) for r in strat.lap_trace]
        fig_charts.add_trace(go.Scatter(
            x=laps, y=deltas, mode="lines",
            name=f"#{idx + 1} {strat.strategy_name} ({strat.total_laps}L | {'OPTIMAL' if idx == 0 else f'+{strat.delta_to_best_s:.1f}s'})",
            line=dict(color=STRATEGY_COLORS[idx % len(STRATEGY_COLORS)], width=3.2 if idx == 0 else 1.8),
            visible=True if idx < 4 else "legendonly"
        ), row=2, col=1)

    fig_charts.add_hline(y=0.0, line_dash="dot", line_color="#666666", row=2, col=1)
    fig_charts.update_xaxes(title_text="Time Spread vs. #1 Optimal (s)", range=[0, max(x_vals + [1.0]) * 1.45], row=1,
                            col=1)
    fig_charts.update_yaxes(title_text="Cum. Delta vs #1 Avg Pace (s)", row=2, col=1)
    fig_charts.update_xaxes(title_text="Race Lap Number", row=2, col=1)
    fig_charts.update_layout(
        height=1050,
        template="plotly_white",
        margin=dict(l=280, r=40, t=70, b=140),
        legend=dict(
            orientation="h",
            y=-0.10,
            yanchor="top",
            x=0.5,
            xanchor="center"
        )
    )

    fig_charts.show()

    # --- FIGURE 2: Standalone Full-Height Stint-by-Stint Pit Wall Table ---
    num_stints = len(best.stints)
    stint_col, race_time_col, laps_col, fuel_burn_col, laptime_col, pit_fuel_col, tires_col = [], [], [], [], [], [], []
    trace_by_stint = {}
    for row in best.lap_trace:
        trace_by_stint.setdefault(row["stint"], []).append(row)

    for st in best.stints:
        s_rows = trace_by_stint[st.stint_number]
        start_t = 0.0 if st.stint_number == 1 else s_rows[0]["cum_time_s"] - s_rows[0]["lap_time_s"]
        end_t = s_rows[-1]["cum_time_s"]
        start_lap = s_rows[0]["lap"]
        end_lap = s_rows[-1]["lap"]
        clean_lap_t = np.mean([r["drive_time_s"] for r in s_rows])
        burn_per_lap = st.fuel_loaded_l / max(st.laps, 1)

        stint_col.append(f"Stint {st.stint_number}")
        race_time_col.append(f"{format_hms(start_t)} → {format_hms(end_t)}")
        laps_col.append(f"L{start_lap}–L{end_lap} ({st.laps}L)")
        fuel_burn_col.append(f"{burn_per_lap:.3f} L/lap (-{st.fuel_save_target_l:.3f})")
        laptime_col.append(format_laptime(clean_lap_t))
        pit_fuel_col.append(
            "Start Full" if st.stint_number == 1
            else f"Fill to {st.fuel_target_in_tank_l:.1f} L (+{st.fuel_added_l:.1f} L)"
        )
        tires_col.append("Start Set" if st.stint_number == 1 else ("NEW TIRES" if st.change_tires else "KEEP TIRES"))

    fig_table = go.Figure(data=[go.Table(
        columnwidth=[75, 165, 115, 155, 110, 175, 105],
        header=dict(
            values=["Stint", "Race Clock Window", "Lap Span", "Target Fuel / Lap", "Target Lap Time", "Pit Stop Fuel", "Pit Stop Tires"],
            fill_color="#1f77b4", font=dict(color="white", size=13), align="center", height=38
        ),
        cells=dict(
            values=[stint_col, race_time_col, laps_col, fuel_burn_col, laptime_col, pit_fuel_col, tires_col],
            fill_color=[["#f8f9fa", "#ffffff"] * ((num_stints + 1) // 2)][:num_stints],
            font=dict(color="#111111", size=12), align="center", height=32
        )
    )])

    fig_table.update_layout(
        title=dict(
            text=f"3. Stint-by-Stint Pit Wall Plan — #1 Optimal: {best.strategy_name} ({best.total_laps} Laps in {format_hms(best.total_race_time_s)})",
            x=0.02, y=0.98
        ),
        height=130 + (num_stints * 40),
        margin=dict(l=30, r=30, t=55, b=20)
    )
    #fig_table.show()
    open_side_by_side_stint_dashboard(top)






