import irsdk
import pandas as pd
import numpy as np

def extract_fastest_lap_from_ibt(ibt_file_path):
    """
    Opens an iRacing .ibt telemetry file and extracts the fastest clean flying lap
    as a 60Hz pandas DataFrame.
    """
    ibt = irsdk.IBT()
    ibt.open(ibt_file_path)

    channels = ['Lap', 'LapDist', 'Speed', 'Throttle', 'Brake', 'FuelUsePerHour', 'FuelLevel', 'OnPitRoad', 'Lat', 'Lon', 'Yaw']
    available = set(ibt.var_headers_names)
    data = {ch: ibt.get_all(ch) for ch in channels if ch in available}
    df = pd.DataFrame(data)
    ibt.close()

    if df.empty or 'Lap' not in df.columns:
        raise ValueError("Telemetry file is empty or missing required 'Lap' channel.")

    # Convert FuelUsePerHour (kg/h in iRacing) to Liters per second (~0.75 kg/L density)
    if 'FuelUsePerHour' in df.columns:
        df['FuelFlowLPS'] = (df['FuelUsePerHour'] / 0.75) / 3600.0
    else:
        df['FuelFlowLPS'] = 0.030  # Fallback estimate if channel is missing

    valid_laps = []
    for lap_num, group in df.groupby('Lap'):
        if lap_num <= 0:
            continue
        if 'OnPitRoad' in group.columns and group['OnPitRoad'].any():
            continue
        # Ensure it's a full flying lap (starts near 0m and covers >1500m)
        if group['LapDist'].min() > 50 or (group['LapDist'].max() - group['LapDist'].min()) < 1500:
            continue

        lap_time = len(group) / 60.0  # 60Hz sampling
        valid_laps.append((lap_time, int(lap_num), group.reset_index(drop=True)))

    if not valid_laps:
        raise ValueError("No complete, clean flying laps found in this .ibt file.")

    valid_laps.sort(key=lambda x: x[0])
    fastest_time, fastest_lap_num, ref_lap_df = valid_laps[0]

    # Calculate actual fuel burned on the reference lap
    if 'FuelLevel' in ref_lap_df.columns:
        ref_fuel_burn = float(ref_lap_df['FuelLevel'].iloc[0] - ref_lap_df['FuelLevel'].iloc[-1])
        # Fallback to integrated fuel flow if FuelLevel delta is noisy/zero
        if ref_fuel_burn <= 0.1:
            ref_fuel_burn = float(np.sum(ref_lap_df['FuelFlowLPS'] * (1.0 / 60.0)))
    else:
        ref_fuel_burn = float(np.sum(ref_lap_df['FuelFlowLPS'] * (1.0 / 60.0)))

    print(f"[IBT Parser] Loaded Lap #{fastest_lap_num} | Time: {fastest_time:.3f}s | Fuel Burn: {ref_fuel_burn:.3f} L")
    return ref_lap_df, fastest_time, ref_fuel_burn
