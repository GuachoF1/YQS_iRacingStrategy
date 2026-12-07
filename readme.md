# YQS iRacing Endurance Strategy & Telemetry Optimizer

A telemetry-driven endurance race strategy optimizer and live driver calibration toolkit for iRacing.

## Project Structure

- **`main.py`** — Main entry point: parses `.ibt` telemetry, computes optimal Lift-and-Coast (LiCo) curves, simulates multi-stint race strategies, and launches interactive pit-wall charts + side-by-side HTML strategy comparator.
- **`config.py`** — Car/track profiles (e.g., 12h of Spa Porsche 992 Cup, 24h of Daytona Dallara P217 LMP2), pit rules, physics constants, and active profile selector.
- **`ibt_parser.py`** — Extracts fastest clean lap telemetry, fuel burn, and GPS track coordinates from iRacing `.ibt` files.
- **`physics_sim.py`** — Equimarginal Lift-and-Coast optimizer using vehicle aerodynamic drag (`DRAG_COEFF`) and rolling resistance (`ROLLING_DECEL`).
- **`pace_model.py`** — Lap-time simulation modeling outlap warmup penalty, linear + cliff tire degradation, fuel-weight sensitivity, and track temperature/weather hooks.
- **`strategy_optimizer.py`** — Evaluates and ranks hundreds of endurance pit/fuel/tire strategies by total laps completed and total race time.
- **`visualizer.py`** — Generates color-synced Plotly telemetry/strategy charts and a live side-by-side HTML pit-wall comparison dashboard.
- **`calibrator.py`** — Offline `.ibt` calibration script (supports single files or a folder of solo test runs) that extracts driver-specific pace, fuel-weight, tire-wear, and coast-down constants into `driver_profiles.json`.
- **`live_calibrator.py`** — Real-time `pyirsdk` live telemetry coach with an always-on-top overlay window that guides drivers step-by-step through solo calibration tests and saves results to `driver_profiles.json`.

---

## Installation & Setup

### 1. Prerequisites
- **Python 3.10+** (Windows recommended for `pyirsdk` live telemetry)
- **Git**

### 2. Clone & Install Dependencies
Open the project in PyCharm (or a terminal) and install the required Python packages:

```bash
pip install numpy pandas plotly pyirsdk
```

*(Optional — only needed if building standalone `.exe` files for teammates without Python):*
```bash
pip install pyinstaller
```

### 3. Configure Local Telemetry Path
1. Open **`config.py`**.
2. Set `ACTIVE_PROFILE_KEY` to your target event (e.g., `"spa_12h_992_cup"` or `"daytona_24h_p217_lmp2"`).
3. Update `IBT_FILE_PATH` in that profile to point to a clean `.ibt` telemetry file on your local machine.

---

## How to Run Each Module

### 1. Run the Endurance Strategy Optimizer
```bash
python main.py
```
- Computes (and caches to `.pkl`) the optimal LiCo curve, ranks the top strategies in the console, and opens the interactive Plotly charts and side-by-side HTML strategy comparator in your browser.
- Set `FORCE_RECOMPUTE = True` in `main.py` whenever you change the `.ibt` file or physics parameters.

### 2. Run the Live Calibration Overlay (During iRacing Solo Practice)
1. Set iRacing display mode to **Borderless Windowed** (`Graphics -> Borderless` checked).
2. Run:
   ```bash
   python live_calibrator.py
   ```
3. Follow the color-coded instructions in the floating overlay window (Outlap -> Straight-line Coast-Down -> Low-Fuel Run -> Long Tire-Wear Run).
4. Once all 4 bars reach 100%, your personalized driver profile is automatically saved to **`driver_profiles.json`** under your iRacing `UserID`.

### 3. Run Offline Calibration from `.ibt` Files
1. Place one or more solo practice `.ibt` files into a folder (e.g., `telemetry/calibration_runs`).
2. Update `TEST_TELEMETRY_PATH` at the bottom of **`calibrator.py`** and run:
   ```bash
   python calibrator.py
   ```

### 4. Build Standalone `.exe` for Teammates (No Python Required)
To package the Live Test Coach into a single double-clickable executable for teammates:
```bash
pyinstaller --onefile --noconsole --name "iRacingTestCoach" live_calibrator.py
```
The compiled executable will appear in `dist/iRacingTestCoach.exe`.

---

## Team Collaboration Rules (Git)
- **Pull before editing:** Always run `Git -> Pull` (`Ctrl + T`) before starting work.
- **Keep large files local:** Never commit `.ibt`, `.pkl`, `.html`, `.venv/`, or `dist/` (already excluded via `.gitignore`).
- **Share driver data:** Commit and push `driver_profiles.json` whenever new driver calibration profiles are added.
