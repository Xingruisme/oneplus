# screen-bloodflow-core

OnePlus Pad capture, live CPG, and session viewers extracted from
[screen-bloodflow](https://github.com/SiqiZhang9/screen-bloodflow).

## Tools

| Script | Role |
| --- | --- |
| `oneplus_camera_ppg_monitor.py` | Record capacitance + camera PPG (+ optional MAX30101) |
| `oneplus_perfusion_monitor.py` | Same recording pipeline with a live CPG / quality UI |
| `oneplus_cap_camera_thermal_monitor.py` | Capacitance + camera PPG + tablet / NTC thermal |
| `oneplus_perfusion_map.py` | Offline per-pixel CPG map from a saved session |
| `measure_oneplus.py` | Scrub recordings and save contact regions |
| `oneplus_view.py` | Inspect saved regions, PPG, and quality scores |

Sessions write under `data_oneplus/` (gitignored).

## Setup

```bash
python3 -m pip install -r requirements.txt
```

Live camera PPG needs the companion app:

```bash
cd oneplus-cap-monitor && ./gradlew installDebug
```

Rooted adb access to the Pad capacitance nodes is required, same as the parent repo.

```bash
python3 oneplus_perfusion_monitor.py
python3 oneplus_view.py data_oneplus/cap_log/<session>
```
