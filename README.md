# 🌡️ Earth Fever Chart

A Python script that downloads real NASA GISTEMP temperature data and analyses
how global surface temperatures have changed since 1880.

I built this as part of my application to Earthwave. Temperature anomaly data
like this sits at the heart of a lot of earth observation work — it's often
used alongside satellite-derived indices like NDVI to understand how climate
change is driving changes in vegetation and land cover.

---

## What it does

- Downloads monthly global temperature records directly from NASA GISTEMP
- Calculates how much warmer (or cooler) each month was vs the 1951–1980 baseline
- Fits a linear trend to show the rate of warming per decade
- Flags any month that crosses the +1.0°C Paris Agreement danger threshold
- Breaks down average anomalies by decade and meteorological season
- Produces a 3-panel chart and prints a summary report to the terminal

---

## Output

**Terminal summary**
```
=======================================================
  NASA GISTEMP  |  Global Temperature Summary
=======================================================
  Baseline (1951-1980) mean :  0.000 C
  Last 10 years mean    : +1.015 C
  Warming trend         : +0.083 C per decade
  Months above +1.0 C   : 55 of 1752 (3.1%)
=======================================================

  Warmest 5 months on record:
    Sep 2023  ->  +1.48 C
    Feb 2024  ->  +1.43 C
    Nov 2023  ->  +1.40 C
    Mar 2024  ->  +1.39 C
    Jan 2025  ->  +1.38 C
...
```

**Chart** — saved as `global_temperature_anomaly.png`
- Top panel: every monthly reading, 10-year rolling mean, and trend line
- Middle panel: average anomaly per decade
- Bottom panel: average anomaly by meteorological season (DJF/MAM/JJA/SON)

---

## Requirements

```
pip install requests numpy pandas matplotlib
```

No API key needed — data is fetched from a public GitHub-hosted CSV.

---

## Usage

```bash
python earthwave_submission.py
```

---

## Data source

[NASA GISTEMP](https://data.giss.nasa.gov/gistemp/) — Surface Temperature Analysis.
Anomalies are measured relative to the 1951–1980 global average, which is
NASA's standard baseline. The dataset goes back to 1880 and is updated monthly.
