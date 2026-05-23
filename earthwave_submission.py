# =============================================================================
# Earth Fever Chart - Global Surface Temperature Anomaly Analyser
# =============================================================================
# This script downloads real NASA GISTEMP temperature data and analyses how
# much warmer (or cooler) each month has been compared to the 1951-1980
# average. It identifies the hottest months on record, calculates the warming
# trend over time, and produces a chart showing how temperatures have changed
# since 1880. Temperature anomaly data like this is widely used alongside
# satellite-derived vegetation indices (e.g. NDVI) in earth observation
# workflows to understand how climate change is affecting land cover.
# =============================================================================

import requests
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Where the data lives - NASA GISTEMP hosted on GitHub, free and no API key
URL = "https://raw.githubusercontent.com/datasets/global-temp/master/data/monthly.csv"

# NASA defines anomalies relative to the 1951-1980 average, so this period
# should have a mean close to zero - useful as a sanity check later
BASELINE_START = 1951
BASELINE_END   = 1980

# Short month name lookup used in the printed summary
MONTH_NAMES = {1:"Jan", 2:"Feb", 3:"Mar", 4:"Apr", 5:"May", 6:"Jun",
               7:"Jul", 8:"Aug", 9:"Sep", 10:"Oct", 11:"Nov", 12:"Dec"}


def load_data(url):
    # Download the CSV file into memory without saving it to disk
    print("Downloading NASA GISTEMP data...")
    r = requests.get(url, timeout=15)
    r.raise_for_status()  # will throw an error if the download failed

    df = pd.read_csv(io.StringIO(r.text))

    # The file has two datasets inside it (GCAG and GISTEMP)
    # We only want the NASA GISTEMP source
    df = df[df["Source"] == "GISTEMP"].copy()

    # The Year column is a string like "1980-06" so we split it into
    # separate year and month columns we can actually do maths with
    df[["year", "month"]] = df["Year"].str.split("-", expand=True).astype(int)
    df = df.rename(columns={"Mean": "anomaly_c"})
    df = df.drop(columns=["Source", "Year"])

    # Remove any rows with missing values and sort chronologically
    df = df.dropna(subset=["anomaly_c"])
    df = df.sort_values(["year", "month"]).reset_index(drop=True)

    print(f"Got {len(df)} monthly records from {df.year.min()} to {df.year.max()}\n")
    return df


def add_features(df):
    # A 10-year rolling average smooths out short-term spikes (like El Nino)
    # so the underlying long-term warming trend is easier to see
    df["rolling_mean"] = (
        df["anomaly_c"]
        .rolling(window=120, center=True, min_periods=6)
        .mean()
    )

    # Decade label for grouping - e.g. 1983 becomes "1980s"
    # Integer division trick: 1983 // 10 = 198, then 198 * 10 = 1980
    df["decade"] = (df["year"] // 10 * 10).astype(str) + "s"

    # Meteorological seasons used as standard groupings in climate science
    # DJF = Dec/Jan/Feb (Winter), MAM = Mar/Apr/May (Spring), etc.
    def get_season(m):
        if m in [12, 1, 2]:
            return "DJF"
        elif m in [3, 4, 5]:
            return "MAM"
        elif m in [6, 7, 8]:
            return "JJA"
        else:
            return "SON"

    df["season"] = df["month"].apply(get_season)

    return df


def compute_stats(df):
    # Work with annual means for the trend line rather than monthly data
    # so each year has equal weight regardless of missing months
    annual = df.groupby("year")["anomaly_c"].mean().reset_index()

    # polyfit returns the slope and intercept of the best-fit straight line
    # slope * 10 gives us the warming rate in degrees per decade
    slope, intercept = np.polyfit(annual["year"], annual["anomaly_c"], 1)

    # Average anomaly during NASA's reference period - should be ~0.0
    baseline_mean = df[
        df["year"].between(BASELINE_START, BASELINE_END)
    ]["anomaly_c"].mean()

    # Average anomaly over the most recent 10 years
    recent_mean = df[df["year"] >= df["year"].max() - 9]["anomaly_c"].mean()

    # Average anomaly grouped by decade and by meteorological season
    decade_avg = df.groupby("decade")["anomaly_c"].mean().reset_index()
    season_avg = (
        df.groupby("season")["anomaly_c"]
        .mean()
        .reindex(["DJF", "MAM", "JJA", "SON"])
    )

    return {
        "annual":        annual,
        "slope":         slope,
        "intercept":     intercept,
        "baseline_mean": baseline_mean,
        "recent_mean":   recent_mean,
        "decade_avg":    decade_avg,
        "season_avg":    season_avg,
    }


def print_summary(df, stats):
    # Count months that have crossed the +1.0 C Paris Agreement danger level
    alert_count = (df["anomaly_c"] >= 1.0).sum()
    pct = alert_count / len(df) * 100

    print("=" * 55)
    print("  NASA GISTEMP  |  Global Temperature Summary")
    print("=" * 55)
    print(f"  Baseline ({BASELINE_START}-{BASELINE_END}) mean : "
          f"{stats['baseline_mean']:+.3f} C")
    print(f"  Last 10 years mean    : {stats['recent_mean']:+.3f} C")
    print(f"  Warming trend         : {stats['slope']*10:+.3f} C per decade")
    print(f"  Months above +1.0 C   : {alert_count} of {len(df)} ({pct:.1f}%)")
    print("=" * 55)

    # nlargest and nsmallest return rows sorted by the given column
    print("\n  Warmest 5 months on record:")
    for _, row in df.nlargest(5, "anomaly_c").iterrows():
        print(f"    {MONTH_NAMES[row.month]} {row.year}  ->  +{row.anomaly_c:.2f} C")

    print("\n  Coldest 3 months on record:")
    for _, row in df.nsmallest(3, "anomaly_c").iterrows():
        print(f"    {MONTH_NAMES[row.month]} {row.year}  ->   {row.anomaly_c:.2f} C")

    print("\n  Mean anomaly by season:")
    season_labels = {"DJF": "Winter (DJF)", "MAM": "Spring (MAM)",
                     "JJA": "Summer (JJA)", "SON": "Autumn (SON)"}
    for season, val in stats["season_avg"].items():
        # ASCII bar gives a quick visual sense of the size of each value
        bar = "▓" * int(abs(val) * 25)
        print(f"    {season_labels[season]:<18} {val:+.3f} C  {bar}")

    print("=" * 55 + "\n")


def make_chart(df, stats):
    annual    = stats["annual"]
    slope     = stats["slope"]
    intercept = stats["intercept"]
    decade    = stats["decade_avg"]
    season    = stats["season_avg"]

    # Three stacked panels - main time series on top, summaries below
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(13, 10),
        gridspec_kw={"height_ratios": [4, 1.5, 1.5]}
    )

    # Dark background makes the coloured lines stand out more clearly
    bg = "#0f1117"
    fig.patch.set_facecolor(bg)
    for ax in [ax1, ax2, ax3]:
        ax.set_facecolor(bg)
        ax.tick_params(colors="#aaaaaa", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2a2a")

    # Convert year + month into a decimal year for the x axis
    # e.g. June 1980 = 1980 + (6-1)/12 = 1980.42
    x = df["year"] + (df["month"] - 1) / 12

    # Top panel: every monthly reading as a faint dot, rolling mean as a line
    ax1.scatter(x, df["anomaly_c"], s=1.2, alpha=0.3, color="#4fc3f7", label="Monthly anomaly")
    ax1.plot(x, df["rolling_mean"], color="#ff7043", linewidth=2, label="10-yr rolling mean")

    # Trend line stretches from first to last year
    x_ends = np.array([df["year"].min(), df["year"].max()])
    ax1.plot(x_ends, slope * x_ends + intercept, color="#ffca28", linewidth=1.2,
             linestyle="--", label=f"Trend  ({slope*10:+.3f} C/decade)")

    # Zero line = the baseline average, red dotted = Paris Agreement level
    ax1.axhline(0, color="#444444", linewidth=0.8, linestyle=":")
    ax1.axhline(1.0, color="#ef5350", linewidth=0.9, linestyle=":", label="+1.0 C threshold")

    # Label the 5 hottest months with an arrow pointing to each dot
    for _, row in df.nlargest(5, "anomaly_c").iterrows():
        xpos  = row["year"] + (row["month"] - 1) / 12
        label = f"{MONTH_NAMES[row.month]} {row.year}\n+{row.anomaly_c:.2f}C"
        ax1.annotate(label, xy=(xpos, row["anomaly_c"]),
                     xytext=(xpos - 14, row["anomaly_c"] + 0.09),
                     fontsize=6.5, color="#ffca28",
                     arrowprops=dict(arrowstyle="-", color="#ffca28", lw=0.6))

    ax1.set_title("Global Surface Temperature Anomaly  |  NASA GISTEMP",
                  color="white", fontsize=12, pad=10)
    ax1.set_ylabel("Anomaly (C)", color="#aaaaaa", fontsize=9)
    ax1.legend(fontsize=8, facecolor="#1a1d27", edgecolor="#333333",
               labelcolor="#cccccc", loc="upper left")
    ax1.grid(True, color="#1e1e1e", linewidth=0.5)
    ax1.tick_params(labelbottom=False)

    # Middle panel: blue bars = cooler than baseline, orange = warmer
    d_colours = ["#4fc3f7" if v < 0 else "#ff7043" for v in decade["anomaly_c"]]
    bars = ax2.bar(decade["decade"], decade["anomaly_c"],
                   color=d_colours, edgecolor=bg, linewidth=0.5)
    ax2.axhline(0, color="#444444", linewidth=0.8, linestyle=":")
    ax2.set_ylabel("Decade avg (C)", color="#aaaaaa", fontsize=8)
    ax2.tick_params(axis="x", rotation=40)
    for bar, val in zip(bars, decade["anomaly_c"]):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 val + (0.01 if val >= 0 else -0.05),
                 f"{val:+.2f}", ha="center", fontsize=6.5, color="#cccccc")

    # Bottom panel: which meteorological season warms fastest
    s_colours = ["#4fc3f7" if v < 0 else "#ff7043" for v in season.values]
    bars2 = ax3.bar(season.index, season.values,
                    color=s_colours, edgecolor=bg, linewidth=0.5, width=0.5)
    ax3.axhline(0, color="#444444", linewidth=0.8, linestyle=":")
    ax3.set_ylabel("Season avg (C)", color="#aaaaaa", fontsize=8)
    ax3.set_xlabel("Meteorological season", color="#aaaaaa", fontsize=8)
    for bar, val in zip(bars2, season.values):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 val + (0.005 if val >= 0 else -0.03),
                 f"{val:+.3f}", ha="center", fontsize=7, color="#cccccc")

    plt.tight_layout(h_pad=0.6)
    plt.savefig("global_temperature_anomaly.png", dpi=150,
                bbox_inches="tight", facecolor=fig.get_facecolor())
    print("Chart saved as global_temperature_anomaly.png")


def main():
    df    = load_data(URL)
    df    = add_features(df)
    stats = compute_stats(df)
    make_chart(df, stats)
    print_summary(df, stats)


if __name__ == "__main__":
    main()
