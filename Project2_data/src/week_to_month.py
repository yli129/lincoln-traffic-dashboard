"""Week-to-month traffic estimation used by Function 3.

This module contains calculation code only.  It intentionally has no
``tkinter`` file chooser and no ``matplotlib.pyplot.show`` call, so it can be
imported safely by Streamlit and by command-line analysis scripts.

Only files in ``Project2_data/cleaned_data`` are read.  The calculation uses
the ``Lights`` vehicle section and only records whose ``Quality_Flag`` is
``Valid``.  A local date is retained only when all expected 15-minute records
are present; daylight-saving-time days are checked with their correct number
of intervals.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


LOCAL_TIME_ZONE = "America/Chicago"
DIRECTIONS = ("Southbound", "Westbound", "Northbound", "Eastbound")
MOVEMENTS = ("Right", "Thru", "Left", "U-Turn")
MEASURES = ("Total", "Right", "Thru", "Left", "U-Turn")
MOVEMENT_COLUMNS = tuple(
    f"{direction}_{movement}"
    for direction in DIRECTIONS
    for movement in MOVEMENTS
)
WEEK_BLOCKS = (
    (1, 7, "Week 1 (days 1-7)"),
    (8, 14, "Week 2 (days 8-14)"),
    (15, 21, "Week 3 (days 15-21)"),
    (22, 28, "Week 4 (days 22-28)"),
)


@dataclass(frozen=True)
class WeekToMonthResults:
    """All tables required by the dashboard page."""

    detail: pd.DataFrame
    summary: pd.DataFrame
    quality: pd.DataFrame
    daily: pd.DataFrame


def location_from_filename(file_path: Path) -> str:
    """Convert a cleaned CSV filename to the dashboard's site label."""

    prefix = file_path.name.split("_Binned_", 1)[0]
    return prefix.replace("_and_", " & ").replace("_", " ")


def discover_cleaned_files(cleaned_data_dir: Path) -> dict[str, list[Path]]:
    """Group all cleaned CSV files by intersection."""

    files = sorted(cleaned_data_dir.glob("*_Binned_*.csv"))
    if not files:
        files = sorted(cleaned_data_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No cleaned CSV files were found in {cleaned_data_dir}."
        )

    grouped: dict[str, list[Path]] = {}
    for file_path in files:
        grouped.setdefault(location_from_filename(file_path), []).append(file_path)
    return grouped


def _expected_intervals(year: int) -> pd.Series:
    """Expected 15-minute record count for every local date in one year."""

    timestamps = pd.date_range(
        start=f"{year}-01-01 00:00",
        end=f"{year + 1}-01-01 00:00",
        freq="15min",
        inclusive="left",
        tz=LOCAL_TIME_ZONE,
    )
    return pd.Series(timestamps.date).value_counts().sort_index()


def _read_required_columns(file_path: Path) -> pd.DataFrame:
    required = ["Time", "Section", "Quality_Flag", *MOVEMENT_COLUMNS]
    header = pd.read_csv(file_path, nrows=0)
    missing = [column for column in required if column not in header.columns]
    if missing:
        raise ValueError(
            f"{file_path.name} is missing required columns: {', '.join(missing)}"
        )
    return pd.read_csv(file_path, usecols=required)


def load_location(files: list[Path]) -> tuple[pd.DataFrame, dict]:
    """Return complete valid daily Lights-section totals for one site."""

    raw = pd.concat(
        [_read_required_columns(file_path) for file_path in sorted(files)],
        ignore_index=True,
    )
    lights = raw.loc[raw["Section"].astype("string").str.strip().eq("Lights")].copy()
    if lights.empty:
        raise ValueError("No rows with Section == 'Lights' were found.")

    lights["Quality_Flag"] = lights["Quality_Flag"].astype("string").str.strip()
    lights["Time"] = pd.to_datetime(
        lights["Time"], errors="coerce", utc=True, format="mixed"
    )
    if lights["Time"].isna().any():
        raise ValueError("At least one Lights timestamp could not be parsed.")

    lights["Local_Date"] = (
        lights["Time"].dt.tz_convert(LOCAL_TIME_ZONE).dt.date
    )
    lights[list(MOVEMENT_COLUMNS)] = lights[list(MOVEMENT_COLUMNS)].apply(
        pd.to_numeric, errors="coerce"
    )

    years = sorted({day.year for day in lights["Local_Date"]})
    if len(years) != 1:
        raise ValueError(f"Expected one local calendar year, found {years}.")

    bad_dates: set = set()
    bad_dates.update(
        lights.loc[lights["Quality_Flag"].ne("Valid"), "Local_Date"].tolist()
    )
    bad_dates.update(
        lights.loc[
            lights[list(MOVEMENT_COLUMNS)].isna().any(axis=1), "Local_Date"
        ].tolist()
    )
    duplicates = lights.duplicated(subset=["Time"], keep=False)
    bad_dates.update(lights.loc[duplicates, "Local_Date"].tolist())

    valid_rows = lights.loc[
        lights["Quality_Flag"].eq("Valid")
        & lights[list(MOVEMENT_COLUMNS)].notna().all(axis=1)
    ].copy()

    expected = _expected_intervals(years[0])
    observed = valid_rows.groupby("Local_Date")["Time"].nunique()
    observed_dates = set(lights["Local_Date"])
    for local_date in observed_dates:
        if observed.get(local_date, 0) != int(expected.get(local_date, 0)):
            bad_dates.add(local_date)

    valid_rows = valid_rows.loc[~valid_rows["Local_Date"].isin(bad_dates)].copy()
    if valid_rows.empty:
        raise ValueError("No complete valid Lights dates remain after validation.")

    for movement in MOVEMENTS:
        columns = [f"{direction}_{movement}" for direction in DIRECTIONS]
        valid_rows[movement] = valid_rows[columns].sum(axis=1)
    valid_rows["Total"] = valid_rows[list(MOVEMENTS)].sum(axis=1)

    daily = (
        valid_rows.groupby("Local_Date")[list(MEASURES)]
        .sum()
        .sort_index()
    )
    daily.index = pd.to_datetime(daily.index)
    daily.index.name = "Date"

    quality = {
        "Calendar_Year": years[0],
        "CSV_Files": len(files),
        "Lights_Rows": len(lights),
        "Valid_Lights_Rows_Used": len(valid_rows),
        "Valid_Dates": len(daily),
        "Excluded_Dates": len(bad_dates),
        "Excluded_Date_List": ", ".join(
            day.isoformat() for day in sorted(bad_dates)
        ),
    }
    return daily, quality


def analyze_location(location: str, daily: pd.DataFrame) -> pd.DataFrame:
    """Compare the four fixed seven-day blocks with every complete month."""

    rows: list[dict] = []
    dates_present = set(daily.index.date)

    year_months = sorted({(stamp.year, stamp.month) for stamp in daily.index})
    for year, month in year_months:
        number_of_days = calendar.monthrange(year, month)[1]
        month_dates = [
            pd.Timestamp(year=year, month=month, day=day)
            for day in range(1, number_of_days + 1)
        ]
        if not all(stamp.date() in dates_present for stamp in month_dates):
            continue

        actual_month = daily.loc[month_dates, list(MEASURES)].sum()
        for start_day, end_day, week_label in WEEK_BLOCKS:
            sample_dates = [
                pd.Timestamp(year=year, month=month, day=day)
                for day in range(start_day, end_day + 1)
            ]
            sample_week = daily.loc[sample_dates, list(MEASURES)].sum()
            estimate = sample_week * 4.0

            for measure in MEASURES:
                actual = float(actual_month[measure])
                estimated = float(estimate[measure])
                error = estimated - actual
                percent_error = (
                    error / actual * 100.0 if actual > 0 else np.nan
                )
                rows.append(
                    {
                        "Intersection": location,
                        "Month": f"{year:04d}-{month:02d}",
                        "Sample_Week": week_label,
                        "Start_Day": start_day,
                        "End_Day": end_day,
                        "Measure": measure,
                        "Sample_Count": float(sample_week[measure]),
                        "Estimated_Month": estimated,
                        "Actual_Month": actual,
                        "Error_Vehicles": error,
                        "Percent_Error": percent_error,
                        "Absolute_Percent_Error": abs(percent_error),
                    }
                )
    return pd.DataFrame(rows)


def build_week_to_month_results(cleaned_data_dir: Path) -> WeekToMonthResults:
    """Load every site and return dashboard-ready detail and summaries."""

    detail_parts: list[pd.DataFrame] = []
    quality_rows: list[dict] = []
    daily_parts: list[pd.DataFrame] = []

    for location, files in discover_cleaned_files(cleaned_data_dir).items():
        daily, quality = load_location(files)
        quality["Intersection"] = location
        quality_rows.append(quality)

        location_detail = analyze_location(location, daily)
        if not location_detail.empty:
            detail_parts.append(location_detail)

        daily_long = (
            daily.reset_index()
            .melt(id_vars="Date", var_name="Measure", value_name="Daily_Volume")
        )
        daily_long.insert(0, "Intersection", location)
        daily_parts.append(daily_long)

    if not detail_parts:
        raise RuntimeError(
            "No complete calendar month is available after applying the valid-data rules."
        )

    detail = pd.concat(detail_parts, ignore_index=True)
    summary = (
        detail.groupby(
            ["Intersection", "Measure", "Sample_Week", "Start_Day", "End_Day"],
            as_index=False,
        )
        .agg(
            Months_Analyzed=("Month", "nunique"),
            Mean_Error_Vehicles=("Error_Vehicles", "mean"),
            Mean_Percent_Error=("Percent_Error", "mean"),
            MAPE=("Absolute_Percent_Error", "mean"),
        )
        .sort_values(["Intersection", "Measure", "Start_Day"])
    )
    quality = pd.DataFrame(quality_rows).sort_values("Intersection")
    daily = pd.concat(daily_parts, ignore_index=True)
    return WeekToMonthResults(detail, summary, quality, daily)

