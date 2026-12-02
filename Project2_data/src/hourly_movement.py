"""Hourly turning-movement estimation used by Function 4.

The model follows the method stated in the project report: for each test day,
pool the hourly movement percentages from the previous N valid days, multiply
those percentages by the known total traffic of the test day, and evaluate the
hourly predictions with WAPE.  Only earlier dates are used, so the calculation
does not leak future information.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import CLEANED_DATA_DIR, LOCAL_TIME_ZONE
from data_loader import load_all_locations


DIRECTIONS = ("Southbound", "Westbound", "Northbound", "Eastbound")
TURNS = ("Right", "Thru", "Left")
MOVEMENTS = tuple(
    f"{direction} {turn}" for direction in DIRECTIONS for turn in TURNS
)


@dataclass(frozen=True)
class HourlyMovementResults:
    overall: pd.DataFrame
    by_movement: pd.DataFrame
    quality: pd.DataFrame


def _site_arrays(site: dict[str, pd.DataFrame]) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Create date × hour × movement arrays for normal 24-hour local days."""

    intervals = site["intervals"].copy().sort_index()
    missing = [column for column in ["Total Motor Vehicles", *MOVEMENTS] if column not in intervals]
    if missing:
        raise ValueError(f"Hourly analysis is missing measures: {', '.join(missing)}")

    local_index = intervals.index.tz_convert(LOCAL_TIME_ZONE)
    working = intervals[["Total Motor Vehicles", *MOVEMENTS]].copy()
    working["Local_Date"] = pd.to_datetime(local_index.date)
    working["Local_Hour"] = local_index.hour

    # A pooled 24-hour profile needs exactly 96 quarter-hour records.  The two
    # daylight-saving transition dates are valid daily counts, but they have 23
    # or 25 elapsed hours and are therefore omitted from this hourly comparison.
    quarter_hours = working.groupby("Local_Date").size()
    valid_dates = quarter_hours.loc[quarter_hours.eq(96)].index.sort_values()
    working = working.loc[working["Local_Date"].isin(valid_dates)].copy()

    hourly = (
        working.groupby(["Local_Date", "Local_Hour"])[list(MOVEMENTS)]
        .sum()
        .reindex(pd.MultiIndex.from_product([valid_dates, range(24)], names=["Local_Date", "Local_Hour"]))
    )
    if hourly.isna().any().any():
        raise ValueError("At least one retained date does not have all 24 local hours.")

    hourly_array = hourly.to_numpy(dtype=float).reshape(len(valid_dates), 24, len(MOVEMENTS))
    daily_total = (
        working.groupby("Local_Date")["Total Motor Vehicles"]
        .sum()
        .reindex(valid_dates)
        .to_numpy(dtype=float)
    )
    return hourly_array, daily_total, pd.DatetimeIndex(valid_dates)


def analyze_site(
    location: str,
    site: dict[str, pd.DataFrame],
    max_days: int = 90,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Calculate overall and movement-level WAPE for one intersection."""

    hourly, daily_total, dates = _site_arrays(site)
    number_of_days = len(dates)
    last_window = min(max_days, number_of_days - 1)
    if last_window < 1:
        raise ValueError(f"{location} does not have enough 24-hour valid dates.")

    cumulative_hourly = np.concatenate(
        [np.zeros((1, 24, len(MOVEMENTS))), np.cumsum(hourly, axis=0)], axis=0
    )
    cumulative_daily = np.concatenate([[0.0], np.cumsum(daily_total)])

    overall_rows: list[dict] = []
    movement_rows: list[dict] = []

    for calibration_days in range(1, last_window + 1):
        total_absolute_error = 0.0
        total_actual = 0.0
        total_observations = 0
        movement_absolute_error = np.zeros(len(MOVEMENTS), dtype=float)
        movement_actual = np.zeros(len(MOVEMENTS), dtype=float)
        movement_observations = np.zeros(len(MOVEMENTS), dtype=int)
        test_days = 0

        for test_position in range(calibration_days, number_of_days):
            pooled_hourly = (
                cumulative_hourly[test_position]
                - cumulative_hourly[test_position - calibration_days]
            )
            pooled_daily = (
                cumulative_daily[test_position]
                - cumulative_daily[test_position - calibration_days]
            )
            if pooled_daily <= 0 or daily_total[test_position] <= 0:
                continue

            percentages = pooled_hourly / pooled_daily
            predicted = percentages * daily_total[test_position]
            actual = hourly[test_position]
            absolute_error = np.abs(predicted - actual)

            total_absolute_error += float(absolute_error.sum())
            total_actual += float(actual.sum())
            total_observations += int(actual.size)
            movement_absolute_error += absolute_error.sum(axis=0)
            movement_actual += actual.sum(axis=0)
            movement_observations += actual.shape[0]
            test_days += 1

        overall_wape = (
            100.0 * total_absolute_error / total_actual if total_actual > 0 else np.nan
        )
        overall_rows.append(
            {
                "Intersection": location,
                "Calibration_Days": calibration_days,
                "WAPE": overall_wape,
                "MAE_Vehicles": (
                    total_absolute_error / total_observations
                    if total_observations > 0
                    else np.nan
                ),
                "Test_Days": test_days,
                "Hourly_Movement_Observations": total_observations,
            }
        )

        for movement_index, movement in enumerate(MOVEMENTS):
            actual_volume = movement_actual[movement_index]
            movement_rows.append(
                {
                    "Intersection": location,
                    "Calibration_Days": calibration_days,
                    "Movement": movement,
                    "WAPE": (
                        100.0 * movement_absolute_error[movement_index] / actual_volume
                        if actual_volume > 0
                        else np.nan
                    ),
                    "MAE_Vehicles": (
                        movement_absolute_error[movement_index]
                        / movement_observations[movement_index]
                        if movement_observations[movement_index] > 0
                        else np.nan
                    ),
                    "Actual_Volume": actual_volume,
                    "Test_Days": test_days,
                }
            )

    quality = {
        "Intersection": location,
        "Hourly_Profile_Dates": number_of_days,
        "First_Date": dates.min().date().isoformat(),
        "Last_Date": dates.max().date().isoformat(),
        "DST_Dates_Excluded": int(len(site["daily"]) - number_of_days),
        "Movements": len(MOVEMENTS),
    }
    return pd.DataFrame(overall_rows), pd.DataFrame(movement_rows), quality


def build_hourly_movement_results(
    cleaned_data_dir: Path = CLEANED_DATA_DIR,
    max_days: int = 90,
) -> HourlyMovementResults:
    """Run Function 4 for every cleaned intersection."""

    locations, _ = load_all_locations(cleaned_data_dir)
    overall_parts: list[pd.DataFrame] = []
    movement_parts: list[pd.DataFrame] = []
    quality_rows: list[dict] = []

    for location, site in sorted(locations.items()):
        overall, by_movement, quality = analyze_site(location, site, max_days=max_days)
        overall_parts.append(overall)
        movement_parts.append(by_movement)
        quality_rows.append(quality)

    if not overall_parts:
        raise RuntimeError("No hourly movement results were produced.")
    return HourlyMovementResults(
        overall=pd.concat(overall_parts, ignore_index=True),
        by_movement=pd.concat(movement_parts, ignore_index=True),
        quality=pd.DataFrame(quality_rows),
    )

