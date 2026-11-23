"""Estimate movement-specific AADT between Lincoln intersections.

Run this file from the project folder:

    python3 movement_aadt_analysis.py

The script reads every CSV in the ``cleaned`` folder.  It uses only the five
motor-vehicle sections and only complete local dates whose required rows are
all marked ``Valid``.
"""

from itertools import permutations
from pathlib import Path

import pandas as pd


PROJECT_FOLDER = Path(__file__).resolve().parent
CLEANED_FOLDER = PROJECT_FOLDER / "cleaned"

LOCAL_TIME_ZONE = "America/Chicago"

# These five sections make up motor-vehicle traffic.  Bicycle and pedestrian
# rows are not part of the motor-vehicle AADT calculation.
MOTOR_SECTIONS = [
    "Lights",
    "Single-Unit Trucks",
    "Articulated Trucks",
    "Buses",
    "Motorized Vehicles",
]

DIRECTIONS = ["Southbound", "Westbound", "Northbound", "Eastbound"]
TURNS = ["Right", "Thru", "Left", "U-Turn"]

# The 16 motor-vehicle movement columns in the new cleaned files.
MOVEMENT_COLUMNS = [
    f"{direction}_{turn}"
    for direction in DIRECTIONS
    for turn in TURNS
]

# Number of 15-minute observations from the target site used for calibration.
# These match the durations used in the original annual-estimation experiment.
DURATIONS = {
    "15 minutes": 1,
    "1 hour": 4,
    "1 day": 96,
    "2 days": 96 * 2,
    "7 days": 96 * 7,
    "14 days": 96 * 14,
    "30 days": 96 * 30,
}


def location_from_filename(file_path):
    """Change a CSV filename into a readable intersection name."""

    return (
        file_path.name.split("_Binned_", 1)[0]
        .replace("_and_", " & ")
        .replace("_", " ")
    )


def discover_files(folder):
    """Group the cleaned CSV files by intersection."""

    groups = {}

    for file_path in sorted(folder.glob("*_Binned_*.csv")):
        location = location_from_filename(file_path)
        groups.setdefault(location, []).append(file_path)

    if not groups:
        raise FileNotFoundError(
            f"No cleaned CSV files were found in {folder}."
        )

    return groups


def expected_intervals_by_date(year):
    """Return the correct number of 15-minute intervals for each local date.

    Most dates have 96 intervals.  The daylight-saving transition dates have
    92 or 100 intervals, so they must not automatically be treated as bad days.
    """

    timestamps = pd.date_range(
        start=f"{year}-01-01 00:00",
        end=f"{year + 1}-01-01 00:00",
        freq="15min",
        inclusive="left",
        tz=LOCAL_TIME_ZONE,
    )

    dates = pd.Series(timestamps.date)
    return dates.value_counts().sort_index()


def add_movement_measures(interval_movements):
    """Create total, direction, turn, and direction-by-turn measures."""

    measures = pd.DataFrame(index=interval_movements.index)

    measures["Total Motor Vehicles"] = interval_movements[
        MOVEMENT_COLUMNS
    ].sum(axis=1)

    for direction in DIRECTIONS:
        columns = [f"{direction}_{turn}" for turn in TURNS]
        measures[f"{direction} Total"] = interval_movements[columns].sum(
            axis=1
        )

    for turn in TURNS:
        columns = [f"{direction}_{turn}" for direction in DIRECTIONS]
        measures[f"All {turn} Turns"] = interval_movements[columns].sum(
            axis=1
        )

    for direction in DIRECTIONS:
        for turn in TURNS:
            source_column = f"{direction}_{turn}"
            measure_name = f"{direction} {turn}"
            measures[measure_name] = interval_movements[source_column]

    return measures


def measure_group(measure_name):
    """Label each measure for easier filtering in a dashboard."""

    if measure_name == "Total Motor Vehicles":
        return "Overall total"
    if measure_name.endswith(" Total"):
        return "Direction total"
    if measure_name.startswith("All "):
        return "Turn total"
    return "Direction and turn"


def load_location(files):
    """Load one intersection and remove incomplete local dates.

    A date is accepted only when:
    1. every required motor-vehicle row exists;
    2. every required row is marked Valid;
    3. every movement value is numeric;
    4. there are no duplicate Section-Time records.
    """

    parts = [pd.read_csv(file_path) for file_path in sorted(files)]
    data = pd.concat(parts, ignore_index=True)

    missing_columns = [
        column
        for column in ["Time", "Section", "Quality_Flag", *MOVEMENT_COLUMNS]
        if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing_columns)
        )

    data = data.loc[data["Section"].isin(MOTOR_SECTIONS)].copy()

    data["Time"] = pd.to_datetime(
        data["Time"],
        errors="coerce",
        utc=True,
        format="mixed",
    )
    data["Local_Date"] = data["Time"].dt.tz_convert(
        LOCAL_TIME_ZONE
    ).dt.date

    data[MOVEMENT_COLUMNS] = data[MOVEMENT_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )

    bad_dates = set()

    # Missing or unreadable timestamps make their dates unusable.  A missing
    # timestamp cannot be assigned to a date, so also fail loudly if it occurs.
    if data["Time"].isna().any():
        raise ValueError("At least one timestamp could not be read.")

    duplicate_rows = data.duplicated(
        subset=["Time", "Section"],
        keep=False,
    )
    bad_dates.update(data.loc[duplicate_rows, "Local_Date"])

    bad_quality = data["Quality_Flag"].ne("Valid")
    bad_dates.update(data.loc[bad_quality, "Local_Date"])

    bad_values = data[MOVEMENT_COLUMNS].isna().any(axis=1)
    bad_dates.update(data.loc[bad_values, "Local_Date"])

    year_values = pd.Series(data["Local_Date"]).map(lambda value: value.year)
    years = sorted(year_values.unique().tolist())
    if len(years) != 1:
        raise ValueError(f"Expected one local calendar year, found {years}.")

    expected_intervals = expected_intervals_by_date(years[0])
    row_counts = data.groupby("Local_Date").size()

    for local_date, interval_count in expected_intervals.items():
        expected_rows = interval_count * len(MOTOR_SECTIONS)
        if row_counts.get(local_date, 0) != expected_rows:
            bad_dates.add(local_date)

    # At every timestamp, all five motor sections must be present exactly once.
    section_counts = data.groupby("Time")["Section"].nunique()
    incomplete_times = section_counts.loc[
        section_counts.ne(len(MOTOR_SECTIONS))
    ].index
    if len(incomplete_times) > 0:
        incomplete_dates = incomplete_times.tz_convert(
            LOCAL_TIME_ZONE
        ).date
        bad_dates.update(incomplete_dates)

    all_dates = set(expected_intervals.index)
    valid_dates = sorted(all_dates - bad_dates)

    valid_rows = data.loc[data["Local_Date"].isin(valid_dates)].copy()

    # Combine the five motor-vehicle sections at each 15-minute timestamp.
    interval_movements = valid_rows.groupby("Time")[MOVEMENT_COLUMNS].sum(
        min_count=len(MOTOR_SECTIONS)
    )
    interval_measures = add_movement_measures(interval_movements)

    local_dates = pd.to_datetime(
        interval_measures.index.tz_convert(LOCAL_TIME_ZONE).date
    )
    daily_measures = interval_measures.groupby(local_dates).sum()
    daily_measures.index.name = "Date"

    flag_counts = data["Quality_Flag"].value_counts()
    quality = {
        "Calendar_Year": years[0],
        "Total_Dates": len(all_dates),
        "Valid_Dates": len(valid_dates),
        "Excluded_Dates": len(bad_dates),
        "Excluded_Date_List": ", ".join(
            date.isoformat() for date in sorted(bad_dates)
        ),
        "Valid_Rows": int(flag_counts.get("Valid", 0)),
        "Partial_Zero_Rows": int(flag_counts.get("Partial Zero", 0)),
        "All_Zero_Day_Rows": int(flag_counts.get("All Zero Day", 0)),
    }

    return interval_measures, daily_measures, quality


def load_all_locations(folder=CLEANED_FOLDER):
    """Load every intersection in the cleaned folder."""

    grouped_files = discover_files(folder)
    locations = {}
    quality_rows = []

    for location, files in grouped_files.items():
        intervals, daily, quality = load_location(files)
        locations[location] = {
            "intervals": intervals,
            "daily": daily,
        }

        quality["Location"] = location
        quality["CSV_Files"] = len(files)
        quality_rows.append(quality)

    quality_report = pd.DataFrame(quality_rows)
    quality_report = quality_report[
        [
            "Location",
            "CSV_Files",
            "Calendar_Year",
            "Total_Dates",
            "Valid_Dates",
            "Excluded_Dates",
            "Excluded_Date_List",
            "Valid_Rows",
            "Partial_Zero_Rows",
            "All_Zero_Day_Rows",
        ]
    ].sort_values("Location")

    return locations, quality_report


def estimate_one_measure(
    reference,
    target,
    measure,
    duration,
    number_of_points,
):
    """Estimate one target-site measure from one reference site."""

    paired_intervals = pd.concat(
        [
            reference["intervals"][measure].rename("Reference"),
            target["intervals"][measure].rename("Target"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    if len(paired_intervals) < number_of_points:
        return None

    calibration = paired_intervals.iloc[:number_of_points]
    reference_sum = calibration["Reference"].sum()
    target_sum = calibration["Target"].sum()

    if reference_sum <= 0:
        scale_factor = float("nan")
        status = "No reference traffic in calibration period"
    else:
        scale_factor = target_sum / reference_sum
        status = "OK"

    paired_daily = pd.concat(
        [
            reference["daily"][measure].rename("Reference"),
            target["daily"][measure].rename("Actual_Target"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    if paired_daily.empty or pd.isna(scale_factor):
        estimated_aadt = float("nan")
        percent_error = float("nan")
        daily_mae = float("nan")
    else:
        paired_daily["Estimated_Target"] = (
            paired_daily["Reference"] * scale_factor
        )

        actual_aadt = paired_daily["Actual_Target"].mean()
        estimated_aadt = paired_daily["Estimated_Target"].mean()

        if actual_aadt <= 0:
            percent_error = float("nan")
            status = "Actual target AADT is zero"
        else:
            percent_error = (
                abs(estimated_aadt - actual_aadt) / actual_aadt * 100
            )

        daily_mae = (
            paired_daily["Estimated_Target"]
            - paired_daily["Actual_Target"]
        ).abs().mean()

    actual_aadt = paired_daily["Actual_Target"].mean()

    return {
        "Measure_Group": measure_group(measure),
        "Measure": measure,
        "Duration": duration,
        "Calibration_Points": number_of_points,
        "Calibration_Start": calibration.index[0],
        "Calibration_End": calibration.index[-1],
        "Calibration_Reference_Total": reference_sum,
        "Calibration_Target_Total": target_sum,
        "Scale_Factor": scale_factor,
        "Shared_Valid_Dates": len(paired_daily),
        "Actual_AADT": actual_aadt,
        "Estimated_AADT": estimated_aadt,
        "AADT_Percent_Error": percent_error,
        "Daily_MAE": daily_mae,
        "Status": status,
    }


def run_all_estimates(locations):
    """Evaluate every ordered reference-target pair and every measure."""

    rows = []
    location_names = sorted(locations)

    for reference_name, target_name in permutations(location_names, 2):
        reference = locations[reference_name]
        target = locations[target_name]

        for measure in reference["intervals"].columns:
            for duration, number_of_points in DURATIONS.items():
                result = estimate_one_measure(
                    reference,
                    target,
                    measure,
                    duration,
                    number_of_points,
                )

                if result is not None:
                    result["Reference_Location"] = reference_name
                    result["Target_Location"] = target_name
                    rows.append(result)

    results = pd.DataFrame(rows)
    return results[
        [
            "Reference_Location",
            "Target_Location",
            "Measure_Group",
            "Measure",
            "Duration",
            "Calibration_Points",
            "Calibration_Start",
            "Calibration_End",
            "Calibration_Reference_Total",
            "Calibration_Target_Total",
            "Scale_Factor",
            "Shared_Valid_Dates",
            "Actual_AADT",
            "Estimated_AADT",
            "AADT_Percent_Error",
            "Daily_MAE",
            "Status",
        ]
    ]


def main():
    locations, quality_report = load_all_locations()
    results = run_all_estimates(locations)

    quality_file = PROJECT_FOLDER / "movement_data_quality.csv"
    results_file = PROJECT_FOLDER / "movement_aadt_results.csv"

    quality_report.to_csv(quality_file, index=False)
    results.to_csv(results_file, index=False)

    print("\nDATA QUALITY")
    print(
        quality_report[
            ["Location", "Valid_Dates", "Excluded_Dates"]
        ].to_string(index=False)
    )

    example = results.loc[
        (results["Measure"] == "Total Motor Vehicles")
        & (results["Duration"] == "14 days")
    ].copy()

    print("\n14-DAY TOTAL-MOTOR-VEHICLE EXAMPLE")
    print(
        example[
            [
                "Reference_Location",
                "Target_Location",
                "Shared_Valid_Dates",
                "Actual_AADT",
                "Estimated_AADT",
                "AADT_Percent_Error",
            ]
        ].round(2).to_string(index=False)
    )

    print("\nSaved files:")
    print(quality_file.name)
    print(results_file.name)


if __name__ == "__main__":
    main()
