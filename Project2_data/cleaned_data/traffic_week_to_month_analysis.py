"""
WEEK-TO-MONTH TRAFFIC ESTIMATION
Reads the two traffic CSV files, uses only the Lights section, and compares
four 7-day samples (days 1-7, 8-14, 15-21, 22-28) with each complete month's
actual traffic total.

Requirements: pandas and matplotlib
Run in IDLE. A file-selection window will appear; select the CSV file(s).
"""

import os
import calendar
from datetime import datetime, date, time, timedelta, timezone
from zoneinfo import ZoneInfo
import tkinter as tk
from tkinter import filedialog, messagebox

import pandas as pd
import matplotlib.pyplot as plt


# Lincoln, Nebraska uses this time zone. This also handles the 23-hour
# daylight-saving-time day (which correctly has 92 quarter-hour bins).
LOCAL_TIME_ZONE = ZoneInfo("America/Chicago")

DIRECTIONS = ("Southbound", "Westbound", "Northbound", "Eastbound")
MOVEMENTS = ("Right", "Thru", "Left", "U-Turn")
MEASURES = ("Total", "Right", "Thru", "Left", "U-Turn")

WEEK_BLOCKS = (
    (1, 7, "Week 1 (days 1-7)"),
    (8, 14, "Week 2 (days 8-14)"),
    (15, 21, "Week 3 (days 15-21)"),
    (22, 28, "Week 4 (days 22-28)"),
)


def intersection_name(path):
    """Create a readable intersection label from the selected filename."""
    name = os.path.basename(path).lower()
    if "40th" in name:
        return "40th Street & Normal Boulevard"
    if "south_street" in name:
        return "South Street & Normal Boulevard"
    return os.path.splitext(os.path.basename(path))[0]


def expected_quarter_hour_keys(day):
    """
    Return all expected local quarter-hour timestamps for one calendar day.
    Each key includes the UTC offset, so repeated DST times are distinguishable.
    """
    start_local = datetime.combine(day, time.min, tzinfo=LOCAL_TIME_ZONE)
    end_local = datetime.combine(day + timedelta(days=1), time.min,
                                 tzinfo=LOCAL_TIME_ZONE)

    current_utc = start_local.astimezone(timezone.utc)
    end_utc = end_local.astimezone(timezone.utc)
    expected = set()

    while current_utc < end_utc:
        local_time = current_utc.astimezone(LOCAL_TIME_ZONE)
        expected.add((
            local_time.strftime("%Y-%m-%d %H:%M:%S"),
            local_time.strftime("%z")
        ))
        current_utc += timedelta(minutes=15)

    return expected


def load_intersection_file(path):
    """Read and validate one of the uploaded traffic CSV files."""
    df = pd.read_csv(path, dtype={"Time": "string", "Section": "string"})

    required = {"Time", "Section", "Quality_Flag"}
    for direction in DIRECTIONS:
        for movement in MOVEMENTS:
            required.add(f"{direction}_{movement}")

    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(
            f"{os.path.basename(path)} is missing required columns:\n"
            + ", ".join(missing)
        )

    # Each timestamp appears in several classification sections.
    # The Lights section is the appropriate source for turning-movement counts.
    lights = df.loc[df["Section"].eq("Lights")].copy()
    if lights.empty:
        raise ValueError(f"No 'Lights' rows were found in {os.path.basename(path)}.")

    # Exclude flagged rows rather than silently treating them as valid.
    valid = lights.loc[lights["Quality_Flag"].eq("Valid")].copy()
    if valid.empty:
        raise ValueError(f"No rows marked 'Valid' were found in {os.path.basename(path)}.")

    valid["Time"] = valid["Time"].astype(str)
    parsed_times = []
    for value in valid["Time"]:
        try:
            parsed_times.append(datetime.strptime(value, "%Y-%m-%d %H:%M:%S %z"))
        except ValueError as exc:
            raise ValueError(
                f"Could not understand timestamp {value!r} in "
                f"{os.path.basename(path)}."
            ) from exc

    # Duplicate timestamp rows can cause double-counting.
    if valid["Time"].duplicated().any():
        duplicates = valid.loc[valid["Time"].duplicated(), "Time"].head().tolist()
        raise ValueError(
            f"Duplicate timestamps were found in {os.path.basename(path)}: "
            + ", ".join(duplicates)
        )

    numeric_columns = []
    for direction in DIRECTIONS:
        for movement in MOVEMENTS:
            col = f"{direction}_{movement}"
            valid[col] = pd.to_numeric(valid[col], errors="coerce")
            if valid[col].isna().any():
                raise ValueError(
                    f"Non-numeric or blank traffic counts were found in column "
                    f"{col!r} of {os.path.basename(path)}."
                )
            numeric_columns.append(col)

    # Sum the four approaches for each movement.
    for movement in MOVEMENTS:
        cols = [f"{direction}_{movement}" for direction in DIRECTIONS]
        valid[movement] = valid[cols].sum(axis=1)

    valid["Total"] = valid[list(MOVEMENTS)].sum(axis=1)

    # Preserve the calendar date and local timestamp exactly as recorded.
    valid["Date"] = [item.date() for item in parsed_times]
    valid["_time_key"] = [
        (item.strftime("%Y-%m-%d %H:%M:%S"), item.strftime("%z"))
        for item in parsed_times
    ]

    # Verify every date's 15-minute observations. The spring DST day has
    # 92 intervals rather than 96; the expected set accounts for that.
    actual_by_day = {}
    for day, key in zip(valid["Date"], valid["_time_key"]):
        actual_by_day.setdefault(day, set()).add(key)

    incomplete_days = []
    for day, actual_keys in actual_by_day.items():
        expected_keys = expected_quarter_hour_keys(day)
        if actual_keys != expected_keys:
            missing_count = len(expected_keys - actual_keys)
            extra_count = len(actual_keys - expected_keys)
            incomplete_days.append(
                f"{day}: missing {missing_count}, unexpected {extra_count}"
            )

    # Daily traffic totals across the entire day.
    daily = (
        valid.groupby("Date")[list(MEASURES)]
        .sum()
        .sort_index()
    )

    return daily, incomplete_days, len(valid), len(lights)


def analyze_months(intersection, daily, incomplete_days):
    """Compare each of four seven-day samples with each complete month."""
    records = []
    complete_months = []

    if daily.empty:
        return pd.DataFrame(), complete_months

    first_day = min(daily.index)
    last_day = max(daily.index)

    for year_month in sorted({(d.year, d.month) for d in daily.index}):
        year, month = year_month
        number_of_days = calendar.monthrange(year, month)[1]
        month_dates = [date(year, month, day) for day in range(1, number_of_days + 1)]

        # A month is complete only if all calendar dates exist and every
        # day's quarter-hour timestamps are complete.
        dates_present = set(daily.index)
        if not all(day in dates_present for day in month_dates):
            continue
        if any(
            line.startswith(f"{year:04d}-{month:02d}-")
            for line in incomplete_days
        ):
            continue

        complete_months.append(f"{year:04d}-{month:02d}")
        actual_month = daily.loc[month_dates, list(MEASURES)].sum()

        for start_day, end_day, week_label in WEEK_BLOCKS:
            sample_dates = [
                date(year, month, day)
                for day in range(start_day, end_day + 1)
            ]
            sample_week = daily.loc[sample_dates, list(MEASURES)].sum()
            estimate = sample_week * 4

            for measure in MEASURES:
                actual = float(actual_month[measure])
                estimated = float(estimate[measure])
                error = estimated - actual
                percent_error = (error / actual * 100) if actual else float("nan")

                records.append({
                    "Intersection": intersection,
                    "Month": f"{year:04d}-{month:02d}",
                    "Sample week": week_label,
                    "Measure": measure,
                    "Sample count": float(sample_week[measure]),
                    "Estimated month": estimated,
                    "Actual month": actual,
                    "Error (vehicles)": error,
                    "Percent error (%)": percent_error,
                    "Absolute percent error (%)": abs(percent_error),
                })

    return pd.DataFrame(records), complete_months


def main():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    selected_files = filedialog.askopenfilenames(
        title="Select your traffic CSV file(s)",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    root.destroy()

    if not selected_files:
        print("No files were selected. The program has stopped.")
        return

    all_results = []
    file_notes = []

    for path in selected_files:
        print("\n" + "=" * 78)
        print("Reading:", os.path.basename(path))
        try:
            daily, incomplete_days, valid_rows, lights_rows = load_intersection_file(path)
            label = intersection_name(path)
            results, complete_months = analyze_months(label, daily, incomplete_days)

            print("Intersection:", label)
            print("Valid Lights rows:", f"{valid_rows:,}", "of", f"{lights_rows:,}")
            print("Date range:", min(daily.index), "through", max(daily.index))
            print("Complete calendar months:", ", ".join(complete_months) if complete_months else "None")

            if incomplete_days:
                print("Dates with incomplete 15-minute coverage:")
                for item in incomplete_days[:15]:
                    print("  -", item)
                if len(incomplete_days) > 15:
                    print(f"  ... and {len(incomplete_days) - 15} more")

            if results.empty:
                print("No complete months were available for this intersection.")
            else:
                all_results.append(results)

            file_notes.append((label, complete_months))

        except Exception as exc:
            messagebox.showerror(
                "Could not analyze file",
                f"{os.path.basename(path)}\n\n{exc}"
            )
            print("ERROR:", exc)

    if not all_results:
        print("\nNo results were produced. Check the file-selection and validation messages.")
        return

    detail = pd.concat(all_results, ignore_index=True)

    summary = (
        detail.groupby(["Intersection", "Measure", "Sample week"], as_index=False)
        .agg(
            Months_analyzed=("Month", "nunique"),
            Average_error_vehicles=("Error (vehicles)", "mean"),
            Average_percent_error=("Percent error (%)", "mean"),
            MAPE=("Absolute percent error (%)", "mean"),
        )
    )

    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda value: f"{value:,.2f}")

    print("\n\n" + "=" * 100)
    print("DETAILED RESULTS")
    print("Each estimate = that week's traffic count multiplied by 4.")
    print(detail.to_string(index=False))

    print("\n\n" + "=" * 100)
    print("SUMMARY: AVERAGE ERROR ACROSS COMPLETE MONTHS")
    print("MAPE is the mean absolute percentage error; lower is more accurate.")
    print(summary.to_string(index=False))

    # Chart 1: total-traffic MAPE for each sample week and intersection.
    total_summary = summary.loc[summary["Measure"].eq("Total")]
    if not total_summary.empty:
        plt.figure(figsize=(10, 6))
        for label, group in total_summary.groupby("Intersection"):
            group = group.copy()
            week_order = [block[2] for block in WEEK_BLOCKS]
            group["Sample week"] = pd.Categorical(
                group["Sample week"], categories=week_order, ordered=True
            )
            group = group.sort_values("Sample week")
            plt.plot(
                group["Sample week"].astype(str),
                group["MAPE"],
                marker="o",
                linewidth=2,
                label=label
            )
        plt.title("Monthly Traffic Estimation Error by Sample Week")
        plt.xlabel("Seven-day sample used")
        plt.ylabel("Mean Absolute Percentage Error (%)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

    # Chart 2: MAPE for total traffic and each turning movement, by sample week.
    intersections = summary["Intersection"].unique()
    for label in intersections:
        subset = summary.loc[summary["Intersection"].eq(label)]
        plt.figure(figsize=(11, 6))
        week_order = [block[2] for block in WEEK_BLOCKS]
        for measure in MEASURES:
            group = subset.loc[subset["Measure"].eq(measure)].copy()
            if group.empty:
                continue
            group["Sample week"] = pd.Categorical(
                group["Sample week"], categories=week_order, ordered=True
            )
            group = group.sort_values("Sample week")
            plt.plot(
                group["Sample week"].astype(str),
                group["MAPE"],
                marker="o",
                linewidth=2,
                label=measure
            )
        plt.title(f"Estimation Error by Movement — {label}")
        plt.xlabel("Seven-day sample used")
        plt.ylabel("Mean Absolute Percentage Error (%)")
        plt.grid(True, alpha=0.3)
        plt.legend(title="Traffic measure")
        plt.tight_layout()

    print("\nClose each graph window to finish the program.")
    plt.show()


if __name__ == "__main__":
    main()
