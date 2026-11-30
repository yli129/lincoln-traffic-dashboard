"""Movement-level AADT page for the existing team Streamlit dashboard.

Replace the current AADT page and keep its original filename. The team entry
point supplies dashboard_common and page configuration. Curve CSVs and the
teammates' pages are read-only. Daily examples use the existing cleaned loader.
"""

from html import escape
from itertools import combinations
from math import isfinite
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st

from dashboard_common import OUTPUT_FOLDER, SRC_FOLDER, page_header


CURVES_FILE = Path(OUTPUT_FOLDER) / "movement_aadt_error_curves.csv"
GROUP_ORDER = ["Overall total", "Direction total", "Turn total", "Direction and turn"]
# Preserve the original project's A/B identities and label the third site C.
SITE_ORDER = [
    "40th Street & South Street",
    "South Street & Normal Boulevard",
    "40th Street & Normal Boulevard",
]
DEFAULT_REFERENCE = "40th Street & Normal Boulevard"
DEFAULT_TARGET = "South Street & Normal Boulevard"
PAIR_COLUMNS = ["Reference_Location", "Target_Location", "Measure_Group", "Measure"]
BLUE, ORANGE, TEAL = "#165e85", "#df784a", "#2b9d91"
METRICS = {"Average error": "Mean_Error", "90th-percentile error": "P90_Error"}
ERROR_COLORS = {"5% error": "#cf5366", "10% error": "#c58725"}
DURATION_BANDS = [
    (5, "≤5 days", "#147d79"),
    (10, "6–10 days", "#49a69b"),
    (20, "11–20 days", "#f2c56b"),
    (30, "21–30 days", "#e79567"),
    (60, "31–60 days", "#b783c8"),
    (90, "61–90 days", "#7b6bb2"),
    (180, "91–180 days", "#517ba7"),
    (365, "181–365 days", "#30577b"),
]


def plot_legend(symbol_type: str = "stroke") -> alt.Legend:
    """Reserve space above the plot for a compact legend on every screen size."""
    return alt.Legend(
        title=None, orient="top", direction="horizontal", columns=2,
        offset=12, padding=0, columnPadding=16, rowPadding=5,
        labelFontSize=11, labelLimit=190,
        symbolType=symbol_type, symbolStrokeWidth=3, symbolOpacity=1,
    )


def duration_band(days: float) -> str:
    if pd.isna(days):
        return "Not reached"
    for upper, label, _ in DURATION_BANDS:
        if days <= upper:
            return label
    return ">365 days"


@st.cache_data(show_spinner=False)
def load_results(file_path: str, modified_ns: int, size_bytes: int) -> pd.DataFrame:
    """Invalidate the cache whenever the generated curve CSV is replaced."""
    data = pd.read_csv(file_path)
    numeric = [
        "Calibration_Days", "Calibration_Windows", "Shared_Valid_Dates",
        "Actual_Target_AADT", "Mean_Estimated_Target_AADT", "Mean_Error",
        "Median_Error", "P10_Error", "P90_Error",
    ]
    missing = sorted(set(PAIR_COLUMNS + numeric) - set(data.columns))
    if missing:
        raise ValueError("Missing curve columns " + ", ".join(missing))
    if data.empty:
        raise ValueError("The error-curve CSV contains no results.")
    if data[PAIR_COLUMNS].isna().any().any():
        raise ValueError("Some curve rows have a missing site or traffic measure.")
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[numeric].isna().any().any():
        raise ValueError("Some curve statistics are missing or nonnumeric.")
    if not data[numeric].map(isfinite).all().all():
        raise ValueError("Some curve statistics are infinite.")
    days = data["Calibration_Days"]
    if ((days < 1) | (days.mod(1) != 0)).any():
        raise ValueError("Calibration_Days must contain positive whole days.")
    if (data["Calibration_Windows"] < 1).any():
        raise ValueError("Every curve row must represent at least one valid window.")
    if (data["Actual_Target_AADT"] <= 0).any():
        raise ValueError("Percentage error requires positive target AADT.")
    if (data[["Mean_Error", "Median_Error", "P10_Error", "P90_Error"]] < 0).any().any():
        raise ValueError("Absolute percentage errors must be nonnegative.")
    data["Calibration_Days"] = days.astype(int)
    if data.duplicated(PAIR_COLUMNS + ["Calibration_Days"]).any():
        raise ValueError("Duplicate rows exist for a site pair, measure, and duration.")
    if data["Reference_Location"].eq(data["Target_Location"]).any():
        raise ValueError("Reference and target must be different intersections.")
    return data.sort_values(PAIR_COLUMNS + ["Calibration_Days"]).reset_index(drop=True)


def get_curve(data: pd.DataFrame, reference: str, target: str) -> pd.DataFrame:
    """The input data has already been filtered to one traffic measure."""
    return data.loc[
        data["Reference_Location"].eq(reference)
        & data["Target_Location"].eq(target)
    ].sort_values("Calibration_Days")


def duration_row(curve: pd.DataFrame, days: int) -> pd.Series | None:
    """Keep an unavailable duration unavailable instead of substituting a day."""
    match = curve.loc[curve["Calibration_Days"].eq(days)]
    if match.empty:
        return None
    return match.iloc[0]


def first_crossing(curve: pd.DataFrame, metric: str, threshold: int) -> float:
    reached = curve.loc[curve[metric].le(threshold), "Calibration_Days"]
    if reached.empty:
        return float("nan")
    return float(reached.min())


def lasting_crossing(curve: pd.DataFrame, metric: str, threshold: int) -> float:
    """Earliest crossing followed only by passing longer tested durations."""
    if curve.empty:
        return float("nan")
    ordered = curve.sort_values("Calibration_Days")
    all_later_pass = ordered[metric].le(threshold).iloc[::-1].cummin().iloc[::-1]
    reached = ordered.loc[all_later_pass, "Calibration_Days"]
    if reached.empty:
        return float("nan")
    return float(reached.iloc[0])


def days_text(value: float) -> str:
    if pd.isna(value):
        return "Not reached"
    return f"{int(value)} day" + ("s" if value != 1 else "")


def percent_text(value: float) -> str:
    if pd.isna(value):
        return "Unavailable"
    return f"{value:.2f}%"


def transfer_summary(
    measure_data: pd.DataFrame, days: int, metric: str, threshold: int,
    sites: list[str], codes: dict[str, str],
) -> pd.DataFrame:
    """Include every ordered pair, including missing selected movements."""
    rows = []
    for first, second in combinations(sites, 2):
        for reference, target in [(first, second), (second, first)]:
            curve = get_curve(measure_data, reference, target)
            selected = duration_row(curve, days)
            base = None if curve.empty else curve.iloc[0]
            row = {
                "Reference": reference, "Target": target,
                "Transfer": f"{codes[reference]} → {codes[target]}", "Count days": days,
                "Mean error (%)": float("nan"), "P90 error (%)": float("nan"),
                "Benchmark AADT": float("nan"), "Mean estimated AADT": float("nan"),
                "Windows": float("nan"), "Shared dates": float("nan"),
                "Tested up to (days)": float("nan"),
                "Days to <=10%": first_crossing(curve, metric, 10),
                "Days to <=5%": first_crossing(curve, metric, 5),
                "Status": "Unavailable",
            }
            if base is not None:
                row["Benchmark AADT"] = float(base["Actual_Target_AADT"])
                row["Shared dates"] = int(base["Shared_Valid_Dates"])
                row["Tested up to (days)"] = int(curve["Calibration_Days"].max())
            if selected is not None:
                row.update({
                    "Mean error (%)": float(selected["Mean_Error"]),
                    "P90 error (%)": float(selected["P90_Error"]),
                    "Mean estimated AADT": float(selected["Mean_Estimated_Target_AADT"]),
                    "Windows": int(selected["Calibration_Windows"]),
                    "Status": "Target met" if selected[metric] <= threshold else "Above target",
                })
            rows.append(row)
    return pd.DataFrame(rows)


def tied_duration_text(days: list[int], tested_count: int) -> str:
    """Group consecutive tied optima without implying untested intermediate days."""
    if len(days) == 1:
        return days_text(days[0])
    if len(days) == tested_count:
        return "All tested durations"
    parts = []
    start = previous = days[0]
    for day in days[1:]:
        if day == previous + 1:
            previous = day
            continue
        parts.append(str(start) if start == previous else f"{start}–{previous}")
        start = previous = day
    parts.append(str(start) if start == previous else f"{start}–{previous}")
    return ", ".join(parts) + " days"


def duration_extremes(
    measure_data: pd.DataFrame, transfers: pd.DataFrame, metric: str,
) -> pd.DataFrame:
    """Summarize the best and worst duration on each ordered pair's error curve."""
    records = []
    for _, transfer in transfers.iterrows():
        curve = get_curve(measure_data, transfer["Reference"], transfer["Target"])
        record = {
            "Transfer": transfer["Transfer"],
            "Reference": transfer["Reference"],
            "Target": transfer["Target"],
            "Best duration": "Unavailable",
            "Lowest error (%)": float("nan"),
            "Worst duration": "Unavailable",
            "Highest error (%)": float("nan"),
            "Days to <=10%": transfer["Days to <=10%"],
            "Days to <=5%": transfer["Days to <=5%"],
            "Tested durations": 0,
            "Tested from (days)": float("nan"),
            "Tested to (days)": float("nan"),
            "Shared dates": transfer["Shared dates"],
        }
        if not curve.empty:
            lowest = float(curve[metric].min())
            highest = float(curve[metric].max())
            # Differences below this tolerance can be floating-point roundoff.
            best_days = sorted(curve.loc[
                curve[metric].sub(lowest).abs().le(1e-10), "Calibration_Days"
            ].astype(int).tolist())
            worst_days = sorted(curve.loc[
                curve[metric].sub(highest).abs().le(1e-10), "Calibration_Days"
            ].astype(int).tolist())
            record.update({
                "Best duration": tied_duration_text(best_days, len(curve)),
                "Lowest error (%)": lowest,
                "Worst duration": tied_duration_text(worst_days, len(curve)),
                "Highest error (%)": highest,
                "Tested durations": len(curve),
                "Tested from (days)": int(curve["Calibration_Days"].min()),
                "Tested to (days)": int(curve["Calibration_Days"].max()),
            })
        records.append(record)
    return pd.DataFrame(records)


def css() -> None:
    """Scope custom styles to this page's HTML classes."""
    st.markdown("""
    <style>
    .aadt-decision {padding:22px 26px; border-radius:14px; margin:10px 0 20px;
        border:1px solid #cfe3e5; border-left:6px solid #197d77; background:#f0f8f7;}
    .aadt-decision.warn {border-color:#eed7ab; border-left-color:#b77a1e; background:#fffaef;}
    .aadt-decision .status {font-size:13px; font-weight:750; letter-spacing:.06em;
        color:#25666a; text-transform:uppercase; margin-bottom:6px;}
    .aadt-decision.warn .status {color:#8b641b;}
    .aadt-decision .headline {font-size:25px; font-weight:750; line-height:1.35; color:#163947;}
    .aadt-decision p {font-size:15px; line-height:1.65; margin:9px 0 0; color:#425968;}
    .aadt-site {border:1px solid #dce5ed; border-radius:10px; padding:12px 14px;
        color:#274557; min-height:76px; margin:6px 0 16px; background:#f8fafc;}
    .aadt-site strong {color:#166980; font-size:17px; margin-right:6px;}
    .aadt-key {font-size:14px; color:#567080; padding:2px 0 12px; line-height:1.65;}
    .aadt-matrix {width:100%; table-layout:fixed; border-collapse:separate;
        border-spacing:5px; margin:0; font-variant-numeric:tabular-nums;}
    .aadt-matrix caption {caption-side:top; color:#567080; font-size:13px;
        text-align:left; padding-bottom:6px;}
    .aadt-matrix th {font-size:13px; font-weight:650; color:#567080;
        text-align:center; padding:5px; border:0;}
    .aadt-matrix th:first-child {width:22%;}
    .aadt-matrix td {height:54px; padding:7px 3px; border:2px solid transparent;
        border-radius:6px; text-align:center; vertical-align:middle; color:#244153;
        font-size:clamp(11px,1vw,15px); font-weight:750; line-height:1.25;
        overflow-wrap:anywhere;}
    .aadt-matrix td.selected {border-color:#165e85;}
    .aadt-matrix-legend {display:flex; flex-wrap:wrap; gap:7px 15px;
        color:#567080; font-size:12px; padding:9px 5px;}
    .aadt-matrix-legend span {display:inline-flex; align-items:center; gap:6px;}
    .aadt-matrix-legend i {display:inline-block; width:11px; height:11px;
        border-radius:2px; border:1px solid #dce5ed;}
    </style>
    """, unsafe_allow_html=True)


def site_key(sites: list[str], codes: dict[str, str]) -> None:
    for column, site in zip(st.columns(len(sites)), sites):
        column.markdown(
            f'<div class="aadt-site"><strong>{escape(codes[site])}</strong>'
            f'{escape(site)}</div>', unsafe_allow_html=True,
        )


def target_rules(color: alt.Color, axis_title: str) -> alt.Chart:
    """Use the same explicit color domain as the data lines and their legend."""
    targets = pd.DataFrame({
        "Transfer": list(ERROR_COLORS), "Error": [5.0, 10.0],
    })
    return (
        alt.Chart(targets).mark_rule(strokeDash=[5, 4], strokeWidth=1.7)
        .encode(
            y=alt.Y("Error:Q", title=axis_title), color=color,
            tooltip=[alt.Tooltip("Transfer:N", title="Threshold")],
        )
    )


def curve_chart(
    data: pd.DataFrame, metric: str, days: int, show_band: bool,
    y_max: float | None = None, height: int = 320, x_max: int | None = None,
) -> alt.Chart:
    """One or two transfer curves with consistent axes and start-date spread."""
    directions = data["Transfer"].drop_duplicates().tolist()
    legend_labels = directions + list(ERROR_COLORS)
    legend_colors = [BLUE, ORANGE][:len(directions)] + list(ERROR_COLORS.values())
    if show_band and len(directions) == 1:
        legend_labels.append("P10–P90 range")
        legend_colors.append(TEAL)
    color = alt.Color(
        "Transfer:N", title=None,
        scale=alt.Scale(domain=legend_labels, range=legend_colors),
        legend=plot_legend(),
    )
    low, high = int(data["Calibration_Days"].min()), int(data["Calibration_Days"].max())
    if x_max is not None:
        low, high = 1, x_max
    if y_max is None:
        values = [float(data[metric].max()), 10.0]
        if show_band:
            values.append(float(data["P90_Error"].max()))
        y_max = max(values) * 1.10
    x = alt.X(
        "Calibration_Days:Q", title="Consecutive counted days",
        scale=alt.Scale(domain=[low, max(high, low + 1)]), axis=alt.Axis(tickCount=6),
    )
    metric_name = "Mean" if metric == "Mean_Error" else "P90"
    y = alt.Y(f"{metric}:Q", title=f"{metric_name} AADT error (%)", scale=alt.Scale(domain=[0, y_max], zero=True))
    hover = [
        alt.Tooltip("Transfer:N", title="Transfer"),
        alt.Tooltip("Reference_Location:N", title="Reference"),
        alt.Tooltip("Target_Location:N", title="Target"),
        alt.Tooltip("Calibration_Days:Q", title="Days", format=".0f"),
        alt.Tooltip("Mean_Error:Q", title="Mean error (%)", format=".2f"),
        alt.Tooltip("P90_Error:Q", title="P90 error (%)", format=".2f"),
        alt.Tooltip("Calibration_Windows:Q", title="Windows", format=",.0f"),
    ]
    base = alt.Chart(data).encode(x=x, color=color, tooltip=hover)
    layers = []
    if show_band:
        band = base.mark_area(opacity=0.18).encode(
            y=alt.Y("P10_Error:Q", title=f"{metric_name} AADT error (%)", scale=alt.Scale(domain=[0, y_max])),
            y2="P90_Error:Q",
        )
        if len(directions) == 1:
            band = band.properties(data=data.assign(Transfer="P10–P90 range"))
        layers.append(band)
    layers.append(target_rules(color, f"{metric_name} AADT error (%)"))
    layers.append(base.mark_line(strokeWidth=2.7).encode(y=y))
    layers.append(base.transform_filter(alt.datum.Calibration_Days == days)
                  .mark_circle(size=65).encode(y=y))
    layers.append(alt.Chart(pd.DataFrame({"Day": [days]}))
                  .mark_rule(color="#8a99a7", strokeDash=[2, 4]).encode(x="Day:Q"))
    return alt.layer(*layers).properties(height=height)


def pair_matrix(
    results: pd.DataFrame, metric_label: str, threshold: int,
    sites: list[str], codes: dict[str, str], selected_reference: str, selected_target: str,
) -> str:
    """A fixed HTML table keeps the three categorical rows and columns legible."""
    colors = {
        "Target met": "#d9eee8", "Above target": "#fbe7c9",
        "Unavailable": "#e9edf2", "Same site": "#f5f7fa",
    }
    header = '<th scope="col">Reference ↓<br>Target →</th>'
    header += "".join(
        f'<th scope="col" title="{escape(site)}">{escape(codes[site])}</th>'
        for site in sites
    )
    body = []
    for reference in sites:
        cells = [f'<th scope="row" title="{escape(reference)}">{escape(codes[reference])}</th>']
        for target in sites:
            match = results.loc[results["Reference"].eq(reference) & results["Target"].eq(target)]
            row = None if match.empty else match.iloc[0]
            value = float("nan") if row is None else row[metric_label]
            state, label = "Unavailable", "N/A"
            if reference == target:
                state, label = "Same site", "—"
            elif pd.notna(value):
                state = "Target met" if value <= threshold else "Above target"
                label = f"{value:.2f}%"
            selected = reference == selected_reference and target == selected_target
            cell_class = ' class="selected"' if selected else ""
            title = f"{reference} → {target} · {metric_label} {label} · {state}"
            cells.append(
                f'<td{cell_class} style="background:{colors[state]}" title="{escape(title)}">'
                f'{escape(label)}</td>'
            )
        body.append("<tr>" + "".join(cells) + "</tr>")
    legend = "".join(
        f'<span><i style="background:{color}"></i>{escape(state)}</span>'
        for state, color in colors.items()
    )
    return (
        '<div><table class="aadt-matrix">'
        f'<caption>{escape(metric_label)} · Error target ≤{threshold}%</caption>'
        f'<thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table>'
        f'<div class="aadt-matrix-legend">{legend}</div></div>'
    )


def comparison_bars(actual: float, estimated: float) -> alt.Chart:
    data = pd.DataFrame({"Series": ["Actual target", "Mean estimate"], "AADT": [actual, estimated]})
    base = alt.Chart(data).encode(
        x=alt.X("Series:N", title=None, sort=["Actual target", "Mean estimate"],
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("AADT:Q", title="Vehicles per day",
                scale=alt.Scale(domain=[0, max(actual, estimated) * 1.45], zero=True)),
        tooltip=[alt.Tooltip("Series:N"), alt.Tooltip("AADT:Q", format=",.1f")],
    )
    bars = base.mark_bar(size=85, cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        color=alt.Color("Series:N", scale=alt.Scale(
            domain=["Actual target", "Mean estimate"], range=[BLUE, ORANGE]), legend=plot_legend("square"))
    )
    labels = base.mark_text(dy=-12, color="#244153", fontWeight="bold", fontSize=14).encode(
        text=alt.Text("AADT:Q", format=",.0f")
    )
    return (bars + labels).properties(height=260)


def aadt_duration_chart(curve: pd.DataFrame, selected_days: int) -> alt.Chart:
    """Actual target AADT and mean estimated AADT across all count durations."""
    data = pd.concat([
        curve.assign(Series="Actual target AADT", AADT=curve["Actual_Target_AADT"]),
        curve.assign(Series="Mean estimated AADT", AADT=curve["Mean_Estimated_Target_AADT"]),
    ], ignore_index=True)
    low, high = float(data["AADT"].min()), float(data["AADT"].max())
    span = max(high - low, abs(high) * 0.015, 1.0)
    bounds = [max(0.0, low - span * 0.08), high + span * 0.35]
    base = alt.Chart(data).encode(
        x=alt.X("Calibration_Days:Q", title="Consecutive counted days"),
        y=alt.Y("AADT:Q", title="Vehicles per day", scale=alt.Scale(domain=bounds, zero=False)),
        color=alt.Color(
            "Series:N", scale=alt.Scale(
                domain=["Actual target AADT", "Mean estimated AADT"], range=[BLUE, ORANGE],
            ), legend=plot_legend(),
        ),
        tooltip=[
            alt.Tooltip("Calibration_Days:Q", title="Count duration", format=".0f"),
            alt.Tooltip("Series:N"), alt.Tooltip("AADT:Q", format=",.1f"),
            alt.Tooltip("Mean_Error:Q", title="Mean error (%)", format=".2f"),
            alt.Tooltip("Calibration_Windows:Q", title="Starting windows", format=",.0f"),
        ],
    )
    lines = base.mark_line(strokeWidth=2.7)
    points = base.transform_filter(alt.datum.Calibration_Days == selected_days).mark_circle(size=65)
    marker = alt.Chart(pd.DataFrame({"Day": [selected_days]})).mark_rule(
        color="#8a99a7", strokeDash=[2, 4],
    ).encode(x="Day:Q")
    return (lines + points + marker).properties(height=320)


def movement_table(pair_data: pd.DataFrame, days: int, metric: str) -> pd.DataFrame:
    rows = []
    for (group, measure), curve in pair_data.groupby(["Measure_Group", "Measure"], sort=False):
        if group == "Overall total":
            continue
        selected = duration_row(curve, days)
        rows.append({
            "Level": group, "Movement": measure,
            "Actual target AADT": float(curve.iloc[0]["Actual_Target_AADT"]),
            "Days to <=10%": first_crossing(curve, metric, 10),
            "Days to <=5%": first_crossing(curve, metric, 5),
            "Selected error (%)": float("nan") if selected is None else float(selected[metric]),
            "Mean error (%)": float("nan") if selected is None else float(selected["Mean_Error"]),
            "P90 error (%)": float("nan") if selected is None else float(selected["P90_Error"]),
            "Shared dates": int(curve.iloc[0]["Shared_Valid_Dates"]),
            "Tested up to (days)": int(curve["Calibration_Days"].max()),
        })
    return pd.DataFrame(rows)


def movement_map(table: pd.DataFrame) -> alt.Chart:
    cells = []
    ordered = table.sort_values(["Days to <=10%", "Movement"], na_position="last")
    for _, row in ordered.iterrows():
        for target in [10, 5]:
            days = row[f"Days to <={target}%"]
            reached = pd.notna(days)
            cells.append({
                "Movement": row["Movement"], "Target": f"≤{target}% error",
                "Label": f"{int(days)}d" if reached else f">{int(row['Tested up to (days)'])}d",
                "Days": days, "State": "Reached" if reached else "Not reached",
                "Duration range": duration_band(days),
                "Actual target AADT": row["Actual target AADT"],
                "Tested up to (days)": row["Tested up to (days)"],
            })
    max_days = int(table["Tested up to (days)"].max())
    bands = []
    for upper, label, color in DURATION_BANDS:
        bands.append((label, color))
        if upper >= max_days:
            break
    if max_days > 365:
        bands.append((">365 days", "#244662"))
    bands.append(("Not reached", "#e1e7ed"))
    base = alt.Chart(pd.DataFrame(cells)).encode(
        x=alt.X("Target:N", sort=["≤10% error", "≤5% error"], title=None,
                axis=alt.Axis(labelAngle=0, orient="top", labelFontSize=13, labelPadding=10)),
        y=alt.Y("Movement:N", sort=ordered["Movement"].tolist(), title=None,
                axis=alt.Axis(labelLimit=220)),
        tooltip=[alt.Tooltip("Movement:N"), alt.Tooltip("Target:N"), alt.Tooltip("State:N"),
                 alt.Tooltip("Days:Q", format=".0f"),
                 alt.Tooltip("Duration range:N"),
                 alt.Tooltip("Actual target AADT:Q", format=",.1f"),
                 alt.Tooltip("Tested up to (days):Q", format=".0f")],
    )
    tiles = base.mark_rect(cornerRadius=4, stroke="#ffffff", strokeWidth=3).encode(
        color=alt.Color(
            "Duration range:N", title="First-crossing count duration",
            scale=alt.Scale(domain=[label for label, _ in bands], range=[color for _, color in bands]),
            legend=alt.Legend(orient="top", columns=4, labelFontSize=12, symbolType="square"),
        )
    )
    text = base.mark_text(fontSize=13, fontWeight="bold").encode(
        text="Label:N",
        color=alt.condition(
            alt.FieldOneOfPredicate(field="Duration range", oneOf=[
                "≤5 days", "61–90 days", "91–180 days", "181–365 days", ">365 days",
            ]), alt.value("#ffffff"), alt.value("#17324a"),
        ),
    )
    return (tiles + text).properties(width=alt.Step(240), height=alt.Step(38))


@st.cache_data(show_spinner="Loading cleaned daily counts…", ttl=300)
def load_daily_counts() -> dict[str, pd.DataFrame]:
    # The existing loader enforces Quality_Flag == "Valid" and complete days.
    if str(SRC_FOLDER) not in sys.path:
        sys.path.insert(0, str(SRC_FOLDER))
    from data_loader import load_all_locations

    locations, _ = load_all_locations()
    return {name: location["daily"] for name, location in locations.items()}


def shared_daily_counts(
    daily_counts: dict[str, pd.DataFrame], reference: str, target: str, measure: str,
) -> pd.DataFrame:
    paired = pd.concat([
        daily_counts[reference][measure].rename("Reference"),
        daily_counts[target][measure].rename("Actual"),
    ], axis=1, join="inner").dropna().sort_index()
    paired.index = pd.to_datetime(paired.index)
    if paired.index.tz is not None:
        paired.index = paired.index.tz_localize(None)
    paired.index.name = "Date"
    if paired.index.has_duplicates:
        raise ValueError("The cleaned daily data contains duplicate dates.")
    return paired


def possible_count_starts(paired: pd.DataFrame, days: int) -> list[pd.Timestamp]:
    starts = []
    for offset in range(len(paired) - days + 1):
        window = paired.iloc[offset:offset + days]
        if (window.index[-1] - window.index[0] == pd.Timedelta(days=days - 1)
                and window["Reference"].sum() > 0):
            starts.append(window.index[0])
    return starts


def daily_prediction_chart(displayed: pd.DataFrame) -> alt.Chart:
    data = displayed.rename_axis("Date").reset_index()
    data["Difference"] = data["Predicted"] - data["Actual"]
    # Preserve visual gaps on excluded dates instead of connecting through them.
    data["Segment"] = data["Date"].diff().ne(pd.Timedelta(days=1)).cumsum()
    low = float(data[["Actual", "Predicted"]].min().min())
    high = float(data[["Actual", "Predicted"]].max().max())
    span = max(high - low, abs(high) * 0.015, 1.0)
    bounds = [max(0.0, low - span * 0.08), high + span * 0.30]
    x = alt.X("Date:T", title="Evaluation date", axis=alt.Axis(format="%b %d", labelAngle=-25))
    hover = [alt.Tooltip("Date:T", format="%Y-%m-%d"),
             alt.Tooltip("Actual:Q", format=",.0f"),
             alt.Tooltip("Predicted:Q", format=",.1f"),
             alt.Tooltip("Difference:Q", title="Predicted − actual", format="+,.1f")]
    gap = alt.Chart(data).mark_area(color=TEAL, opacity=0.15).encode(
        x=x, y=alt.Y("Actual:Q", title="Vehicles per day", scale=alt.Scale(domain=bounds, zero=False)),
        y2="Predicted:Q", detail="Segment:N", tooltip=hover,
    )
    lines_data = pd.concat([
        data.assign(Series="Actual", Vehicles=data["Actual"]),
        data.assign(Series="Predicted", Vehicles=data["Predicted"]),
    ], ignore_index=True)
    lines = alt.Chart(lines_data).mark_line(strokeWidth=2.5).encode(
        x=x, y=alt.Y("Vehicles:Q", title="Vehicles per day", scale=alt.Scale(domain=bounds, zero=False)),
        color=alt.Color("Series:N", title=None,
                        scale=alt.Scale(domain=["Actual", "Predicted"], range=[BLUE, ORANGE]),
                        legend=plot_legend()),
        detail="Segment:N", tooltip=hover,
    )
    return (gap + lines).properties(height=340)


def sidebar(data: pd.DataFrame, sites: list[str], codes: dict[str, str]) -> tuple:
    with st.sidebar:
        st.subheader("AADT settings")
        reference = st.selectbox(
            "Reference intersection", sites,
            index=sites.index(DEFAULT_REFERENCE) if DEFAULT_REFERENCE in sites else 0,
            format_func=lambda name: f"{codes[name]} · {name}", key="aadt_reference",
            help="This intersection supplies the long-term traffic pattern.",
        )
        targets = [name for name in sites if name != reference]
        target = st.selectbox(
            "Target intersection", targets,
            index=targets.index(DEFAULT_TARGET) if DEFAULT_TARGET in targets else 0,
            format_func=lambda name: f"{codes[name]} · {name}", key="aadt_target",
            help="The target is treated as if only a short count were available.",
        )
        groups = [name for name in GROUP_ORDER if name in data["Measure_Group"].unique()]
        group = st.selectbox("Analysis level", groups, key="aadt_group")
        measures = sorted(data.loc[data["Measure_Group"].eq(group), "Measure"].unique())
        measure = st.selectbox("Traffic measure", measures, key="aadt_measure")
        measure_data = data.loc[data["Measure"].eq(measure)]
        durations = sorted(int(day) for day in measure_data["Calibration_Days"].unique())
        default_days = 14 if 14 in durations else durations[0]
        if len(durations) == 1:
            days = durations[0]
            st.caption(f"Only {days} counted day is available for this measure.")
        else:
            days = st.select_slider(
                "Count duration (days)", options=durations, value=default_days,
                key="aadt_days", help="All pairs use this exact duration in the comparison tables.",
            )
        st.divider()
        threshold = st.radio(
            "Error target", [10, 5], format_func=lambda value: f"≤{value}%",
            horizontal=True, key="aadt_threshold",
        )
        standard = st.radio(
            "Decision standard", list(METRICS), key="aadt_standard",
            help="Average error summarizes all starts. P90 describes the error level covering about 90% of tested starts.",
        )
        show_band = st.checkbox(
            "Show spread in pair comparisons", value=False, key="aadt_pair_bands",
            help="Display the P10–P90 band for each transfer direction.",
        )
        st.caption(
            "The selected reference and target control the recommendation and movement pages. "
            "The three-pair comparison always includes every intersection pair."
        )
    return reference, target, measure, int(days), threshold, standard, show_band


def render_performance_summary(
    measure_data: pd.DataFrame, results: pd.DataFrame, target: str, measure: str,
    days: int, metric: str, metric_label: str, threshold: int,
    sites: list[str], codes: dict[str, str],
) -> None:
    overview = duration_extremes(measure_data, results, metric)
    available = overview.loc[overview["Lowest error (%)"].notna()]
    error_name = "mean error" if metric == "Mean_Error" else "P90 error"
    st.subheader(f"📌 Performance Summary for All {len(results)} Transfers")
    first_day = int(measure_data["Calibration_Days"].min())
    last_day = int(measure_data["Calibration_Days"].max())
    st.write(
        f"**{measure} · {metric_label} · {first_day}–{last_day} counted days.** "
        "Best and worst durations have the lowest and highest error on each transfer's curve. "
        "Each curve value summarizes all eligible starting windows for that duration."
    )
    site_key(sites, codes)
    if available.empty:
        st.info("There are no estimable transfers for this traffic measure.")
        return

    lowest = float(available["Lowest error (%)"].min())
    highest = float(available["Highest error (%)"].max())
    lowest_rows = available.loc[available["Lowest error (%)"].sub(lowest).abs().le(1e-10)]
    highest_rows = available.loc[available["Highest error (%)"].sub(highest).abs().le(1e-10)]
    low_description = " · ".join(
        f"{row['Transfer']} at {row['Best duration']}"
        for _, row in lowest_rows.iterrows()
    )
    high_description = " · ".join(
        f"{row['Transfer']} at {row['Worst duration']}"
        for _, row in highest_rows.iterrows()
    )
    criterion_column = "Mean error (%)" if metric == "Mean_Error" else "P90 error (%)"
    current = results.loc[results[criterion_column].notna()]
    cards = st.columns(3)
    with cards[0], st.container(border=True):
        st.metric(f"Lowest {error_name}", percent_text(lowest))
        st.markdown(f"**{low_description}**")
        st.caption("Best tested result across all transfers and durations.")
    with cards[1], st.container(border=True):
        st.metric(f"Highest {error_name}", percent_text(highest))
        st.markdown(f"**{high_description}**")
        st.caption("Largest curve value across all transfers and durations.")
    with cards[2], st.container(border=True):
        if current.empty:
            st.metric(f"Best pair with {days} counted days", "Unavailable")
        else:
            current_lowest = float(current[criterion_column].min())
            tied = current.loc[current[criterion_column].sub(current_lowest).abs().le(1e-10)]
            st.metric(f"Best pair with {days} counted days", percent_text(current_lowest))
            st.markdown("**" + ", ".join(tied["Transfer"].tolist()) + "**")
            st.caption(f"Every pair in this comparison uses exactly {days} counted days.")

    display = overview[[
        "Transfer", "Best duration", "Lowest error (%)", "Worst duration",
        "Highest error (%)", "Days to <=10%", "Days to <=5%",
    ]].copy()
    for column in ["Days to <=10%", "Days to <=5%"]:
        display[column] = display[column].map(days_text)
    missing = overview["Tested durations"].eq(0)
    display.loc[missing, ["Days to <=10%", "Days to <=5%"]] = "Unavailable"
    st.dataframe(
        display, hide_index=True, width="stretch",
        column_config={
            "Transfer": st.column_config.TextColumn(width="small"),
            "Best duration": st.column_config.TextColumn(
                help="All count durations tied for the lowest tested curve error."
            ),
            "Worst duration": st.column_config.TextColumn(
                help="All count durations tied for the highest tested curve error."
            ),
            "Lowest error (%)": st.column_config.NumberColumn(format="%.2f"),
            "Highest error (%)": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    st.caption(
        f"All percentages and threshold crossings above use {metric_label.lower()}. "
        "Durations are counted consecutive days. Equal-error durations are shown together. "
        f"{len(available)} of {len(overview)} transfers have results."
    )

    # A practical recommendation compares references for the same selected target.
    plans = []
    for _, transfer in results.loc[results["Target"].eq(target)].iterrows():
        crossing = transfer[f"Days to <={threshold}%"]
        if pd.isna(crossing):
            continue
        curve = get_curve(measure_data, transfer["Reference"], target)
        crossing_row = duration_row(curve, int(crossing))
        plans.append({
            "Reference": transfer["Reference"], "Transfer": transfer["Transfer"],
            "Days": int(crossing), "Error": float(crossing_row[metric]),
        })
    if plans:
        ranked_plans = pd.DataFrame(plans).sort_values(["Days", "Error", "Reference"])
        best = ranked_plans.iloc[0]
        tied = ranked_plans.loc[
            ranked_plans["Days"].eq(best["Days"])
            & ranked_plans["Error"].sub(best["Error"]).abs().le(1e-10)
        ]
        references = ", ".join(codes[name] for name in tied["Reference"])
        st.info(
            f"**Shortest tested count meeting the target for {codes[target]}** uses reference "
            f"{references} with **{days_text(best['Days'])}**. Its {metric_label.lower()} "
            f"at that duration is **{best['Error']:.2f}%**, meeting the ≤{threshold}% target. "
            "This recommendation ranks the first crossing, then the error at that crossing."
        )
    else:
        st.info(
            f"No available reference reaches the ≤{threshold}% {metric_label.lower()} target "
            f"for target {codes[target]} within its tested count durations."
        )
    st.caption(
        "The lowest-error duration and the shortest duration meeting a target answer different "
        "collection questions. Results describe the available tests. Each pair uses its own "
        "shared valid dates and eligible starting windows."
    )
    export = overview.copy()
    export["Traffic measure"] = measure
    export["Decision standard"] = metric_label
    st.download_button(
        "Download best and worst durations", export.to_csv(index=False).encode("utf-8"),
        "aadt_best_worst_count_durations.csv", "text/csv", key="aadt_download_extremes",
    )
    st.divider()


def render_recommendation(
    measure_data: pd.DataFrame, results: pd.DataFrame, reference: str, target: str,
    measure: str, days: int, metric: str, metric_label: str,
    threshold: int, sites: list[str], codes: dict[str, str],
) -> None:
    curve = get_curve(measure_data, reference, target)
    row = duration_row(curve, days)
    st.subheader("Count Duration Recommendation")
    if row is None:
        st.warning(
            "This selected transfer has no result for this measure and duration. "
            "Available alternatives are shown in the reference comparison below."
        )
    else:
        passed = row[metric] <= threshold
        tone = "" if passed else " warn"
        status = "Target met" if passed else "Above the selected target"
        first = first_crossing(curve, metric, threshold)
        max_days = int(curve["Calibration_Days"].max())
        crossing = (
            f"The first tested crossing is at {days_text(first)}."
            if pd.notna(first)
            else f"No tested length through {max_days} days reaches this target."
        )
        criterion = "Average error" if metric == "Mean_Error" else "P90 error"
        st.markdown(
            f'<div class="aadt-decision{tone}"><div class="status">{status}</div>'
            f'<div class="headline">{criterion} is {row[metric]:.2f}% with {days} counted days</div>'
            f'<p><strong>{escape(codes[reference])} → {escape(codes[target])}</strong>'
            f' · {escape(measure)} · Error target ≤{threshold}%. {escape(crossing)}</p></div>',
            unsafe_allow_html=True,
        )
        cards = st.columns(4)
        cards[0].metric("Mean error", percent_text(row["Mean_Error"]))
        cards[1].metric("P90 error", percent_text(row["P90_Error"]))
        cards[2].metric(f"First crossing of {threshold}%", days_text(first))
        cards[3].metric("Starting windows", f"{int(row['Calibration_Windows']):,}")
        st.caption(
            f"{int(row['Shared_Valid_Dates'])} shared valid dates. P90 covers approximately "
            "90% of tested starting-window errors. Every start date has equal weight."
        )
        lasting = lasting_crossing(curve, metric, threshold)
        if pd.notna(first) and pd.isna(lasting):
            st.info(
                f"The curve first crosses at {days_text(first)}, then rises above the target. "
                "It has no crossing that stays below through every longer tested duration."
            )
        elif pd.notna(first) and lasting != first:
            st.info(
                f"The curve first crosses at {days_text(first)}, then rises above the target again. "
                f"It stays below at all longer tested lengths from {days_text(lasting)}."
            )
        st.caption(
            "First crossing refers to tested durations. A different start date can produce a different error."
        )

    st.divider()
    st.subheader("Reference Intersection Comparison")
    criterion_column = "Mean error (%)" if metric == "Mean_Error" else "P90 error (%)"
    ranking = results.loc[
        results["Target"].eq(target) & results[criterion_column].notna()
    ].sort_values([criterion_column, "Mean error (%)", "Reference"]).copy()
    if ranking.empty:
        st.info("No reference has a result at this duration for the selected target and movement.")
    else:
        best = ranking.iloc[0]
        tied = ranking.loc[ranking[criterion_column].round(2).eq(round(best[criterion_column], 2))]
        best_names = ", ".join(codes[name] for name in tied["Reference"])
        st.write(
            f"**Lowest observed {metric_label.lower()} for target {codes[target]} at {days} days** "
            f"comes from reference {best_names}, with {best[criterion_column]:.2f}% error."
        )
        left, right = st.columns([1.55, 1])
        display = ranking[
            ["Reference", "Mean error (%)", "P90 error (%)", "Days to <=10%", "Days to <=5%", "Shared dates"]
        ].copy()
        display["Reference"] = display["Reference"].map(lambda name: f"{codes[name]} · {name}")
        for column in ["Days to <=10%", "Days to <=5%"]:
            display[column] = display[column].map(days_text)
        with left:
            st.dataframe(
                display, hide_index=True, width="stretch",
                column_config={
                    "Mean error (%)": st.column_config.NumberColumn(format="%.2f"),
                    "P90 error (%)": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            st.caption(
                f"Crossing days use {metric_label.lower()}. Each pair uses its own shared valid "
                "dates, so benchmark AADT and starting-window sets can differ across references."
            )
        with right:
            st.markdown(
                pair_matrix(results, criterion_column, threshold, sites, codes, reference, target),
                unsafe_allow_html=True,
            )
            st.caption(f"All pairs at {days} days. The outlined cell is your selected transfer.")
        with st.expander("Reference comparison details"):
            st.dataframe(ranking[
                ["Transfer", "Benchmark AADT", "Mean estimated AADT", "Shared dates", "Windows"]
            ], hide_index=True, width="stretch")


def render_symmetry(
    measure_data: pd.DataFrame, results: pd.DataFrame, days: int, metric: str,
    metric_label: str, threshold: int, sites: list[str], codes: dict[str, str], show_band: bool,
) -> None:
    st.subheader("Bidirectional Intersection Comparison")
    st.write(
        f"All transfers below use **the same traffic measure and {days}-day duration**. "
        f"The curves show **{metric_label.lower()}**. Each pair exchanges the reference and target roles."
    )
    site_key(sites, codes)
    available = results["Mean error (%)"].notna()
    passing = results["Status"].eq("Target met")
    metrics = st.columns(3)
    metrics[0].metric("Directed transfers available", f"{available.sum()} / {len(results)}")
    metrics[1].metric(f"Meet the {threshold}% target now", f"{passing.sum()} / {available.sum()}")
    pair_gaps = []
    criterion_column = "Mean error (%)" if metric == "Mean_Error" else "P90 error (%)"
    for first, second in combinations(sites, 2):
        both = results.loc[
            (results["Reference"].eq(first) & results["Target"].eq(second))
            | (results["Reference"].eq(second) & results["Target"].eq(first))
        ][criterion_column].dropna()
        if len(both) == 2:
            pair_gaps.append(float(both.max() - both.min()))
    gap_text = "Unavailable" if not pair_gaps else f"{max(pair_gaps):.2f} pp"
    metrics[2].metric("Largest directional error gap", gap_text)
    st.caption("pp means percentage points. The dotted vertical line marks your selected count duration.")

    max_days = int(measure_data["Calibration_Days"].max())
    y_max = max(10.0, float(measure_data[metric].max()))
    if show_band:
        y_max = max(y_max, float(measure_data["P90_Error"].max()))
    y_max *= 1.10
    pairs = list(combinations(sites, 2))
    for offset in range(0, len(pairs), 3):
        pair_row = pairs[offset:offset + 3]
        for column, (first, second) in zip(st.columns(len(pair_row)), pair_row):
            with column:
                st.markdown(f"### {codes[first]} ↔ {codes[second]}")
                parts = []
                lines = []
                for reference, target in [(first, second), (second, first)]:
                    curve = get_curve(measure_data, reference, target).copy()
                    label = f"{codes[reference]} → {codes[target]}"
                    row = duration_row(curve, days)
                    error = float("nan") if row is None else row[metric]
                    lines.append(f"**{label}**  {percent_text(error)}")
                    if not curve.empty:
                        curve["Transfer"] = label
                        parts.append(curve)
                st.markdown(" &nbsp; · &nbsp; ".join(lines), unsafe_allow_html=True)
                if parts:
                    chart_data = pd.concat(parts, ignore_index=True)
                    st.altair_chart(
                        curve_chart(chart_data, metric, days, show_band, y_max=y_max, height=230, x_max=max_days),
                        width="stretch",
                    )
                else:
                    st.info("This movement has no estimable series for either direction.")
    st.caption(
        "The three charts share the same axes. Blue follows the first site in each title toward "
        "the second. Orange reverses the roles. Pink and amber dashed lines mark 5% and 10%."
    )

    st.subheader(f"All {len(results)} directed results")
    display = results[
        ["Transfer", "Mean error (%)", "P90 error (%)", "Days to <=10%", "Days to <=5%",
         "Shared dates", "Windows", "Tested up to (days)", "Status"]
    ].copy()
    for column in ["Days to <=10%", "Days to <=5%"]:
        display[column] = display[column].map(days_text)
    # A missing series has no first-crossing test, so keep that distinct.
    missing_series = results["Tested up to (days)"].isna()
    display.loc[missing_series, ["Days to <=10%", "Days to <=5%"]] = "Unavailable"
    st.dataframe(
        display, hide_index=True, width="stretch",
        column_config={
            "Mean error (%)": st.column_config.NumberColumn(format="%.2f"),
            "P90 error (%)": st.column_config.NumberColumn(format="%.2f"),
            "Shared dates": st.column_config.NumberColumn(format="%d"),
            "Windows": st.column_config.NumberColumn(format="%d"),
            "Tested up to (days)": st.column_config.NumberColumn(format="%d"),
        },
    )
    st.caption(
        f"Crossing days use {metric_label.lower()}. Not reached means the target was missed "
        "throughout that pair's tested range. Unavailable means no valid result exists for this selection."
    )
    st.info(
        "The reverse transfer predicts a different target. A lower A → B error describes that "
        "directed task. Use the reference ranking for the same fixed target when choosing a reference site."
    )
    export = results.copy()
    export["Measure"] = measure_data.iloc[0]["Measure"]
    export["Decision standard"] = metric_label
    export["Target error (%)"] = threshold
    st.download_button(
        "Download all directed comparisons", export.to_csv(index=False).encode("utf-8"),
        "aadt_all_directed_pairs.csv", "text/csv", key="aadt_download_pairs",
    )


def render_movements(pair_data: pd.DataFrame, days: int, metric: str, metric_label: str) -> None:
    st.subheader("Minimum Count Duration by Movement")
    st.write(
        f"Both thresholds below use **{metric_label.lower()}** for the selected reference and target. "
        "Direction totals, turn totals, and individual direction-by-turn movements are evaluated separately."
    )
    table = movement_table(pair_data, days, metric)
    if table.empty:
        st.info("This site pair has no estimable direction or turning-movement results.")
        return
    cards = st.columns(3)
    cards[0].metric("Movements available", str(len(table)))
    cards[1].metric("Reach <=10% in the tested range", f"{table['Days to <=10%'].notna().sum()} / {len(table)}")
    cards[2].metric("Reach <=5% in the tested range", f"{table['Days to <=5%'].notna().sum()} / {len(table)}")
    tab_specs = [
        ("🧭 Direction totals", "Direction total"),
        ("↪ Turn totals", "Turn total"),
        ("🔀 Direction × turn", "Direction and turn"),
    ]
    for tab, (_, level) in zip(st.tabs([name for name, _ in tab_specs]), tab_specs):
        with tab:
            subset = table.loc[table["Level"].eq(level)].copy()
            if subset.empty:
                st.info("No estimable movements are available in this group.")
                continue
            st.altair_chart(movement_map(subset), width="stretch")
            display = subset.drop(columns=["Level", "Selected error (%)"]).copy()
            for column in ["Days to <=10%", "Days to <=5%"]:
                display[column] = display[column].map(days_text)
            st.dataframe(
                display, hide_index=True, width="stretch",
                column_config={
                    "Actual target AADT": st.column_config.NumberColumn(format="%.1f"),
                    "Mean error (%)": st.column_config.NumberColumn(format="%.2f"),
                    "P90 error (%)": st.column_config.NumberColumn(format="%.2f"),
                },
            )
    st.caption(
        f"Mean and P90 errors in the table describe {days}-day counts. First-crossing days "
        "come from the full available curve. Cell colors indicate count-duration ranges. "
        "Gray cells show the tested upper limit for unreached targets, such as >90d. "
        "The table gives the tested limit for every movement. Low-volume movements can have large percentage errors. "
        "Movements without an estimable series are excluded, including unavailable U-turns."
    )
    export = table.copy()
    export["Reference"] = pair_data.iloc[0]["Reference_Location"]
    export["Target"] = pair_data.iloc[0]["Target_Location"]
    export["Count days"] = days
    export["Decision standard"] = metric_label
    st.download_button(
        "Download movement thresholds", export.to_csv(index=False).encode("utf-8"),
        "aadt_movement_thresholds.csv", "text/csv", key="aadt_download_movements",
    )


def render_daily_example(reference: str, target: str, measure: str, days: int) -> None:
    try:
        paired = shared_daily_counts(load_daily_counts(), reference, target, measure)
    except (FileNotFoundError, ValueError, KeyError, ImportError, OSError) as error:
        st.warning(f"The daily example is unavailable. {error}")
        return
    starts = possible_count_starts(paired, days)
    if not starts:
        st.info("No uninterrupted count window exists for this selection.")
        return
    start_column, view_column = st.columns([1, 1.3])
    with start_column:
        start = st.selectbox(
            "Count starts on", starts,
            format_func=lambda value: value.strftime("%Y-%m-%d"),
            key=f"aadt_start_{reference}_{target}_{measure}_{days}",
            help="Each available start begins a complete consecutive count of the selected duration.",
        )
    with view_column:
        view = st.radio(
            "Evaluation dates", ["Next 30 valid dates", "All dates outside the count"],
            key="aadt_daily_view", horizontal=True,
        )
    end = start + pd.Timedelta(days=days - 1)
    calibration = paired.loc[start:end]
    ratio = calibration["Actual"].sum() / calibration["Reference"].sum()
    predicted = paired.assign(Predicted=paired["Reference"] * ratio)
    evaluation = predicted.drop(index=calibration.index)
    if view == "Next 30 valid dates":
        displayed = evaluation.loc[evaluation.index > end].head(30)
    else:
        displayed = evaluation
    st.caption(
        f"Count period {start:%Y-%m-%d} to {end:%Y-%m-%d}. "
        f"Predicted daily traffic = reference daily traffic × {ratio:.4f}. "
        "Only dates outside the selected count are compared in this example."
    )
    actual_aadt = paired["Actual"].mean()
    selected_aadt = predicted["Predicted"].mean()
    if actual_aadt > 0:
        selected_error = abs(selected_aadt - actual_aadt) / actual_aadt * 100
        st.caption(
            f"This start estimates AADT at {selected_aadt:,.1f} vehicles/day. "
            f"Actual target AADT is {actual_aadt:,.1f} vehicles/day. "
            f"The selected-window AADT error is {selected_error:.2f}%."
        )
    if displayed.empty:
        st.info("No evaluation dates exist for this view. Select all dates outside the count.")
        return
    st.altair_chart(daily_prediction_chart(displayed), width="stretch")
    errors = displayed["Predicted"] - displayed["Actual"]
    cards = st.columns(3)
    cards[0].metric("Dates shown", len(displayed))
    cards[1].metric("Daily MAE", f"{errors.abs().mean():,.1f} vehicles")
    cards[2].metric("Daily signed bias", f"{errors.mean():+,.1f} vehicles")
    st.caption(
        "Positive signed bias indicates overprediction. Negative bias indicates underprediction. "
        "The shaded gap shows daily error for this one start. The AADT curve summarizes every tested start."
    )


def render_evidence(
    measure_data: pd.DataFrame, reference: str, target: str, measure: str,
    days: int, metric: str, metric_label: str, codes: dict[str, str],
) -> None:
    curve = get_curve(measure_data, reference, target).copy()
    if curve.empty:
        st.info("No error curve is available for this selected transfer.")
        return
    curve["Transfer"] = f"{codes[reference]} → {codes[target]}"
    st.subheader("Actual and Estimated AADT Across Count Durations")
    st.altair_chart(aadt_duration_chart(curve, days), width="stretch")
    st.caption(
        "Blue is the actual target AADT on the shared valid dates. Orange is the mean estimated "
        "AADT across every available start at each count duration. The vertical marker shows "
        "your selected duration. Values are in vehicles per day. The y-axis is zoomed "
        "around the displayed AADT values."
    )
    row = duration_row(curve, days)
    if row is not None:
        st.subheader(f"AADT Comparison for {days}-Day Counts")
        left, right = st.columns([1.3, 1])
        actual = float(row["Actual_Target_AADT"])
        estimated = float(row["Mean_Estimated_Target_AADT"])
        with left:
            st.altair_chart(comparison_bars(actual, estimated), width="stretch")
        with right:
            st.metric("Actual target AADT", f"{actual:,.1f} vehicles/day")
            st.metric("Mean estimated AADT", f"{estimated:,.1f} vehicles/day")
            st.caption(
                f"Difference of the two means {estimated - actual:+,.1f} vehicles/day "
                f"({(estimated - actual) / actual * 100:+.2f}%). "
                f"Mean absolute window error {row['Mean_Error']:.2f}%. "
                "High and low estimates can cancel when estimates are averaged first."
            )
        st.caption(
            f"Both AADT values use {int(row['Shared_Valid_Dates'])} shared valid dates. "
            f"The orange bar averages estimates across {int(row['Calibration_Windows'])} "
            f"different {days}-day calibration windows."
        )
    st.subheader("Daily Actual and Predicted Traffic")
    st.write("Select the count's start date below to inspect its daily predictions.")
    render_daily_example(reference, target, measure, days)
    st.subheader("AADT Estimation Error by Count Duration")
    st.altair_chart(curve_chart(curve, metric, days, show_band=True, height=360), width="stretch")
    st.caption(
        f"Blue shows {metric_label.lower()}. Teal shows the P10–P90 starting-window range. "
        "The legend above the plot identifies the pink 5% error line and amber 10% error line. "
        "Narrower spread indicates less sensitivity to the count's starting date."
    )
    st.download_button(
        "Download this transfer's error curve", curve.to_csv(index=False).encode("utf-8"),
        "aadt_selected_error_curve.csv", "text/csv", key="aadt_download_curve",
    )


def render_method(metric_label: str) -> None:
    st.subheader("Scale-Factor Model for AADT Estimation")
    st.markdown(
        "A **reference intersection** supplies the long-term daily pattern. A **target intersection** "
        "supplies a short simultaneous count. Each **direction** or **turning movement** receives "
        "its own **scale factor**. The target's remaining data is available for **retrospective validation**."
    )
    st.markdown("**Estimate the short-period ratio.**")
    st.latex(r"c_{A\rightarrow B,W}=\frac{\sum_{t\in W}B_t}{\sum_{t\in W}A_t}")
    st.markdown("**Transfer the daily reference pattern.**")
    st.latex(r"\widehat B_t=c_{A\rightarrow B,W}A_t")
    st.markdown("**Average over the same shared valid dates.**")
    st.latex(
        r"\mathrm{AADT}_B=\frac{1}{|S|}\sum_{t\in S}B_t,\qquad"
        r"\widehat{\mathrm{AADT}}_B=\frac{1}{|S|}\sum_{t\in S}\widehat B_t"
    )
    st.markdown("**Calculate one AADT error for each possible start date.**")
    st.latex(
        r"e_W=100\frac{|\widehat{\mathrm{AADT}}_B-\mathrm{AADT}_B|}{\mathrm{AADT}_B}"
    )
    st.markdown(
        "**W** is one consecutive **calibration window**. **S** contains all **shared valid local dates** "
        "for the two intersections, including the calibration dates. **AADT** is measured in "
        "**vehicles per day**. Summing annual traffic and dividing by the number of included "
        "dates gives this daily average. The **annual benchmark** uses **S**, while the "
        "**daily comparison** evaluates dates outside **W**."
    )
    definitions = [
        ("Mean error", "Average **absolute AADT percentage error** across the tested starts."),
        ("P90 error", "The **empirical 90th percentile**. About 90% of tested starts have an error at or below this value."),
        ("P10–P90 spread", "The **middle 80%** of starting-window errors. Its width describes **start-date sensitivity**."),
        ("First crossing", "The **first tested duration** meeting the target. Later durations can rise above it again."),
        ("Shared valid dates", "Local dates with accepted **complete data at both intersections**. Their count is used in both **AADT denominators**."),
        ("Starting windows", "Eligible **consecutive counts** of the selected length. **Overlapping windows** are dependent test cases."),
    ]
    glossary_rows = ["| Statistic | Interpretation |", "| --- | --- |"]
    glossary_rows.extend(f"| **{term}** | {meaning} |" for term, meaning in definitions)
    st.markdown("\n".join(glossary_rows))
    st.caption(f"The current decision standard is {metric_label.lower()}. Both 5% and 10% crossings use that standard.")

    with st.expander("Why exchanging A and B can change percentage error"):
        st.markdown(
            "When both window totals are positive and the same dates are used, the two "
            "**calibration ratios** are **reciprocal**. Their **percentage errors** have different "
            "**target denominators**, so their magnitudes can differ even on identical dates."
        )
        st.latex(
            r"q_W=\frac{c_{A\rightarrow B,W}\,\mathrm{AADT}_A}{\mathrm{AADT}_B},\qquad"
            r"e_{A\rightarrow B}=100|q_W-1|,\qquad"
            r"e_{B\rightarrow A}=100|q_W^{-1}-1|"
        )
        st.write(
            "The reciprocal expression requires positive totals at both sites. Zero-reference "
            "windows are excluded and can change the available test set. Compare alternative "
            "references for a fixed target when making a collection recommendation."
        )

    with st.expander("Data rules and interpretation"):
        st.markdown(
            '- Daily examples reuse `Project2_data/cleaned_data/` through the team loader.\n'
            '- The analysis uses records with `Quality_Flag == "Valid"` and accepted complete local days.\n'
            '- Calibration windows contain consecutive calendar dates and a positive reference sum.\n'
            '- Each pair uses its own shared valid dates. Target benchmark AADT can change between pairs.\n'
            '- The generated curve CSV determines the available durations. A missing result stays unavailable.\n'
            '- Percentage errors for low-volume movements need to be read alongside actual traffic volume.\n'
            '- Results describe the monitored intersections and the available year. Overlapping windows provide empirical sensitivity to the starting date.'
        )
        st.caption(
            "Thresholds on this page are calculated from the displayed curves, so a separate "
            "threshold-summary CSV cannot put the charts and recommendation out of sync."
        )


def main() -> None:
    css()
    page_header(
        "AADT · Directions and turns", "AADT Estimation by Direction and Turning Movement",
        "Compare reference intersections and count durations to estimate annual average "
        "daily traffic for each direction and turning movement.",
    )
    try:
        file_info = CURVES_FILE.stat()
        data = load_results(str(CURVES_FILE), file_info.st_mtime_ns, file_info.st_size)
    except FileNotFoundError:
        st.error("The generated movement error-curve file is missing.")
        st.code("python3 Project2_data/analysis/generate_movement_results.py", language="bash")
        st.stop()
    except (ValueError, OSError) as error:
        st.error(f"The movement results could not be read. {error}")
        st.stop()

    found = set(data["Reference_Location"]).union(data["Target_Location"])
    sites = [name for name in SITE_ORDER if name in found] + sorted(found - set(SITE_ORDER))
    if len(sites) < 2:
        st.error("At least two intersections are required for transfer analysis.")
        st.stop()
    codes = {name: chr(65 + index) for index, name in enumerate(sites)}
    reference, target, measure, days, threshold, standard, show_band = sidebar(data, sites, codes)
    metric = METRICS[standard]
    metric_label = "Mean error" if metric == "Mean_Error" else "P90 error"
    measure_data = data.loc[data["Measure"].eq(measure)].copy()
    pair_data = data.loc[
        data["Reference_Location"].eq(reference) & data["Target_Location"].eq(target)
    ]
    results = transfer_summary(measure_data, days, metric, threshold, sites, codes)
    st.markdown(
        f'<div class="aadt-key"><strong>{escape(codes[reference])} → {escape(codes[target])}</strong>'
        f' &nbsp; {escape(reference)} → {escape(target)}<br>'
        f'{escape(measure)} · {days} counted days · {escape(metric_label)} target ≤{threshold}%</div>',
        unsafe_allow_html=True,
    )
    tabs = st.tabs([
        "📋 Recommendations", "🔄 Intersection pairs", "↪ Directions & turns",
        "📈 Actual vs estimated", "🧮 Model",
    ])
    with tabs[0]:
        render_performance_summary(measure_data, results, target, measure, days,
                                   metric, metric_label, threshold, sites, codes)
        render_recommendation(measure_data, results, reference, target, measure, days,
                              metric, metric_label, threshold, sites, codes)
    with tabs[1]:
        render_symmetry(measure_data, results, days, metric, metric_label,
                        threshold, sites, codes, show_band)
    with tabs[2]:
        render_movements(pair_data, days, metric, metric_label)
    with tabs[3]:
        render_evidence(measure_data, reference, target, measure, days, metric, metric_label, codes)
    with tabs[4]:
        render_method(metric_label)


main()
