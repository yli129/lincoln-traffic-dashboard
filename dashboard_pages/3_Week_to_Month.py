"""Function 3 Streamlit page: estimate a monthly total from seven days."""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPO_ROOT / "Project2_data"
SRC_DIR = PROJECT_ROOT / "src"
CLEANED_DATA_DIR = PROJECT_ROOT / "cleaned_data"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from week_to_month import WEEK_BLOCKS, build_week_to_month_results  # noqa: E402


BLUE = "#17658a"
ORANGE = "#e57843"
TEAL = "#197d77"
PALE_TEAL = "#eaf6f4"
WEEK_ORDER = [label for _, _, label in WEEK_BLOCKS]


def add_styles() -> None:
    st.markdown(
        """
        <style>
        .wm-hero {padding:34px 38px; border-radius:0 0 22px 22px;
          background:linear-gradient(120deg,#0e4264,#17738a); color:white;
          margin:-1rem 0 1.5rem; box-shadow:0 14px 28px rgba(14,66,100,.13)}
        .wm-hero .kicker {font-size:13px;font-weight:800;letter-spacing:.12em;
          opacity:.8;margin-bottom:10px}.wm-hero h1{font-size:42px;line-height:1.12;
          margin:0 0 14px}.wm-hero p{font-size:17px;line-height:1.55;margin:0;max-width:1050px}
        .wm-callout {padding:18px 22px;border-radius:12px;background:#eef8f7;
          border:1px solid #cfe6e2;border-left:6px solid #197d77;margin:8px 0 18px}
        .wm-callout strong{font-size:21px;color:#163f4d}.wm-callout p{margin:7px 0 0;color:#415b66}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Analyzing complete valid months...")
def load_results():
    return build_week_to_month_results(CLEANED_DATA_DIR)


def week_short(label: str) -> str:
    return label.split(" (", 1)[0]


def percent_text(value: float) -> str:
    return "Unavailable" if pd.isna(value) else f"{value:.2f}%"


def actual_estimate_chart(row: pd.Series) -> alt.Chart:
    frame = pd.DataFrame(
        {
            "Series": ["Actual monthly total", "Estimated monthly total"],
            "Vehicles": [row["Actual_Month"], row["Estimated_Month"]],
        }
    )
    return (
        alt.Chart(frame)
        .mark_bar(size=90, cornerRadiusTopLeft=7, cornerRadiusTopRight=7)
        .encode(
            x=alt.X("Series:N", title=None, sort=frame["Series"].tolist()),
            y=alt.Y("Vehicles:Q", title="Vehicles in month"),
            color=alt.Color(
                "Series:N",
                title=None,
                scale=alt.Scale(
                    domain=frame["Series"].tolist(), range=[BLUE, ORANGE]
                ),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Series:N", title="Value"),
                alt.Tooltip("Vehicles:Q", title="Vehicles", format=",.0f"),
            ],
        )
        .properties(height=330)
    )


def render() -> None:
    add_styles()
    st.markdown(
        """
        <div class="wm-hero">
          <div class="kicker">FUNCTION 3 · WEEK → MONTH</div>
          <h1>Monthly Traffic Estimation from a Seven-Day Count</h1>
          <p>Compare four possible seven-day collection periods and identify
          which part of a month gives the most accurate monthly estimate.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        results = load_results()
    except Exception as exc:
        st.error(f"Week-to-month analysis could not be loaded: {exc}")
        st.info(
            "Check that the cleaned CSV files are in "
            "Project2_data/cleaned_data and contain valid Lights rows."
        )
        st.stop()

    detail, summary, quality, daily = (
        results.detail,
        results.summary,
        results.quality,
        results.daily,
    )

    st.sidebar.markdown("### Week-to-Month settings")
    intersections = sorted(summary["Intersection"].unique())
    intersection = st.sidebar.selectbox("Intersection", intersections)
    measures = [
        item
        for item in ["Total", "Right", "Thru", "Left", "U-Turn"]
        if item in summary.loc[summary["Intersection"].eq(intersection), "Measure"].unique()
    ]
    measure = st.sidebar.selectbox("Traffic measure", measures)

    selected_summary = summary.loc[
        summary["Intersection"].eq(intersection)
        & summary["Measure"].eq(measure)
    ].copy()
    selected_summary["Sample_Week"] = pd.Categorical(
        selected_summary["Sample_Week"], WEEK_ORDER, ordered=True
    )
    selected_summary = selected_summary.sort_values("Sample_Week")

    months = sorted(
        detail.loc[
            detail["Intersection"].eq(intersection)
            & detail["Measure"].eq(measure),
            "Month",
        ].unique()
    )
    month = st.sidebar.selectbox("Complete month", months)
    week = st.sidebar.selectbox(
        "Seven-day sample", WEEK_ORDER, format_func=week_short
    )
    ## 
    valid_summary = selected_summary.dropna(subset=["MAPE"])

    if valid_summary.empty:
        st.warning(
            f"No MAPE is available for {measure} at {intersection}. "
            "The observed monthly traffic volume is zero, so "
            "percentage error cannot be calculated."
        )
        st.info(
            "Please select another traffic measure or another intersection."
        )
        return

    selected_summary = valid_summary
    best = selected_summary.loc[selected_summary["MAPE"].idxmin()]
    bias = float(best["Mean_Percent_Error"])
    bias_words = "overestimation" if bias > 0 else "underestimation"
    if abs(bias) < 0.05:
        bias_words = "almost no average bias"
    else:
        bias_words = f"{abs(bias):.2f}% average {bias_words}"

    st.markdown(
        f"""
        <div class="wm-callout">
          <strong>Recommended collection period: {week_short(str(best['Sample_Week']))}</strong>
          <p>For <b>{intersection}</b> and <b>{measure}</b>, this period has the
          lowest observed MAPE, <b>{best['MAPE']:.2f}%</b>, across
          {int(best['Months_Analyzed'])} complete month(s), with {bias_words}.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recommended week", week_short(str(best["Sample_Week"])))
    c2.metric("Typical error (MAPE)", f"{best['MAPE']:.2f}%")
    c3.metric("Months tested", int(best["Months_Analyzed"]))
    qrow = quality.loc[quality["Intersection"].eq(intersection)].iloc[0]
    c4.metric("Complete valid dates", int(qrow["Valid_Dates"]))

    estimate_tab, compare_tab, sites_tab, model_tab = st.tabs(
        ["🗓 Estimate one month", "📊 Compare sample weeks", "🔁 All intersections", "🧮 Model"]
    )

    with estimate_tab:
        chosen = detail.loc[
            detail["Intersection"].eq(intersection)
            & detail["Measure"].eq(measure)
            & detail["Month"].eq(month)
            & detail["Sample_Week"].eq(week)
        ].iloc[0]

        st.subheader(f"{month}: {week_short(week)} estimate")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Seven-day count", f"{chosen['Sample_Count']:,.0f}")
        k2.metric("Estimated month", f"{chosen['Estimated_Month']:,.0f}")
        k3.metric("Actual month", f"{chosen['Actual_Month']:,.0f}")
        k4.metric(
            "Absolute percent error",
            percent_text(float(chosen["Absolute_Percent_Error"])),
        )

        left, right = st.columns([1.08, 1])
        with left:
            st.altair_chart(actual_estimate_chart(chosen), use_container_width=True)
        with right:
            selected_daily = daily.loc[
                daily["Intersection"].eq(intersection)
                & daily["Measure"].eq(measure)
                & daily["Date"].dt.strftime("%Y-%m").eq(month)
            ].copy()
            selected_daily["Day"] = selected_daily["Date"].dt.day
            selected_daily["Period"] = "Other dates"
            selected_daily.loc[
                selected_daily["Day"].between(
                    int(chosen["Start_Day"]), int(chosen["End_Day"])
                ),
                "Period",
            ] = "Selected seven days"
            daily_chart = (
                alt.Chart(selected_daily)
                .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
                .encode(
                    x=alt.X("Day:O", title="Day of month"),
                    y=alt.Y("Daily_Volume:Q", title="Vehicles per day"),
                    color=alt.Color(
                        "Period:N",
                        title=None,
                        scale=alt.Scale(
                            domain=["Selected seven days", "Other dates"],
                            range=[TEAL, "#d9e1e7"],
                        ),
                        legend=alt.Legend(orient="top"),
                    ),
                    tooltip=[
                        alt.Tooltip("Date:T", title="Date", format="%b %d, %Y"),
                        alt.Tooltip("Daily_Volume:Q", title="Vehicles", format=",.0f"),
                    ],
                )
                .properties(height=330)
            )
            st.altair_chart(daily_chart, use_container_width=True)

        st.caption(
            "The estimate equals the selected seven-day total multiplied by 4. "
            "The actual value uses every valid date in the complete calendar month."
        )

    with compare_tab:
        st.subheader("Which seven-day period performs best?")
        chart_data = selected_summary.copy()
        chart_data["Display_Week"] = chart_data["Sample_Week"].astype(str).map(week_short)
        chart_data["Recommendation"] = chart_data["Sample_Week"].astype(str).eq(
            str(best["Sample_Week"])
        ).map({True: "Recommended", False: "Other periods"})
        chart = (
            alt.Chart(chart_data)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Display_Week:N", title=None, sort=["Week 1", "Week 2", "Week 3", "Week 4"]),
                y=alt.Y("MAPE:Q", title="Mean absolute percentage error (%)"),
                color=alt.Color(
                    "Recommendation:N",
                    title=None,
                    scale=alt.Scale(
                        domain=["Recommended", "Other periods"],
                        range=[TEAL, "#b9c7d1"],
                    ),
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=[
                    alt.Tooltip("Display_Week:N", title="Sample"),
                    alt.Tooltip("MAPE:Q", title="MAPE", format=".2f"),
                    alt.Tooltip("Mean_Percent_Error:Q", title="Mean bias", format="+.2f"),
                    alt.Tooltip("Months_Analyzed:Q", title="Months", format=".0f"),
                ],
            )
            .properties(height=380)
        )
        st.altair_chart(chart, use_container_width=True)

        table = selected_summary[
            ["Sample_Week", "MAPE", "Mean_Percent_Error", "Mean_Error_Vehicles", "Months_Analyzed"]
        ].copy()
        table["Sample_Week"] = table["Sample_Week"].astype(str).map(week_short)
        table.columns = [
            "Sample period",
            "MAPE (%)",
            "Mean bias (%)",
            "Mean error (vehicles)",
            "Months analyzed",
        ]
        st.dataframe(
            table.style.format(
                {
                    "MAPE (%)": "{:.2f}",
                    "Mean bias (%)": "{:+.2f}",
                    "Mean error (vehicles)": "{:+,.0f}",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

    with sites_tab:
        st.subheader(f"{measure}: comparison across intersections")
        comparison = summary.loc[summary["Measure"].eq(measure)].copy()
        comparison["Sample period"] = comparison["Sample_Week"].map(week_short)
        heatmap = (
            alt.Chart(comparison)
            .mark_rect(cornerRadius=4)
            .encode(
                x=alt.X("Sample period:N", title=None, sort=["Week 1", "Week 2", "Week 3", "Week 4"]),
                y=alt.Y("Intersection:N", title=None),
                color=alt.Color(
                    "MAPE:Q",
                    title="MAPE (%)",
                    scale=alt.Scale(scheme="tealblues", reverse=True),
                ),
                tooltip=[
                    "Intersection:N",
                    "Sample period:N",
                    alt.Tooltip("MAPE:Q", format=".2f"),
                    alt.Tooltip("Mean_Percent_Error:Q", title="Mean bias", format="+.2f"),
                ],
            )
            .properties(height=max(180, 72 * len(intersections)))
        )
        labels = heatmap.mark_text(fontWeight="bold").encode(
            text=alt.Text("MAPE:Q", format=".1f"), color=alt.value("#183746")
        )
        st.altair_chart(heatmap + labels, use_container_width=True)

        recommendations = (
            comparison.sort_values("MAPE")
            .groupby("Intersection", as_index=False)
            .first()[["Intersection", "Sample period", "MAPE", "Mean_Percent_Error", "Months_Analyzed"]]
        )
        recommendations.columns = [
            "Intersection",
            "Recommended period",
            "MAPE (%)",
            "Mean bias (%)",
            "Months analyzed",
        ]
        st.dataframe(
            recommendations.style.format(
                {"MAPE (%)": "{:.2f}", "Mean bias (%)": "{:+.2f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )

    with model_tab:
        st.subheader("How the week-to-month estimate works")
        st.markdown(
            """
            **1. Data selection.** The page reads only `Project2_data/cleaned_data`.
            It keeps the **Lights** section and records with **Quality_Flag = Valid**.
            A date is used only when all expected 15-minute intervals are present.

            **2. Complete-month test.** A month is tested only when every calendar
            date in that month is available. Four fixed seven-day samples are tested:
            days 1–7, 8–14, 15–21, and 22–28.

            **3. Monthly estimate.** For each sample period,
            """
        )
        st.latex(r"\widehat{M}=4\sum_{d\in W}V_d")
        st.markdown("The signed percentage error for one month is")
        st.latex(r"e=100\frac{\widehat{M}-M}{M}")
        st.markdown(
            """
            **4. Recommendation.** MAPE is the average absolute percentage error
            across all complete months. The recommended sample period is the one
            with the smallest observed MAPE.

            The multiplier 4 follows the supplied Function 3 method. Because a
            calendar month has 28–31 days, this method can have systematic bias;
            the dashboard reports that bias instead of hiding it.
            """
        )

        st.download_button(
            "Download detailed week-to-month results",
            detail.to_csv(index=False).encode("utf-8"),
            file_name="week_to_month_detailed_results.csv",
            mime="text/csv",
        )


render()

