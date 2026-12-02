"""Function 4 Streamlit page: daily total to hourly turning movements."""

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

from hourly_movement import MOVEMENTS, build_hourly_movement_results  # noqa: E402


BLUE = "#17658a"
ORANGE = "#e57843"
TEAL = "#197d77"


def add_styles() -> None:
    st.markdown(
        """
        <style>
        .hm-hero{padding:34px 38px;border-radius:0 0 22px 22px;
          background:linear-gradient(120deg,#0e4264,#17738a);color:white;
          margin:-1rem 0 1.5rem;box-shadow:0 14px 28px rgba(14,66,100,.13)}
        .hm-hero .kicker{font-size:13px;font-weight:800;letter-spacing:.12em;
          opacity:.8;margin-bottom:10px}.hm-hero h1{font-size:42px;line-height:1.12;
          margin:0 0 14px}.hm-hero p{font-size:17px;line-height:1.55;margin:0;max-width:1050px}
        .hm-callout{padding:18px 22px;border-radius:12px;background:#eef8f7;
          border:1px solid #cfe6e2;border-left:6px solid #197d77;margin:8px 0 18px}
        .hm-callout strong{font-size:21px;color:#163f4d}.hm-callout p{margin:7px 0 0;color:#415b66}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Testing 1–90 previous-day calibration windows...")
def load_results():
    return build_hourly_movement_results(CLEANED_DATA_DIR, max_days=90)


def render() -> None:
    add_styles()
    st.markdown(
        """
        <div class="hm-hero">
          <div class="kicker">FUNCTION 4 · DAY → HOUR</div>
          <h1>Hourly Turning Movement Estimation</h1>
          <p>Estimate 24 hourly right-, through-, and left-turn volumes from a
          known daily traffic total using pooled percentages from earlier valid days.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        results = load_results()
    except Exception as exc:
        st.error(f"Hourly movement analysis could not be loaded: {exc}")
        st.info(
            "This page requires the project data_loader.py and cleaned files in "
            "Project2_data/cleaned_data."
        )
        st.stop()

    overall, by_movement, quality = (
        results.overall,
        results.by_movement,
        results.quality,
    )
    intersections = sorted(overall["Intersection"].unique())

    st.sidebar.markdown("### Day-to-Hour settings")
    intersection = st.sidebar.selectbox("Intersection", intersections)
    max_available = int(
        overall.loc[overall["Intersection"].eq(intersection), "Calibration_Days"].max()
    )
    calibration_days = st.sidebar.slider(
        "Previous valid days used", 1, max_available, min(14, max_available)
    )
    movement = st.sidebar.selectbox("Turning movement", list(MOVEMENTS))

    site_curve = overall.loc[overall["Intersection"].eq(intersection)].copy()
    selected = site_curve.loc[
        site_curve["Calibration_Days"].eq(calibration_days)
    ].iloc[0]
    best = site_curve.loc[site_curve["WAPE"].idxmin()]
    target_status = "meets" if selected["WAPE"] <= 10 else "does not meet"

    st.markdown(
        f"""
        <div class="hm-callout">
          <strong>Lowest observed overall WAPE: {best['WAPE']:.2f}% using
          {int(best['Calibration_Days'])} previous valid day(s)</strong>
          <p>At the selected {calibration_days}-day window, WAPE is
          <b>{selected['WAPE']:.2f}%</b>, so this result {target_status} the 10% target.
          A longer calibration window is not automatically more accurate.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected-window WAPE", f"{selected['WAPE']:.2f}%")
    c2.metric("Best calibration window", f"{int(best['Calibration_Days'])} days")
    c3.metric("Best observed WAPE", f"{best['WAPE']:.2f}%")
    c4.metric("Test days at selection", int(selected["Test_Days"]))

    overview_tab, movement_tab, comparison_tab, model_tab = st.tabs(
        ["📉 Error by calibration length", "↪ Movement detail", "🔁 Intersections", "🧮 Model"]
    )

    with overview_tab:
        st.subheader("Overall hourly turning movement error")
        rule_data = pd.DataFrame({"Target": [5.0, 10.0], "Label": ["5% target", "10% target"]})
        base = alt.Chart(site_curve).encode(
            x=alt.X("Calibration_Days:Q", title="Previous valid days used", scale=alt.Scale(domain=[1, max_available])),
            y=alt.Y("WAPE:Q", title="Weighted absolute percentage error (%)", scale=alt.Scale(zero=False)),
        )
        line = base.mark_line(color=BLUE, strokeWidth=3).encode(
            tooltip=[
                alt.Tooltip("Calibration_Days:Q", title="Days", format=".0f"),
                alt.Tooltip("WAPE:Q", title="WAPE", format=".2f"),
                alt.Tooltip("Test_Days:Q", title="Test days", format=".0f"),
            ]
        )
        point = (
            base.transform_filter(alt.datum.Calibration_Days == calibration_days)
            .mark_circle(color=ORANGE, size=120)
        )
        rules = (
            alt.Chart(rule_data)
            .mark_rule(strokeDash=[6, 4], strokeWidth=1.6)
            .encode(
                y="Target:Q",
                color=alt.Color(
                    "Label:N",
                    title=None,
                    scale=alt.Scale(domain=["5% target", "10% target"], range=["#cf5366", "#c58725"]),
                    legend=alt.Legend(orient="top"),
                ),
            )
        )
        marker = alt.Chart(pd.DataFrame({"Days": [calibration_days]})).mark_rule(
            color="#7890a0", strokeDash=[2, 4]
        ).encode(x="Days:Q")
        st.altair_chart((line + point + rules + marker).properties(height=420), use_container_width=True)
        st.caption(
            "WAPE pools the absolute error over all 12 movements, 24 hours, and "
            "eligible test dates. Each test date uses only earlier valid dates."
        )

    with movement_tab:
        st.subheader(f"Movement error with {calibration_days} previous valid days")
        movement_slice = by_movement.loc[
            by_movement["Intersection"].eq(intersection)
            & by_movement["Calibration_Days"].eq(calibration_days)
        ].copy()
        movement_slice["Direction"] = movement_slice["Movement"].str.split().str[0]
        chart = (
            alt.Chart(movement_slice)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                y=alt.Y("Movement:N", title=None, sort="-x"),
                x=alt.X("WAPE:Q", title="WAPE (%)"),
                color=alt.Color("Direction:N", title="Approach", legend=alt.Legend(orient="top")),
                tooltip=[
                    "Movement:N",
                    alt.Tooltip("WAPE:Q", format=".2f"),
                    alt.Tooltip("MAE_Vehicles:Q", title="MAE per hour", format=".2f"),
                    alt.Tooltip("Actual_Volume:Q", title="Actual volume", format=",.0f"),
                ],
            )
            .properties(height=460)
        )
        st.altair_chart(chart, use_container_width=True)

        selected_movement = by_movement.loc[
            by_movement["Intersection"].eq(intersection)
            & by_movement["Movement"].eq(movement)
        ]
        movement_line = (
            alt.Chart(selected_movement)
            .mark_line(color=TEAL, strokeWidth=3, point=True)
            .encode(
                x=alt.X("Calibration_Days:Q", title="Previous valid days used"),
                y=alt.Y("WAPE:Q", title=f"{movement} WAPE (%)", scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip("Calibration_Days:Q", title="Days", format=".0f"),
                    alt.Tooltip("WAPE:Q", title="WAPE", format=".2f"),
                ],
            )
            .properties(height=300, title=f"{movement}: sensitivity to calibration length")
        )
        st.altair_chart(movement_line, use_container_width=True)

    with comparison_tab:
        st.subheader(f"All intersections at {calibration_days} previous valid days")
        comparison = overall.loc[
            overall["Calibration_Days"].eq(calibration_days)
        ].copy()
        bars = (
            alt.Chart(comparison)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Intersection:N", title=None, sort="y"),
                y=alt.Y("WAPE:Q", title="Overall WAPE (%)"),
                color=alt.Color("Intersection:N", title=None, legend=None),
                tooltip=[
                    "Intersection:N",
                    alt.Tooltip("WAPE:Q", format=".2f"),
                    alt.Tooltip("MAE_Vehicles:Q", title="MAE per hourly movement", format=".2f"),
                    alt.Tooltip("Test_Days:Q", title="Test days", format=".0f"),
                ],
            )
            .properties(height=380)
        )
        st.altair_chart(bars, use_container_width=True)

        display = comparison[
            ["Intersection", "WAPE", "MAE_Vehicles", "Test_Days", "Hourly_Movement_Observations"]
        ].copy()
        display.columns = [
            "Intersection",
            "WAPE (%)",
            "MAE per hourly movement",
            "Test days",
            "Hourly movement observations",
        ]
        st.dataframe(
            display.style.format(
                {"WAPE (%)": "{:.2f}", "MAE per hourly movement": "{:.2f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )

    with model_tab:
        st.subheader("Pooled-percentage model")
        st.markdown(
            """
            **Scope.** The analysis contains 12 movements: right, through, and
            left turns for four approach directions. U-turns are excluded.

            **Calibration.** For each test day, the model pools observations
            from the previous (N) valid 24-hour dates. No later date is used.
            For movement (m) and hour (h),
            """
        )
        st.latex(r"P_{m,h}=\frac{\sum_{i=1}^{N}V_{i,m,h}}{\sum_{i=1}^{N}T_i}")
        st.markdown("The known daily total for the test date is then distributed as")
        st.latex(r"\widehat{V}_{m,h}=P_{m,h}T_{\mathrm{test}}")
        st.markdown("Overall error is evaluated with")
        st.latex(r"\mathrm{WAPE}=100\frac{\sum|\widehat{V}-V|}{\sum V}")
        st.markdown(
            """
            Only `Project2_data/cleaned_data` is read. The shared data loader
            keeps complete dates whose required records have **Quality_Flag = Valid**.
            The daylight-saving transition dates are omitted from this hourly
            profile because they do not contain exactly 24 local hours.
            """
        )
        st.dataframe(quality, hide_index=True, use_container_width=True)
        st.download_button(
            "Download overall hourly-movement results",
            overall.to_csv(index=False).encode("utf-8"),
            file_name="hourly_movement_wape.csv",
            mime="text/csv",
        )


render()

