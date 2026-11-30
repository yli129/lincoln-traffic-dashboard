"""
Figures for the Day-to-Week results.

Reads the tables written by day_to_week_recommend.py and draws

    1. reliability class of each vehicle type (share of tested cases)
    2. WAPE by weekday of the one-day count, for all six vehicle types

Nothing is written unless you ask for it.

    python Project2_data/analysis/day_to_week_figures.py                 # show the figures
    python Project2_data/analysis/day_to_week_figures.py --save figures  # also save PDF and PNG
"""
import argparse
from pathlib import Path

import matplotlib

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--save", metavar="FOLDER",
                    help="save the figures (PDF and PNG) in this folder instead of showing them")
args = parser.parse_args()
if args.save:
    matplotlib.use("Agg")        # no window needed when only saving

import matplotlib.pyplot as plt
import pandas as pd

TABLES = Path(__file__).resolve().parents[1] / "outputs" / "day_to_week"

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
INK, INK_SOFT, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK_SOFT, "axes.labelcolor": INK,
    "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})


def finish(fig, name):
    """Save or show a figure, depending on --save."""
    if args.save:
        folder = Path(args.save)
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("saved", folder / f"{name}.pdf")


# ---------------------------------------------------------------------
# Figure 1: reliability class of each vehicle type
# ---------------------------------------------------------------------
def reliability_figure():
    rec = pd.read_csv(TABLES / "recommendation_by_pair.csv")

    order = [   # table name, label in the figure (dashboard order)
        ("All Motor Vehicles", "All motor vehicles"),
        ("Lights", "Light vehicles"),
        ("Single-Unit Trucks", "Single-unit trucks"),
        ("Buses", "Buses"),
        ("Articulated Trucks", "Articulated trucks"),
        ("Motorized Vehicles", "Motorized vehicles"),
    ]
    classes = [   # one hue, dark to light = high to low reliability
        ("High", "#1b4f8c", "white"),
        ("Moderate", "#5b9be0", INK),
        ("Low", "#c3dbf5", INK),
    ]
    min_share_for_label = 6     # narrower segments (in %) get no number

    counts = (rec.groupby(["Section", "Reliability"]).size()
              .unstack(fill_value=0)
              .reindex(columns=[c[0] for c in classes], fill_value=0))

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ypos = list(range(len(order)))[::-1]          # first vehicle type at the top
    for y, (section, label) in zip(ypos, order):
        row = counts.loc[section]
        total = row.sum()
        left = 0.0
        for name, color, text_color in classes:
            share = 100 * row[name] / total
            ax.barh(y, share, left=left, height=0.62, color=color,
                    edgecolor="white", linewidth=1.5)
            if share >= min_share_for_label:
                ax.text(left + share / 2, y, f"{row[name]}", ha="center",
                        va="center", fontsize=8.5, color=text_color)
            left += share
        ax.text(101.5, y, f"n = {total}", va="center", fontsize=8, color=INK_SOFT)

    ax.set_yticks(ypos)
    ax.set_yticklabels([label for _, label in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of tested cases (%); numbers inside the bars are case counts")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=n) for n, c, _ in classes]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    fig.tight_layout()
    finish(fig, "fig_reliability")


# ---------------------------------------------------------------------
# Figure 2: WAPE by weekday, all six vehicle types
# Each point is the mean of the six pair-level WAPEs (reference -> counted),
# for all directions and all turning movements combined.
# ---------------------------------------------------------------------
def weekday_wape_figure():
    metrics = pd.read_csv(TABLES / "weekday_metrics_by_pair.csv")
    case = metrics[(metrics["Direction"] == "Total") & (metrics["Movement"] == "Total")]

    series = [   # fixed colour order; the marker differs too, so colour is never the only cue
        ("All Motor Vehicles", "All motor vehicles", "#257de0", "o"),
        ("Lights", "Light vehicles", "#f47230", "s"),
        ("Single-Unit Trucks", "Single-unit trucks", "#00b894", "^"),
        ("Buses", "Buses", "#f2a600", "D"),
        ("Articulated Trucks", "Articulated trucks", "#ee7fac", "v"),
        ("Motorized Vehicles", "Motorized vehicles*", "#008a17", "X"),
    ]

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = list(range(7))
    for section, label, color, marker in series:
        mean = case[case["Section"] == section].groupby("Day")["WAPE"].mean().reindex(DAYS)
        if section == "Motorized Vehicles":      # very few cases: points only
            ax.plot(x, mean, color=color, marker=marker, linestyle="none", markersize=8,
                    markeredgecolor="white", markeredgewidth=1.0, label=label)
        else:
            ax.plot(x, mean, color=color, marker=marker, linewidth=2, markersize=6,
                    markeredgecolor="white", markeredgewidth=1.0, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(DAYS)
    ax.set_ylim(0, 160)
    ax.set_ylabel("WAPE (%)")
    ax.set_xlabel("Weekday of the one-day count")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              fontsize=8.5)
    ax.text(0.0, -0.30,
            "Light vehicles and all motor vehicles nearly coincide.  "
            "* Only 1 to 2 pairs and 2 to 4 weeks per point, so no line is drawn.",
            transform=ax.transAxes, fontsize=7.5, color=INK_SOFT)
    fig.tight_layout()
    finish(fig, "fig_weekday_wape")


if __name__ == "__main__":
    reliability_figure()
    weekday_wape_figure()
    if not args.save:
        plt.show()
