"""One consistent figure style for all reports."""
import matplotlib.pyplot as plt

PALETTE = ["#2E5A88", "#D1732A", "#3B8C6E", "#8E5BA8", "#B8434E", "#6B7280", "#C9A227"]
CLASS_COLORS = {"comminuted": "#2E5A88", "greenstick": "#3B8C6E", "oblique": "#D1732A", "spiral": "#8E5BA8",
                "transverse": "#B8434E", "no_fracture": "#6B7280"}
TRAIN_C, VAL_C = "#2E5A88", "#D1732A"


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linestyle": "-", "legend.frameon": False, "font.family": "DejaVu Sans",
    })
