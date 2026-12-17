"""Four icons for the poster, one per part of Section 4 (Conclusion and Discussion) of the final notebook.

    4.1 Generalizability                 globe
    4.2 Opportunities for improvement    rising bars with an arrow
    4.3 Takeaways for practitioners      gear
    4.4 Takeaways for researchers        magnifying glass

Each icon is a white symbol on a colored circle (colors from src/plots.py MODELS), saved with a
transparent background as PNG (for the poster) and SVG (scalable) in results/poster/icons/.

Usage:
    python scripts/make_poster_icons.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrow, Polygon, Rectangle

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from plots import MODELS   # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "poster" / "icons"
WHITE = "white"
LINE = 0.055                     # line width of the symbols, in icon units (the circle has radius 1)


def new_icon(color):
    """Figure with a colored circle of radius 1 around (0, 0) and no axes."""
    fig, ax = plt.subplots(figsize=(2, 2))
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, color=color))
    return fig, ax


def lw(ax):
    """LINE (icon units) in points, so the line width scales with the figure."""
    fig = ax.figure
    width_points = fig.get_size_inches()[0] * 72
    return LINE / 2.04 * width_points


def globe(ax):
    """4.1 Generalizability: a globe with meridians and parallels."""
    r = 0.58
    kw = {"fill": False, "edgecolor": WHITE, "linewidth": lw(ax)}
    ax.add_patch(Circle((0, 0), r, **kw))
    ax.add_patch(Ellipse((0, 0), r, 2 * r, **kw))               # meridian
    ax.plot([0, 0], [-r, r], color=WHITE, linewidth=lw(ax))
    for y in [-0.5, 0, 0.5]:                                    # parallels
        half = r * np.sqrt(1 - y ** 2)
        ax.plot([-half, half], [y * r, y * r], color=WHITE, linewidth=lw(ax))


def improvement(ax):
    """4.2 Opportunities for improvement: three rising bars and an arrow up and to the right."""
    for x, h in [(-0.5, 0.3), (-0.15, 0.52), (0.2, 0.74)]:
        ax.add_patch(Rectangle((x, -0.58), 0.26, h, color=WHITE))
    ax.add_patch(FancyArrow(-0.55, 0.05, 0.85, 0.48, width=0.07, head_width=0.24, head_length=0.22,
                            length_includes_head=True, color=WHITE))


def gear(ax):
    """4.3 Takeaways for practitioners: a gear with 8 teeth and a hole."""
    teeth, r_out, r_in = 8, 0.62, 0.47
    angles = np.linspace(0, 2 * np.pi, 4 * teeth, endpoint=False) + np.pi / (4 * teeth)
    radii = np.tile([r_out, r_out, r_in, r_in], teeth)
    ax.add_patch(Polygon(np.c_[radii * np.cos(angles), radii * np.sin(angles)], closed=True, color=WHITE))
    ax.add_patch(Circle((0, 0), 0.2, color=ax.patches[0].get_facecolor()))


def magnifier(ax):
    """4.4 Takeaways for researchers: a magnifying glass."""
    center, r = (-0.12, 0.12), 0.36
    ax.add_patch(Circle(center, r, fill=False, edgecolor=WHITE, linewidth=lw(ax) * 1.6))
    direction = np.array([1, -1]) / np.sqrt(2)
    start = np.array(center) + direction * (r + 0.04)
    end = np.array(center) + direction * (r + 0.42)
    ax.plot(*np.c_[start, end], color=WHITE, linewidth=lw(ax) * 3.2, solid_capstyle="round")


ICONS = {
    "4_1_generalizability": (globe, MODELS["replication_clock"]["color"]),
    "4_2_improvement": (improvement, MODELS["twist_2b"]["color"]),
    "4_3_practitioners": (gear, MODELS["twist_2a"]["color"]),
    "4_4_researchers": (magnifier, MODELS["text_few"]["color"]),
}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (draw, color) in ICONS.items():
        fig, ax = new_icon(color)
        draw(ax)
        for suffix, kwargs in [(".png", {"dpi": 300}), (".svg", {})]:
            fig.savefig(OUT_DIR / f"{name}{suffix}", transparent=True, bbox_inches="tight", pad_inches=0, **kwargs)
        plt.close(fig)
        print(f"  {OUT_DIR.relative_to(REPO_ROOT) / name}.png / .svg")


if __name__ == "__main__":
    main()
