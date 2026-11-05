"""Plot the run-score CSVs written by evaluate_runs.py.

Each CSV becomes one PNG with three panels, one bar per run (best rank on top):
  - PCK@0.1 and PCK@0.2 (higher is better)
  - MPJPE and median joint error in pixels (lower is better)
  - Detection rate and correct-person rate (higher is better)

What each metric means (GT = ground truth, the joints clicked in label_frames.py):
  - PCK@0.1 (Percentage of Correct Keypoints): fraction of labeled joints where
    the model's joint is within 0.1 x torso length of the GT click. Torso length
    is the distance from the shoulder midpoint to the hip midpoint on that frame.
    A joint the model didn't predict counts as a miss.
  - PCK@0.2: same as PCK@0.1 with a looser threshold of 0.2 x torso length.
  - MPJPE (Mean Per-Joint Position Error): average pixel distance between the
    model's joint and the GT click. Only joints the model predicted are included.
  - Median error: the middle joint error in pixels. Unlike MPJPE, a few frames
    where the model was on the wrong player barely move it.
  - Detection rate: fraction of labeled frames where the run found any pose.
  - Correct-person rate: fraction of labeled frames where the skeleton was on
    the labeled player (median joint error within 0.5 x torso length).

Examples:
  python3 plot_run_scores.py
  python3 plot_run_scores.py evaluation/run_scores_3672TrackingCropped.csv --show
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib
import pandas as pd

cwd = Path.cwd()
evaluationPath = cwd / "evaluation"

REQUIRED_COLUMNS = {
    "rank",
    "run_id",
    "model_version",
    "mpjpe_px",
    "pck_0_1",
    "pck_0_2",
    "detection_rate",
}

def _legend_kwargs(n_runs: int) -> dict:
    """Place legends under the x-axis label. Short charts need more relative offset."""
    # Axes-fraction y: more negative = further below the panel.
    y = -0.35 if n_runs <= 2 else -0.18
    return {
        "loc": "upper center",
        "bbox_to_anchor": (0.5, y),
        "ncol": 2,
        "fontsize": 8,
        "frameon": True,
    }


def _run_label(row) -> str:
    """Run id plus the settings tag, wrapped on underscores so long tags stay readable."""
    tag = str(row["model_version"])
    tag_parts = tag.split("_")
    wrapped = textwrap.wrap(" ".join(tag_parts), width=28)
    label = f"run {row['run_id']}\n" + "\n".join(line.replace(" ", "_") for line in wrapped)
    # Runs recorded before main.py saved settings only stored the bare model name.
    if len(tag_parts) == 1:
        label += "\n(settings not recorded)"
    return label


def _annotate_bars(ax, bars, fmt: str):
    for bar in bars:
        width = bar.get_width()
        if pd.isna(width):
            continue
        ax.annotate(
            fmt.format(width),
            (width, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )


def plot_scores(csv_path: Path, output_dir: Path, show: bool) -> Path:
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise SystemExit(f"{csv_path} is missing columns: {sorted(missing)}")
    if df.empty:
        raise SystemExit(f"{csv_path} has no runs to plot.")

    # Rank 1 is plotted at the top of each panel.
    df = df.sort_values("rank", ascending=False).reset_index(drop=True)
    labels = [_run_label(row) for _, row in df.iterrows()]
    positions = range(len(df))

    label_lines = max(label.count("\n") + 1 for label in labels)
    # Extra height for the figure title, long y labels, and legends below each panel.
    fig_height = max(5.0, len(df) * (0.4 + 0.2 * label_lines) + 2.8)
    fig, (ax_pck, ax_err, ax_det) = plt.subplots(
        1,
        3,
        figsize=(16, fig_height),
        sharey=True,
        gridspec_kw={"width_ratios": [1.3, 1, 1]},
    )

    bar_height = 0.38
    pck_01 = ax_pck.barh(
        [p + bar_height / 2 for p in positions], df["pck_0_1"], height=bar_height, label="PCK@0.1"
    )
    pck_02 = ax_pck.barh(
        [p - bar_height / 2 for p in positions], df["pck_0_2"], height=bar_height, label="PCK@0.2"
    )
    _annotate_bars(ax_pck, pck_01, "{:.2f}")
    _annotate_bars(ax_pck, pck_02, "{:.2f}")
    ax_pck.set_xlim(0, 1.12)
    ax_pck.set_title("PCK (higher is better)", pad=10)
    ax_pck.set_xlabel("Fraction of labeled joints within threshold")
    legend_kwargs = _legend_kwargs(len(df))
    ax_pck.legend(**legend_kwargs)

    has_median = "median_error_px" in df
    err_offset = bar_height / 2 if has_median else 0
    err_height = bar_height if has_median else 0.6
    err_bars = ax_err.barh(
        [p + err_offset for p in positions], df["mpjpe_px"], height=err_height,
        color="tab:red", label="Mean (MPJPE)",
    )
    _annotate_bars(ax_err, err_bars, "{:.1f} px")
    max_err = df["mpjpe_px"].max()
    if has_median:
        median_bars = ax_err.barh(
            [p - err_offset for p in positions], df["median_error_px"], height=err_height,
            color="tab:orange", label="Median",
        )
        _annotate_bars(ax_err, median_bars, "{:.1f} px")
        ax_err.legend(**legend_kwargs)
        max_err = max(max_err, df["median_error_px"].max())
    if pd.notna(max_err) and max_err > 0:
        ax_err.set_xlim(0, max_err * 1.2)
    ax_err.set_title("Joint error (lower is better)", pad=10)
    ax_err.set_xlabel("Joint error (pixels)")

    has_correct_person = "correct_person_rate" in df
    det_offset = bar_height / 2 if has_correct_person else 0
    det_height = bar_height if has_correct_person else 0.6
    det_bars = ax_det.barh(
        [p + det_offset for p in positions], df["detection_rate"], height=det_height,
        color="tab:green", label="Detection",
    )
    _annotate_bars(ax_det, det_bars, "{:.2f}")
    if has_correct_person:
        person_bars = ax_det.barh(
            [p - det_offset for p in positions], df["correct_person_rate"], height=det_height,
            color="tab:purple", label="Correct person",
        )
        _annotate_bars(ax_det, person_bars, "{:.2f}")
        ax_det.legend(**legend_kwargs)
    ax_det.set_xlim(0, 1.12)
    ax_det.set_title("Detection / correct person (higher is better)", pad=10)
    ax_det.set_xlabel("Fraction of labeled frames")

    ax_pck.set_yticks(list(positions))
    # Hide tick labels; draw a left-aligned label column (short lines don't leave a left gap).
    ax_pck.set_yticklabels([])
    for ax in (ax_pck, ax_err, ax_det):
        ax.grid(axis="x", alpha=0.3)
    max_label_chars = max(len(line) for label in labels for line in label.split("\n"))
    # Axes-fraction width for the label column (fontsize 8, ~0.012 per character).
    label_col_width = min(0.85, max(0.25, max_label_chars * 0.012))
    for y, text in zip(positions, labels):
        ax_pck.text(
            -label_col_width,
            y,
            text,
            transform=ax_pck.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=8,
            linespacing=1.15,
            clip_on=False,
        )

    labeled_joints = int(df["labeled_joints"].iloc[0]) if "labeled_joints" in df else None
    labeled_frames = int(df["labeled_frames"].iloc[0]) if "labeled_frames" in df else None
    subtitle = ""
    if labeled_joints is not None and labeled_frames is not None:
        subtitle = f" — {labeled_joints} labeled joints across {labeled_frames} frames"
    fig.suptitle(f"{csv_path.stem}{subtitle} (rank 1 at top)", fontsize=12)
    bottom = 0.28 if len(df) <= 2 else 0.18
    # Wide left seed for the hand-drawn labels; whitespace is trimmed on save.
    fig.subplots_adjust(left=0.32, right=0.99, top=0.88, bottom=bottom, wspace=0.18)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{csv_path.stem}.png"
    # Opaque RGB PNG only — no JPEG copy.
    fig.savefig(
        output_path,
        dpi=150,
        facecolor="white",
        edgecolor="none",
        bbox_inches="tight",
        pad_inches=0.2,
    )
    from PIL import Image, ImageChops

    with Image.open(output_path) as img:
        rgb = img.convert("RGB")
        # Trim uniform white borders left after matplotlib's tight bbox.
        bg = Image.new("RGB", rgb.size, (255, 255, 255))
        diff = ImageChops.difference(rgb, bg)
        bbox = diff.getbbox()
        if bbox:
            pad = 12
            left, top, right, bottom_box = bbox
            rgb = rgb.crop((
                max(0, left - pad),
                max(0, top - pad),
                min(rgb.width, right + pad),
                min(rgb.height, bottom_box + pad),
            ))
        rgb.save(output_path, format="PNG")
    print(f"Saved {output_path}")

    if show:
        plt.show()
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Plot run-score CSVs from evaluate_runs.py.")
    parser.add_argument(
        "csv_files",
        nargs="*",
        type=Path,
        help="CSV files to plot (default: every evaluation/run_scores_*.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=evaluationPath,
        help="Folder for the PNG charts (default: evaluation/)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Also open each chart in a window (needs a display)",
    )
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")

    csv_files = args.csv_files or sorted(evaluationPath.glob("run_scores_*.csv"))
    if not csv_files:
        raise SystemExit(f"No run_scores_*.csv files found in {evaluationPath}. Run evaluate_runs.py first.")

    for csv_path in csv_files:
        if not csv_path.exists():
            raise SystemExit(f"CSV not found: {csv_path}")
        plot_scores(csv_path, args.output_dir, args.show)


if __name__ == "__main__":
    main()
