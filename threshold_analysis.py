"""Decision-threshold analysis for the Chest X-Ray Pneumonia classifier.

Reuses ``evaluate.py``'s test-set predictions (``y_true``, ``y_prob``) and
sweeps candidate thresholds to visualise the sensitivity/specificity
trade-off. Two reference points are reported:

- **Clinical candidate:** the threshold that maximises specificity while
  keeping sensitivity >= 0.95 — for a pneumonia *screening* tool, missing
  a pneumonia (false negative) is clinically far more dangerous than a
  false alarm, so the sensitivity floor is non-negotiable.
- **Statistical candidate:** the threshold maximising Youden's J
  (sensitivity + specificity - 1), a purely statistical reference.

Outputs (gitignored):

- ``outputs/threshold_curve.png``      — sensitivity & specificity vs threshold
- ``outputs/threshold_analysis.md``    — candidates + full sweep table

**This script never changes ``config.THRESHOLD``** — it reports the
recommended value and lets the operator decide.

Usage::

    python threshold_analysis.py [--model model/chest_xray_model.keras]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix

import config
from evaluate import load_model, predict_on_test

# Clinical floor: sensitivity below this means too many pneumonias missed.
SENSITIVITY_FLOOR: float = 0.95

# Sweep grid.
SWEEP_START: float = 0.10
SWEEP_STOP: float = 0.90
SWEEP_STEP: float = 0.05


def _rates(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    """Return (sensitivity, specificity) for binary predictions."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return float(sensitivity), float(specificity)


def sweep(
    y_true: np.ndarray, y_prob: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate sensitivity/specificity over the whole threshold grid.

    Returns
    -------
    thresholds, sensitivities, specificities : np.ndarray
        Parallel arrays over the sweep grid.
    """
    thresholds = np.arange(SWEEP_START, SWEEP_STOP + 1e-9, SWEEP_STEP)
    sens: list[float] = []
    spec: list[float] = []
    for t in thresholds:
        s, p = _rates(y_true, (y_prob > t).astype(np.int32))
        sens.append(s)
        spec.append(p)
    return thresholds, np.asarray(sens), np.asarray(spec)


def clinical_candidate(
    thresholds: np.ndarray, sens: np.ndarray, spec: np.ndarray
) -> Optional[int]:
    """Index of the threshold maximising specificity with sens >= floor.

    Returns ``None`` when the floor is unreachable on this sweep grid (the
    operator should then inspect the full table manually).
    """
    valid = sens >= SENSITIVITY_FLOOR
    if not valid.any():
        return None
    idxs = np.flatnonzero(valid)
    # Highest specificity among valid; ties broken toward the lower
    # threshold (higher sensitivity), the safer side for screening.
    return int(idxs[np.argmax(spec[idxs])])


def youden_candidate(
    thresholds: np.ndarray, sens: np.ndarray, spec: np.ndarray
) -> int:
    """Index of the threshold maximising Youden's J statistic."""
    j = sens + spec - 1.0
    return int(np.argmax(j))


def save_curve_plot(
    thresholds: np.ndarray,
    sens: np.ndarray,
    spec: np.ndarray,
    clin_idx: Optional[int],
    youden_idx: int,
    out_path: Path,
) -> None:
    """Render and save the sensitivity/specificity vs threshold plot."""
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib not installed; skipping curve plot.",
              file=sys.stderr)
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, sens, marker="o", color="#1565c0", lw=2,
            label="Sensitivity (PNEUMONIA recall)")
    ax.plot(thresholds, spec, marker="s", color="#2e7d32", lw=2,
            label="Specificity (NORMAL recall)")
    ax.axhline(SENSITIVITY_FLOOR, color="#c62828", ls="--", lw=1,
               label=f"Clinical floor (sens ≥ {SENSITIVITY_FLOOR})")
    if clin_idx is not None:
        ax.axvline(thresholds[clin_idx], color="#c62828", ls=":", lw=1,
                   label=f"Clinical candidate (t={thresholds[clin_idx]:.2f})")
    ax.axvline(thresholds[youden_idx], color="#6a1b9a", ls=":", lw=1,
               label=f"Youden candidate (t={thresholds[youden_idx]:.2f})")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Rate")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Sensitivity / Specificity vs Decision Threshold (Test Set)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    try:
        fig.savefig(str(out_path), dpi=120)
        print(f"Threshold curve plot saved to: {out_path}")
    except Exception as exc:
        print(f"WARNING: could not save plot: {exc}", file=sys.stderr)
    finally:
        plt.close(fig)


def write_report(
    model_path: Path,
    n_test: int,
    thresholds: np.ndarray,
    sens: np.ndarray,
    spec: np.ndarray,
    clin_idx: Optional[int],
    youden_idx: int,
    out_path: Path,
) -> None:
    """Write the Markdown threshold-analysis report to ``out_path``."""
    lines: list[str] = [
        "# Decision Threshold Analysis",
        "",
        f"**Model:** `{model_path}`",
        f"**Test set size:** {n_test} images",
        f"**Current `config.THRESHOLD`:** {config.THRESHOLD} (unchanged by this script)",
        f"**Sweep grid:** {SWEEP_START} → {SWEEP_STOP}, step {SWEEP_STEP}",
        "",
    ]

    if clin_idx is not None:
        lines += [
            "## Clinical candidate (sensitivity ≥ 0.95)",
            "",
            f"- **Threshold:** {thresholds[clin_idx]:.2f}",
            f"- **Sensitivity:** {sens[clin_idx]:.4f}",
            f"- **Specificity:** {spec[clin_idx]:.4f}",
            f"- **Youden's J:** {sens[clin_idx] + spec[clin_idx] - 1:.4f}",
            "",
            "Highest specificity while never letting sensitivity drop below "
            "the 0.95 clinical floor: at most 5 % of pneumonias are missed.",
            "",
        ]
    else:
        lines += [
            "## Clinical candidate",
            "",
            "> ⚠️ The 0.95 sensitivity floor is **not reachable** on this sweep "
            "grid — review the full table below manually.",
            "",
        ]

    lines += [
        "## Statistical reference (Youden's J)",
        "",
        f"- **Threshold:** {thresholds[youden_idx]:.2f}",
        f"- **Sensitivity:** {sens[youden_idx]:.4f}",
        f"- **Specificity:** {spec[youden_idx]:.4f}",
        f"- **Youden's J:** {sens[youden_idx] + spec[youden_idx] - 1:.4f}",
        "",
        "Purely statistical balance between the two error types — does **not** "
        "apply any clinical priority to missed pneumonias.",
        "",
        "## Full sweep",
        "",
        "| Threshold | Sensitivity | Specificity | Youden J |",
        "|---|---|---|---|",
    ]
    for t, s, p in zip(thresholds, sens, spec):
        lines.append(f"| {t:.2f} | {s:.4f} | {p:.4f} | {s + p - 1:.4f} |")
    lines += [
        "",
        f"_Generated by `threshold_analysis.py`. `config.THRESHOLD` is still "
        f"{config.THRESHOLD} — adopt a new value manually if desired._",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Threshold analysis report saved to: {out_path}")

def analyze(model_path: Path) -> None:
    """Run the sweep, print candidates, and write the outputs."""
    config.ensure_dirs()

    print("=" * 70)
    print(f"Loading model: {model_path}")
    model = load_model(model_path)

    print("Running inference on the test set (reusing evaluate.py)...")
    y_true, y_prob, _y_pred = predict_on_test(model)

    thresholds, sens, spec = sweep(y_true, y_prob)
    clin_idx = clinical_candidate(thresholds, sens, spec)
    youden_idx = youden_candidate(thresholds, sens, spec)

    print("\n" + "=" * 70)
    print("THRESHOLD SWEEP (test set)")
    print("=" * 70)
    print(f"{'Threshold':>10} {'Sensitivity':>13} {'Specificity':>13} {'Youden J':>10}")
    for t, s, p in zip(thresholds, sens, spec):
        print(f"{t:>10.2f} {s:>13.4f} {p:>13.4f} {s + p - 1:>10.4f}")
    print("=" * 70)

    print(f"\nCurrent config.THRESHOLD : {config.THRESHOLD}")
    if clin_idx is not None:
        print("\nCLINICAL CANDIDATE (sens >= 0.95, max specificity):")
        print(f"  threshold = {thresholds[clin_idx]:.2f}")
        print(f"  sensitivity = {sens[clin_idx]:.4f} | specificity = "
              f"{spec[clin_idx]:.4f} | Youden J = "
              f"{sens[clin_idx] + spec[clin_idx] - 1:.4f}")
    else:
        print("\nCLINICAL CANDIDATE: sensitivity floor 0.95 not reachable "
              "on this grid.")
    print("\nYOUDEN CANDIDATE (statistical):")
    print(f"  threshold = {thresholds[youden_idx]:.2f}")
    print(f"  sensitivity = {sens[youden_idx]:.4f} | specificity = "
          f"{spec[youden_idx]:.4f} | Youden J = "
          f"{sens[youden_idx] + spec[youden_idx] - 1:.4f}")

    save_curve_plot(thresholds, sens, spec, clin_idx, youden_idx,
                    config.THRESHOLD_CURVE_PATH)
    write_report(model_path, int(len(y_true)), thresholds, sens, spec,
                 clin_idx, youden_idx, config.THRESHOLD_ANALYSIS_PATH)

    print("\nNote: config.THRESHOLD was NOT modified. Update it manually if "
          "you decide to adopt a candidate.")


def _parse_args() -> Path:
    """Parse CLI args and return the model path to analyse."""
    parser = argparse.ArgumentParser(
        description="Sweep decision thresholds over the test-set predictions."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(config.MODEL_PATH),
        help=f"Path to the .keras model to analyse (default: {config.MODEL_PATH}).",
    )
    return Path(parser.parse_args().model)


if __name__ == "__main__":
    model_arg = _parse_args()
    try:
        analyze(model_path=model_arg)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

