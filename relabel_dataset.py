"""Relabel the Kaggle Chest X-Ray dataset into 3 classes (Phase 15a).

The Kaggle filenames encode the pneumonia type as a substring::

    personXXX_bacteria_YYY.jpeg  → BACTERIA
    personXXX_virus_YYY.jpeg     → VIRUS
    (healthy images live in the NORMAL folders → NORMAL)

This module only **derives** labels from filenames — it never moves,
copies or rewrites files. Running it scans the dataset and reports the
3-class distribution per split (train / test / val).

⚠️  Known limitation (kept visible on purpose): the bacteria/virus
distinction comes from the dataset's **filename convention**, not from a
radiologist-confirmed diagnosis. Every downstream artefact (training,
evaluation, model card) must carry this disclosure.

Usage::

    python relabel_dataset.py [--dataset path/to/chest_xray]
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import config

# Labels (single source of truth for the 3-class pipeline).
LABEL_NORMAL = "NORMAL"
LABEL_BACTERIA = "BACTERIA"
LABEL_VIRUS = "VIRUS"

IMAGE_EXTS = {".jpeg", ".jpg", ".png"}


def derive_label(filename: str) -> str:
    """Derive the 3-class label of a PNEUMONIA image from its filename.

    Parameters
    ----------
    filename:
        File name, e.g. ``person1000_bacteria_2931.jpeg``.

    Returns
    -------
    str
        :data:`LABEL_BACTERIA` or :data:`LABEL_VIRUS`.

    Raises
    ------
    ValueError
        If the name contains neither the ``bacteria`` nor the ``virus``
        substring (strict by design: a silent mislabel is worse than a
        loud failure).
    """
    lowered = filename.lower()
    if "bacteria" in lowered:
        return LABEL_BACTERIA
    if "virus" in lowered:
        return LABEL_VIRUS
    raise ValueError(
        f"Impossible de dériver la classe du fichier « {filename} » : "
        "le nom doit contenir « bacteria » ou « virus »."
    )


def _iter_images(folder: Path):
    """Yield image files of ``folder``, skipping dotfiles (macOS junk)."""
    for path in sorted(folder.iterdir()):
        if path.name.startswith("."):
            continue
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            yield path


def scan_split(split_dir: Path) -> Counter[str]:
    """Count the 3-class distribution of one split (train/test/val).

    NORMAL images come from the ``NORMAL`` subfolder; PNEUMONIA images
    are relabelled per filename via :func:`derive_label`.
    """
    counts: Counter[str] = Counter()

    normal_dir = split_dir / "NORMAL"
    if normal_dir.is_dir():
        counts[LABEL_NORMAL] += sum(1 for _ in _iter_images(normal_dir))

    pneumonia_dir = split_dir / "PNEUMONIA"
    if pneumonia_dir.is_dir():
        for image in _iter_images(pneumonia_dir):
            counts[derive_label(image.name)] += 1

    return counts


def _print_table(counts_by_split: dict[str, Counter[str]]) -> None:
    """Print the distribution table (split × class)."""
    header = f"{'Split':<8} {'NORMAL':>8} {'BACTERIA':>10} {'VIRUS':>8} {'Total':>8}"
    print(header)
    print("-" * len(header))
    totals: Counter[str] = Counter()
    for split, counts in counts_by_split.items():
        total = sum(counts.values())
        totals.update(counts)
        print(
            f"{split:<8} {counts.get(LABEL_NORMAL, 0):>8} "
            f"{counts.get(LABEL_BACTERIA, 0):>10} "
            f"{counts.get(LABEL_VIRUS, 0):>8} {total:>8}"
        )
    print("-" * len(header))
    grand = sum(totals.values())
    print(
        f"{'TOTAL':<8} {totals.get(LABEL_NORMAL, 0):>8} "
        f"{totals.get(LABEL_BACTERIA, 0):>10} "
        f"{totals.get(LABEL_VIRUS, 0):>8} {grand:>8}"
    )
    bacteria = totals.get(LABEL_BACTERIA, 0)
    virus = totals.get(LABEL_VIRUS, 0)
    if bacteria + virus:
        print(
            f"\nRépartition BACTERIA / VIRUS parmi les pneumonies : "
            f"{bacteria} / {virus} "
            f"(ratio {bacteria / (bacteria + virus):.1%} / "
            f"{virus / (bacteria + virus):.1%})"
        )
    print(
        "\n⚠️  Rappel : les étiquettes BACTERIA/VIRUS proviennent de la "
        "convention de nommage du dataset Kaggle, pas d'un diagnostic "
        "radiologique confirmé."
    )


def main(dataset_dir: Path) -> None:
    """Scan train/test/val and report the 3-class distribution."""
    counts_by_split: dict[str, Counter[str]] = {}
    for split_name in ("train", "test", "val"):
        split_dir = dataset_dir / split_name
        if not split_dir.is_dir():
            print(f"WARNING: split absent, ignoré : {split_dir}")
            continue
        print(f"Scan de {split_dir} ...")
        counts_by_split[split_name] = scan_split(split_dir)

    if not counts_by_split:
        raise SystemExit(f"Aucun split trouvé sous {dataset_dir}")

    print()
    _print_table(counts_by_split)


def _parse_args() -> Path:
    """Parse CLI args and return the dataset directory to scan."""
    parser = argparse.ArgumentParser(
        description="Relabellise le dataset Kaggle en 3 classes et affiche "
                    "la distribution (aucun fichier modifié)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(config.DATASET_DIR),
        help=f"Dossier contenant train/test/val (default: {config.DATASET_DIR}).",
    )
    return Path(parser.parse_args().dataset)


if __name__ == "__main__":
    main(_parse_args())
