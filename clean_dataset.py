"""One-off utility to remove macOS junk files (``._*`` and ``.DS_Store``) from
the downloaded dataset folder.

Previously this script hardcoded an absolute ``C:\\Users\\OUISSAL\\...`` path.
It now uses :mod:`config` so it works on any machine.
"""
import os

import config

dataset_path = str(config.DATASET_DIR)


def clean_dataset(folder: str) -> None:
    """Remove ``._*`` and ``.DS_Store`` files from ``folder`` recursively."""
    for root, _dirs, files in os.walk(folder):
        for file in files:
            if file.startswith("._") or file == ".DS_Store":
                file_path = os.path.join(root, file)
                try:
                    os.remove(file_path)
                    print("Supprimé:", file_path)
                except OSError as exc:
                    print(f"Impossible de supprimer {file_path}: {exc}")


if __name__ == "__main__":
    clean_dataset(dataset_path)
    print("terminé")
