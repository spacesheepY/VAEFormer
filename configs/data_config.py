"""Paths to the preprocessed CT and paired projections used for training."""

from pathlib import Path


DATA_ROOT = Path("/hdd2/yyh/DATA/Z_DATA_FROM_BG")

STANDARD_LAYOUT = {
    "ct_input": "CT/input",
    "ct_gt": "CT/target",
    "proj_input": "proj/input",
    "proj_sr": "proj/target",
}

LEGACY_DATASETS = {
    "LIDC": (
        "LIDC-IDRI",
        ".",
        {
            "ct_input": "64_64_64",
            "ct_gt": "128_128_128",
            "proj_input": "proj_64_new_new/noisy",
            "proj_sr": "proj_128_new_new/noisy",
        },
    ),
    "BONE": (
        "KneeBiplane/preprocessed_64_128",
        "apast",
        {
            "ct_input": "ct_64",
            "ct_gt": "ct_128",
            "proj_input": "proj_64",
            "proj_sr": "proj_128",
        },
    ),
}


def training_paths(dataset, data_root=None, split_root=None):
    """Return the array directories and the directory containing train.txt."""
    dataset = dataset.upper()
    if dataset not in LEGACY_DATASETS:
        raise ValueError(f"Expected dataset LIDC or BONE, got {dataset!r}")

    default_dir, legacy_split, legacy_layout = LEGACY_DATASETS[dataset]
    root = DATA_ROOT / default_dir if data_root is None else Path(data_root).expanduser()
    layout = STANDARD_LAYOUT
    split = root
    # A dataset with either standard directory uses the standard layout throughout.
    standard_layout_present = (root / "CT").exists() or (root / "proj").exists()
    if not standard_layout_present and any((root / path).is_dir() for path in legacy_layout.values()):
        layout = legacy_layout
        split = root / legacy_split

    paths = {key: root / folder for key, folder in layout.items()}
    paths["split_path"] = split if split_root is None else Path(split_root).expanduser()
    return paths
