import os
import glob
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def load_and_downsample_ciciot2023(
    raw_data_dir: str,
    target_processed_dir: str,
    sample_fraction: float = 0.05
) -> pd.DataFrame:
    """
    Loads raw CICIoT2023 CSV files, downsamples them for MVP training,
    and saves the processed dataset.

    Parameters:
        raw_data_dir (str): Path to raw CSVs directory.
        target_processed_dir (str): Path to save downsampled CSV.
        sample_fraction (float): Fraction of dataset to keep
                                 (default 5%).

    Returns:
        pd.DataFrame: Downsampled and combined DataFrame.
    """
    csv_files = sorted(
        glob.glob(os.path.join(raw_data_dir, "**", "*.csv"), recursive=True)
    )
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_data_dir}. "
            "Download the dataset first via kagglehub."
        )

    frames = []
    for fpath in csv_files:
        try:
            chunk = pd.read_csv(fpath, low_memory=False)
        except Exception as exc:
            print(f"[WARN] Skipping {fpath}: {exc}")
            continue

        # Downsample each file independently to keep memory low
        if sample_fraction < 1.0:
            chunk = chunk.sample(
                frac=sample_fraction,
                random_state=42
            )
        frames.append(chunk)

    df = pd.concat(frames, ignore_index=True)

    # Normalize column names: lowercase, strip whitespace
    df.columns = (
        df.columns.str.strip().str.lower().str.replace(" ", "_")
    )

    # Identify the label column (CICIoT2023 uses "label")
    label_col = None
    for candidate in ["label", "attack_type", "class"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        raise KeyError(
            "Could not find a label column. "
            f"Available columns: {list(df.columns)}"
        )

    # Drop rows where the label is missing
    df.dropna(subset=[label_col], inplace=True)

    # Replace inf values with NaN then fill NaN with 0
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    # Encode attack category labels as integers
    le = LabelEncoder()
    df["label_encoded"] = le.fit_transform(
        df[label_col].astype(str)
    )

    # Save class mapping for later reference
    os.makedirs(target_processed_dir, exist_ok=True)
    class_map = dict(
        zip(le.classes_, le.transform(le.classes_))
    )
    map_df = pd.DataFrame(
        list(class_map.items()),
        columns=["class_name", "encoded_value"]
    )
    map_df.to_csv(
        os.path.join(target_processed_dir, "ciciot2023_class_map.csv"),
        index=False
    )

    # Save the processed downsampled dataset
    out_path = os.path.join(
        target_processed_dir, "ciciot2023_processed.csv"
    )
    df.to_csv(out_path, index=False)
    print(
        f"[INFO] Saved processed CICIoT2023 dataset "
        f"({len(df)} rows) to {out_path}"
    )

    return df
