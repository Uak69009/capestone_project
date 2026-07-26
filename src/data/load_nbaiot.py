import os
import glob
import pandas as pd
import numpy as np
from typing import List, Dict, Optional


def load_nbaiot_device_data(
    raw_data_dir: str,
    devices: Optional[List[int]] = None
) -> Dict[int, pd.DataFrame]:
    """
    Loads raw N-BaIoT CSV files for selected devices and categories.
    N-BaIoT files are named per-device and per-traffic-type:
      - 1.benign.csv
      - 1.mirai.syn.csv
      - 1.gafgyt.combo.csv
    Files are numbered 1-9 for each device.

    Parameters:
        raw_data_dir (str): Path to N-BaIoT CSVs directory.
        devices (List[int]): Device IDs to load (default [1, 2, 3]).

    Returns:
        Dict[int, pd.DataFrame]: Mapping of device ID to combined
        DataFrame of benign and malicious traffic.
    """
    if devices is None:
        devices = [1, 2, 3]

    # Discover all CSV files in the directory tree
    all_csvs = glob.glob(
        os.path.join(raw_data_dir, "**", "*.csv"),
        recursive=True
    )
    if not all_csvs:
        raise FileNotFoundError(
            f"No CSV files found in {raw_data_dir}. "
            "Download the dataset first via kagglehub."
        )

    device_data: Dict[int, pd.DataFrame] = {}

    for device_id in devices:
        prefix = f"{device_id}."
        device_files = [
            f for f in all_csvs
            if os.path.basename(f).startswith(prefix)
        ]

        if not device_files:
            print(
                f"[WARN] No files found for device {device_id}, "
                "skipping."
            )
            continue

        frames = []
        for fpath in sorted(device_files):
            fname = os.path.basename(fpath)
            # Parse traffic type from filename
            # e.g. "1.benign.csv" -> "benign"
            # e.g. "1.mirai.syn.csv" -> "mirai.syn"
            parts = fname.split(".")
            # Remove device number (first) and csv (last)
            traffic_type = ".".join(parts[1:-1])

            try:
                chunk = pd.read_csv(fpath, low_memory=False)
            except Exception as exc:
                print(f"[WARN] Skipping {fpath}: {exc}")
                continue

            chunk["traffic_type"] = traffic_type
            chunk["device_id"] = device_id

            # Binary label: benign vs attack
            chunk["is_attack"] = int(
                traffic_type != "benign"
            )

            frames.append(chunk)
            print(
                f"  [INFO] Device {device_id} | "
                f"{traffic_type}: {len(chunk)} rows"
            )

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            # Replace inf/NaN
            combined.replace(
                [np.inf, -np.inf], np.nan, inplace=True
            )
            combined.fillna(0, inplace=True)
            device_data[device_id] = combined
            print(
                f"[INFO] Device {device_id}: "
                f"{len(combined)} total rows loaded."
            )

    if not device_data:
        raise RuntimeError(
            "No device data loaded. Check raw_data_dir and device IDs."
        )

    return device_data


def combine_device_data(
    device_data: Dict[int, pd.DataFrame]
) -> pd.DataFrame:
    """
    Merges all per-device DataFrames into one combined DataFrame.

    Parameters:
        device_data (Dict[int, pd.DataFrame]): Output from
            load_nbaiot_device_data.

    Returns:
        pd.DataFrame: Single DataFrame with all device data.
    """
    frames = list(device_data.values())
    combined = pd.concat(frames, ignore_index=True)
    print(
        f"[INFO] Combined N-BaIoT data: {len(combined)} rows "
        f"from {len(frames)} devices."
    )
    return combined
