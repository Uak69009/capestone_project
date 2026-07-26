import pandas as pd
import numpy as np
import kagglehub
import glob, os, gc

def download_nbaiot():
    """Downloads N-BaIoT raw files via kagglehub, returns local dir path."""
    path = kagglehub.dataset_download("mkashifn/nbaiot-dataset")
    return path

def load_and_downsample(
    devices=None,          # None = all devices 1-9
    sample_frac_benign=0.3,
    sample_frac_attack=0.05,
    output_path="data/processed/nbaiot_clean.csv",
    raw_dir=None,
):
    """
    Loads N-BaIoT per-device CSVs (benign.csv, gafgyt.*.csv, mirai.*.csv),
    labels each file by its filename, downsamples, concatenates across devices.
    Devices 3 and 7 have no Mirai data (not vulnerable) — handled gracefully.
    """
    if raw_dir is None:
        raw_dir = download_nbaiot()

    if devices is None:
        devices = range(1, 10)

    collected = []
    for dev in devices:
        device_files = sorted(glob.glob(os.path.join(raw_dir, "**", f"{dev}.*.csv"), recursive=True))
        if not device_files:
            print(f"[N-BaIoT] No files found for device {dev}, skipping")
            continue

        for f in device_files:
            fname = os.path.basename(f).replace(".csv", "")
            label = fname.split(".", 1)[1] if "." in fname else fname  # e.g. "gafgyt.combo"

            df = pd.read_csv(f, low_memory=False)
            float_cols = df.select_dtypes(include="float64").columns
            df[float_cols] = df[float_cols].astype("float32")

            frac = sample_frac_benign if "benign" in fname else sample_frac_attack
            df = df.sample(frac=frac, random_state=42)

            df["label"] = label
            df["device"] = dev
            collected.append(df)
            del df
        gc.collect()
        print(f"[N-BaIoT] Device {dev} processed")

    final_df = pd.concat(collected, ignore_index=True)
    del collected
    gc.collect()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_df.to_csv(output_path, index=False)
    print(f"[N-BaIoT] Saved {final_df.shape[0]} rows -> {output_path}")
    return final_df
