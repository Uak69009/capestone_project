import pandas as pd
import numpy as np
import kagglehub
import glob, os, gc

def download_ciciot2023():
    """Downloads CICIoT2023 raw files via kagglehub, returns local dir path."""
    path = kagglehub.dataset_download("madhavmalhotra/unb-cic-iot-dataset")
    return path

def load_and_downsample(
    target_labels,
    sample_frac=0.03,
    chunk_size=200_000,
    output_path="data/processed/ciciot2023_clean.csv",
    raw_dir=None,
):
    """
    Loads CICIoT2023 CSV shards, filters to target_labels, downsamples per file,
    saves cleaned dataset to output_path. Memory-safe via chunked reads.
    """
    if raw_dir is None:
        raw_dir = download_ciciot2023()

    all_files = sorted(glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True))
    if not all_files:
        raise FileNotFoundError(f"No CSVs found under {raw_dir}")

    collected = []
    for i, f in enumerate(all_files):
        for chunk in pd.read_csv(f, chunksize=chunk_size, low_memory=False):
            chunk.columns = [c.strip() for c in chunk.columns]
            label_col = "label" if "label" in chunk.columns else "Label"

            chunk = chunk[chunk[label_col].isin(target_labels)]
            if chunk.empty:
                continue

            float_cols = chunk.select_dtypes(include="float64").columns
            chunk[float_cols] = chunk[float_cols].astype("float32")

            sampled = chunk.sample(frac=sample_frac, random_state=42)
            collected.append(sampled)
            del chunk
        gc.collect()
        print(f"[CICIoT2023] {i+1}/{len(all_files)} files processed")

    if not collected:
        raise ValueError("No rows matched target_labels — check label names in dataset.")

    final_df = pd.concat(collected, ignore_index=True)
    del collected
    gc.collect()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_df.to_csv(output_path, index=False)
    print(f"[CICIoT2023] Saved {final_df.shape[0]} rows -> {output_path}")
    return final_df
