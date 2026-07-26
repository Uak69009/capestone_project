import pandas as pd
from typing import List, Dict


def load_nbaiot_device_data(
    raw_data_dir: str,
    devices: List[int] = [1, 2, 3]
) -> Dict[int, pd.DataFrame]:
    """
    Loads raw N-BaIoT CSV files for selected devices and categories.
    N-BaIoT data contains per-device directories containing traffic types like:
    - 1.benign.csv
    - 1.mirai.syn.csv
    - 1.gafgyt.combo.csv

    Parameters:
        raw_data_dir (str): Path to N-BaIoT CSVs directory.
        devices (List[int]): List of device IDs (e.g., [1, 2, 3]) for MVP.

    Returns:
        Dict[int, pd.DataFrame]: Mapping of device ID to combined DataFrame
        of benign and malicious traffic.
    """
    # TODO: Locate directories for specified device IDs inside raw_data_dir.
    # TODO: Read benign and attack CSVs (e.g. Mirai, Gafgyt) for each device.
    # TODO: Add a column for traffic category and device ID.
    # TODO: Return dictionary containing dataframes for each loaded device.
    pass
