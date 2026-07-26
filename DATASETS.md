# SentinelAI - Datasets Documentation

This document describes the datasets used for the SentinelAI explainable AI security copilot, including official sources, Kaggle links, project usage, and loading code snippets.

---

## CICIoT2023

- **Official Source**: [UNB CIC IoT Dataset 2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html)
- **Kaggle Mirror**: [Kaggle CIC-IoT-2023](https://www.kaggle.com/datasets/akashdogra/cic-iot-2023)
- **Used For**: Random Forest baseline (flat feature classification).
- **Colab Load Snippet**:
  ```python
  import kagglehub
  path = kagglehub.dataset_download("akashdogra/cic-iot-2023")
  print(path)
  ```

---

## N-BaIoT

- **Kaggle Link**: [Kaggle N-BaIoT Dataset](https://www.kaggle.com/mkashifn/nbaiot-dataset)
- **Used For**: LSTM and Transformer classifiers.
- **Why N-BaIoT for Sequence Models**: Its 115 features are natively organized into 5 time-window groups per statistic (100ms, 500ms, 1.5s, 10s, and 1min). This multi-window temporal structure provides a genuine temporal dimension that can be reshaped into sequence tensors, making it far more suitable for sequence modeling (LSTM and Transformer) than the flat-feature structure of CICIoT2023.
- **Structure Note**: The files in this dataset are organized per-device and per-traffic-type (e.g., `1.benign.csv`, `1.mirai.syn.csv`, `1.gafgyt.combo.csv`), numbered 1-9 for each device. For the 2-week MVP, only 2-3 devices are needed.
- **Colab Load Snippet**:
  ```python
  import kagglehub
  path = kagglehub.dataset_download("mkashifn/nbaiot-dataset")
  print(path)
  ```
