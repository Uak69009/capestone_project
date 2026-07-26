# SentinelAI - Architecture Documentation

This document describes the architectural blocks and core components of SentinelAI, an explainable AI security copilot for IoT anomaly detection.

## Dual Datasets Design

SentinelAI utilizes two distinct datasets to target different classes of machine learning models. **CICIoT2023** is used to train a baseline Random Forest classifier. This dataset contains flat, aggregated network traffic statistics that are ideal for static, tree-based models looking for signatures of common botnets and DDoS attacks. Conversely, **N-BaIoT** is used for sequence-based modeling (LSTM and Transformer). Because N-BaIoT organizes its 115 features into 5 distinct time-windows (100ms, 500ms, 1.5s, 10s, and 1min) per statistical metric, it offers native, authentic temporal behavior. This structure gives sequence models a meaningful temporal signal to learn from, which is absent in standard flat datasets.

## The Windowing Transformation (`windowing.py`)

The `windowing.py` module is responsible for reshaping the flat N-BaIoT csv files into sequence tensors suitable for recurrent and self-attention network architectures. Specifically, it maps the 115 features (structured in groups representing 5 historical time-windows) into a 3D tensor of shape `(batch_size, sequence_length, feature_dimension)`. This transformation constructs sequence steps out of the windowed statistics, allowing PyTorch models to view network behavior as a temporal sequence of aggregated windows rather than a single disjoint event, capturing trend, decay, and spike patterns over time.

## Model Definitions & Roles

The modeling pipeline consists of three components within `src/models/`. The Random Forest (`random_forest.py`) serves as a fast, high-accuracy flat feature classifier baseline requiring low computational power. The LSTM (`lstm_model.py`) is a sequence classifier designed to process the 3D tensor sequences generated from N-BaIoT, learning long-term dependencies in network metrics. The Transformer (`transformer_model.py`) implements a self-attention classifier, allowing parallelized processing of the sequence steps and capturing complex interactions across different time-windows.

## SHAP Explainability Approach

Explainability is implemented via SHAP (SHapley Additive exPlanations) in `src/explainability/shap_utils.py`. The approach is tailored to the model architecture: `TreeExplainer` is utilized for the Random Forest model, providing exact Shapley values to identify which static network features (such as packet size or source IP counts) contributed most to a prediction. For the sequence models (LSTM and Transformer), `DeepExplainer` or `KernelExplainer` is applied to a small, precomputed sample set, generating attributions over the sequence step dimension and showing which historical time-windows had the greatest impact on flagging the anomaly.

## Rule-Based MITRE ATT&CK Mapping

The threat taxonomy module in `src/rootcause/mitre_mapping.py` maps predicted machine learning classes (e.g., Mirai Syn Floods, Gafgyt Combo attacks) to official **MITRE ATT&CK** Tactics, Techniques, and Procedures (TTPs). Since the machine learning model only outputs specific anomaly clusters or attack categories, this rule-based mapping translates those predictions into standard security vocabulary (such as *T1498 - Network Service Denial* or *T1562.001 - Impair Defenses: Disable or Modify Tools*), helping security analysts locate standard mitigation steps.

## Groq Context-Stuffed Assistant (Non-RAG)

The security assistant in `src/assistant/groq_assistant.py` interfaces with the Groq API using LLaMA models. It does not employ Retrieval-Augmented Generation (RAG). Instead, it relies on a "context-stuffing" paradigm where it is provided with the immediate context of the current alert (the model prediction, raw feature values, top SHAP contributors, and the corresponding MITRE ATT&CK mapping). This context is injected directly into the LLM system prompt, allowing the copilot to answer analytical queries, interpret SHAP scores, and provide immediate remediation playbooks without the overhead of maintaining a vector database.

## FastAPI & Streamlit Serving Layer

SentinelAI provides both programmatic and human-interactive interfaces. The **FastAPI** backend (`src/api/main.py`) serves model inferences, computes or fetches SHAP plots, queries MITRE mappings, and runs assistant chat completions. The frontend dashboard, written in **Streamlit** (`frontend/app.py`), communicates with the FastAPI endpoints, displaying visual reports, comparative performance charts, feature importance bar graphs, and an interactive chat interface for the security analyst to converse with the SentinelAI copilot.
