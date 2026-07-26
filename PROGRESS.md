# SentinelAI - Project Progress Tracker (2-Week MVP)

Use this markdown checklist to track daily progress on the SentinelAI capstone project. 

## Daily Checklist

### Days 1-2: Data Engineering & Preprocessing
- [ ] Pull and clean **CICIoT2023** dataset
- [ ] Pull **N-BaIoT** dataset
- [ ] Implement `src/data/windowing.py` logic
- [ ] Create frozen demo evaluation sample sets for both datasets under `data/processed/`

### Day 3: Baseline Classifier
- [ ] Train **Random Forest** baseline on CICIoT2023 flat features in Colab and save model weights to `models/`

### Days 4-5: Recurrent Sequence Model
- [ ] Train **LSTM** on N-BaIoT sequences in Colab, tune hyperparameters, and sync weights to `models/`

### Days 6-7: Self-Attention Sequence Model
- [ ] Train **Transformer** on N-BaIoT sequences in Colab and sync weights to `models/`

### Day 8: Model Evaluation & Selection
- [ ] Compare all three models on accuracy, F1-score per class, and latency
- [ ] Choose the best-performing model for the live demo dashboard (keep RF as baseline/fallback)

### Day 9: Explainable AI (XAI) Integration
- [ ] Integrate SHAP (`TreeExplainer` for Random Forest)
- [ ] Integrate SHAP (`DeepExplainer`/`KernelExplainer` for LSTM/Transformer) running on a small, precomputed evaluation sample

### Day 10: Threat Taxonomy Mapping
- [ ] Build the **MITRE ATT&CK** root cause mapping rules (`src/rootcause/mitre_mapping.py`)

### Day 11: LLM Copilot Assistant
- [ ] Wire up the **Groq assistant** LLM client (`src/assistant/groq_assistant.py`) with context-stuffing templates

### Days 12-13: Serving Layer & Interface
- [ ] Build and test all **FastAPI** endpoints (`src/api/main.py`)
- [ ] Build the **Streamlit** dashboard frontend (`frontend/app.py`) and connect it to the API

### Day 14: Final Rehearsal & Submission
- [ ] Perform full system integration dry runs and performance optimizations
- [ ] Finalize code cleanup, write tests, and submit the project

---

## Blockers / Notes
*Write down design issues, API limits, or technical hurdles encountered during development here.*
- 
- 
- 
