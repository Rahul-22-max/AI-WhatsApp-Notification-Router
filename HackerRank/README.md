# AI WhatsApp Message Notification Router

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![HackerRank Challenge](https://img.shields.io/badge/HackerRank-Orchestrate%20August%202026-orange.svg)](https://www.hackerrank.com/)

A production-grade, highly personalized AI Notification Router for WhatsApp messages. Built for the HackerRank Orchestrate August 2026 Challenge.

---

## 📌 Problem Overview

Modern instant messaging platforms flood users with dozens of notifications per hour. A simple text classifier fails to prioritize messages accurately because notification decisions depend on complex personalized context:
- User preferences, noise tolerance, and daily notification load.
- Group dynamics and mute preferences.
- Business verification status, trust score, and user opt-in status.
- Multimodal media (OCR text in poster images and Speech-to-Text transcripts in voice notes).
- Semantic similarity to past interactions (Evidence Retrieval).

The **AI WhatsApp Message Notification Router** combines **Multi-Dataset Context Fusion**, **OCR**, **Speech-to-Text**, **SentenceTransformers Semantic Retrieval**, **LLM AI Reasoning**, **Deterministic Rule Validation**, and **Multi-Factor Confidence Scoring** into a clean 10-step pipeline.

---

## 🏗️ System Architecture

```
                                  +---------------------------------------+
                                  | 13 Relational CSV Datasets + Media    |
                                  +-------------------+-------------------+
                                                      |
                                                      v
                                  +-------------------+-------------------+
                                  |  DataLoader & Schema Validator        |
                                  +-------------------+-------------------+
                                                      |
                                      +---------------+---------------+
                                      |                               |
                                      v                               v
                        +-------------+-------------+   +-------------+-------------+
                        |  OCR Engine (Pytesseract) |   | Speech Engine (Transcripts) |
                        +-------------+-------------+   +-------------+-------------+
                                      |                               |
                                      +---------------+---------------+
                                                      |
                                                      v
                                  +-------------------+-------------------+
                                  | Feature Engineering (Context Fusion)|
                                  +-------------------+-------------------+
                                                      |
                                                      v
                                  +-------------------+-------------------+
                                  | Semantic Evidence Retrieval       |
                                  | (SentenceTransformers / RapidFuzz)|
                                  +-------------------+-------------------+
                                                      |
                                                      v
                                  +-------------------+-------------------+
                                  | AI Reasoning Engine (LLM / Zero-Shot)|
                                  +-------------------+-------------------+
                                                      |
                                                      v
                                  +-------------------+-------------------+
                                  | Deterministic Rule Validation Engine |
                                  +-------------------+-------------------+
                                                      |
                                                      v
                                  +-------------------+-------------------+
                                  | Multi-Factor Confidence Scorer    |
                                  +-------------------+-------------------+
                                                      |
                                                      v
                                  +-------------------+-------------------+
                                  | Generated Output & Execution Logs |
                                  | (output.csv & log.txt)            |
                                  +---------------------------------------+
```

---

## 📂 Project Structure

```
.
├── README.md                          # Comprehensive Documentation
├── requirements.txt                   # Project Dependencies
├── output.csv                         # Root Target Predictions Output
├── log.txt                            # Full Step-by-Step Execution Trace
├── dataset/                           # Dataset Directory
│   ├── messages.csv                   # Input evaluation messages (110 rows)
│   ├── sample_messages.csv            # Historical sample messages
│   ├── users.csv                      # User profiles and notification preferences
│   ├── groups.csv                     # Group details and priority settings
│   ├── group_members.csv              # Group membership and mute statuses
│   ├── business_accounts.csv          # Business accounts, verification & trust scores
│   ├── user_business_history.csv      # Interaction history, opt-ins & open rates
│   ├── message_history.csv            # Historical message repository
│   ├── message_events.csv             # Past message interaction events
│   ├── images.csv                     # OCR metadata & poster categories
│   ├── voice_notes.csv                # Voice note transcripts & audio metadata
│   ├── daily_notification_summary.csv # User daily notification load metrics
│   ├── output.csv                     # Generated predictions output
│   └── media/                         # Media posters and audio files
└── code/                              # Modular Python Source Code
    ├── config.py                      # System Configuration & Path Constants
    ├── logger.py                      # Production Logging Framework
    ├── utils.py                       # Reusable Text & Vector Utilities
    ├── create_datasets.py             # Dataset Generator & Synthesizer
    ├── data_loader.py                 # Multi-CSV Loader & Schema Validator
    ├── ocr_engine.py                  # Pytesseract OCR Engine
    ├── speech_engine.py               # Speech-to-Text Transcription Engine
    ├── feature_engineering.py         # Multi-Dataset Context Fusion Engine
    ├── retrieval.py                   # SentenceTransformers Evidence Retriever
    ├── prompts.py                     # Structured Context Prompt Generator
    ├── llm_reasoner.py                # AI Reasoning Engine (Gemini & Zero-Shot)
    ├── rule_engine.py                 # Deterministic Post-LLM Rule Engine
    ├── classifier.py                  # Hybrid Classification Pipeline
    ├── confidence.py                  # Multi-Factor Confidence Scorer
    ├── evaluation.py                  # Accuracy, Precision, Recall & F1 Evaluator
    └── main.py                        # Pipeline Orchestrator Driver Script
```

---

## ⚡ Quick Start & Execution

### 1. Installation
Clone the repository and install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run Pipeline
Execute the main pipeline driver:
```bash
python code/main.py
```
*(Or `py code/main.py` on Windows)*

Upon execution, the system will:
1. Load all 12 dataset CSV files.
2. Extract text from images via OCR and voice notes via Speech-to-Text.
3. Enrich messages with 10 contextual dimensions.
4. Retrieve Top-3 semantically similar historical evidence message IDs.
5. Perform AI Reasoning and Deterministic Rule Validation.
6. Compute normalized multi-factor confidence scores (`0.0` to `1.0`).
7. Save predictions directly to `dataset/output.csv` and `output.csv`.
8. Log detailed execution traces to `log.txt`.
9. Output an evaluation report.

---

## 🎯 Output Schema (`output.csv`)

The generated `output.csv` conforms strictly to the HackerRank competition specification:

| Column Name | Allowed Values / Format | Description |
| :--- | :--- | :--- |
| `message_id` | String (`msg_xxx`) | Unique message identifier |
| `action` | `notify`, `digest`, `mute` | Recommended routing decision |
| `message_type` | `personal`, `urgent`, `event`, `payment`, `business_update`, `promotion`, `greeting`, `forward`, `spam`, `scam`, `unknown` | Categorized message type |
| `reason` | Free text string | Concise explainable rationale |
| `confidence` | Float between `0.0` and `1.0` | Normalized multi-factor confidence score |
| `evidence_message_ids` | Semicolon-separated IDs (e.g. `msg_h001;msg_h005`) or `none` | Top-3 semantically similar historical message IDs |

---

## 🛡️ Rule Engine Policies

After AI Reasoning, predictions are validated against deterministic safety rules:
1. **Scam Auto-Mute**: Phishing/scam keywords or high scam risk force `action=mute` and `message_type=scam`.
2. **Urgent & Academic Overrides**: Emergency alerts, fire alarm notices, and academic deadlines override mutes to `action=notify`.
3. **Verified Payment Boost**: Trusted bank transactions and refund updates promote to `action=notify`.
4. **Group Mute Preference**: Muted group preference demotes `notify` to `digest`.
5. **Viral Forward Penalty**: `forwarded_count >= 5` demotes/mutes viral broadcast forwards.
6. **Unverified Business Spam**: Unverified businesses with >10 global spam reports force `action=mute`.

---

## 🚀 Future Enhancements

1. **On-Device Whisper STT**: Integrate local Whisper C++ bindings for offline audio transcription.
2. **Graph Neural Networks (GNN)**: Model complex multi-hop user-group social graph topologies.
3. **Reinforcement Learning (RLHF)**: Adaptively fine-tune routing thresholds based on implicit user feedback (opens, dismissals, mutes).
