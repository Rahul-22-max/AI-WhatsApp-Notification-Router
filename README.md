# 🤖 SmartNotify AI
### AI-Powered WhatsApp Message Notification Router

An intelligent message routing system that classifies incoming WhatsApp messages into **Notify**, **Digest**, or **Mute** using contextual AI reasoning, deterministic rule validation, semantic retrieval, and multimodal understanding.

---

## 📌 Overview

Modern messaging applications generate hundreds of notifications every day, making it difficult for users to identify truly important messages.

SmartNotify AI solves this problem by automatically analyzing every incoming message using:

- Context-aware AI reasoning
- Semantic similarity search
- Rule-based validation
- OCR for images
- Speech-to-text for voice notes
- User preferences
- Business trust signals
- Group settings
- Historical message patterns

The system intelligently decides whether a message should:

- 🔔 Notify immediately
- 📰 Go into Daily Digest
- 🔇 Be Muted

---

# 🚀 Features

### ✅ Context-Aware AI Reasoning

Uses a local zero-shot reasoning engine with optional Google Gemini integration.

---

### ✅ Rule Engine

Deterministic post-processing rules prevent unsafe AI predictions.

Examples:

- Scam detection
- Emergency alerts
- Payment reminders
- Spam business detection
- Marketing filtering
- Forwarded message detection

---

### ✅ Semantic Retrieval

Uses

- Sentence Transformers
- Cosine Similarity

to retrieve historically similar messages before reasoning.

---

### ✅ OCR Support

Extracts text from images and posters.

Examples:

- College notices
- Payment receipts
- Promotional banners
- Circulars

---

### ✅ Voice Note Understanding

Processes voice notes through speech transcripts.

Examples:

- Meeting reminders
- Emergency announcements
- Personal reminders

---

### ✅ User Personalization

Uses:

- Notification preferences
- VIP contacts
- Muted groups
- Opted-in businesses
- Daily notification load

---

### ✅ Business Trust Scoring

Evaluates

- Verification status
- Spam reports
- User interaction history

before routing notifications.

---

## 🧠 AI Pipeline

```
Incoming Message
        │
        ▼
Dataset Loader
        │
        ▼
Feature Engineering
        │
        ▼
OCR / Speech Extraction
        │
        ▼
Evidence Retrieval
        │
        ▼
LLM Reasoning
        │
        ▼
Rule Engine Validation
        │
        ▼
Final Decision

Notify
Digest
Mute
```

---

# 📂 Project Structure

```
SmartNotify-AI/
│
├── dataset/
│   ├── messages.csv
│   ├── users.csv
│   ├── groups.csv
│   ├── business_accounts.csv
│   ├── images.csv
│   ├── voice_notes.csv
│   ├── message_history.csv
│   ├── output.csv
│
├── config.py
├── dataset_loader.py
├── feature_engineering.py
├── evidence_retriever.py
├── llm_reasoner.py
├── rule_engine.py
├── ocr_engine.py
├── speech_engine.py
├── prompts.py
├── logger.py
├── utils.py
├── evaluation.py
├── createdataset.py
├── main.py
│
└── README.md
```

---

# 🏗️ Technologies Used

## Programming

- Python 3.12

## Machine Learning

- Sentence Transformers
- Cosine Similarity
- Zero-shot AI Reasoning

## AI

- Google Gemini API (Optional)
- Local AI Reasoning Engine

## NLP

- Regex
- Prompt Engineering
- Semantic Retrieval

## Data Processing

- Pandas
- NumPy

## OCR

- OCR Text Extraction

## Speech

- Voice Transcript Processing

---

# 📊 Dataset

The project contains **12 supporting datasets**, including:

| Dataset | Purpose |
|---------|----------|
| messages.csv | Incoming messages |
| users.csv | User preferences |
| groups.csv | Group metadata |
| group_members.csv | Group settings |
| business_accounts.csv | Business trust |
| user_business_history.csv | User-business interactions |
| message_history.csv | Historical routing |
| message_events.csv | User actions |
| images.csv | OCR metadata |
| voice_notes.csv | Speech transcripts |
| daily_notification_summary.csv | Notification load |
| sample_messages.csv | Evaluation samples |

---

# ⚙️ Rule Engine

The Rule Engine overrides unsafe AI predictions.

Implemented rules include:

- Scam Detection
- Emergency Detection
- Payment Notifications
- Muted Groups
- High Forward Count
- Business Spam
- Marketing Broadcast Detection

---

# 📈 Evaluation

Current evaluation:

```
Accuracy              : 75.0%
Precision (Macro)     : 73.8%
Recall (Macro)        : 76.4%
F1 Score (Macro)      : 73.8%
Weighted F1 Score     : 74.3%
```

---

# 🧪 Sample Output

| Message | Decision |
|----------|----------|
| Card Payment Received | Notify |
| Internship Deadline Today | Notify |
| QR Scam Link | Mute |
| Promotional Offer | Digest |
| Viral Forward | Mute |
| Group Meeting Reminder | Notify |

---

# ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/SmartNotify-AI.git
```

Move into project

```bash
cd SmartNotify-AI
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run

```bash
python main.py
```

---

# 📁 Output

The pipeline generates

```
output.csv
```

Containing

- Action
- Message Type
- Confidence
- Reason
- Supporting Evidence

---

# 🔮 Future Improvements

- Fine-tuned LLM classifier
- Hybrid ML + LLM ensemble
- Real-time WhatsApp webhook integration
- Personalized reinforcement learning
- Mobile application
- Dashboard with analytics
- Active learning feedback loop

---

# 👨‍💻 Author

**Rahul Charan Boola**

B.Tech – Data Analytics

Passionate about

- Artificial Intelligence
- Machine Learning
- NLP
- Data Analytics
- Backend Development

GitHub:
https://github.com/Rahul-22-max

---

# ⭐ If you found this project useful, consider giving it a Star!
