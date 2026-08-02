# 🤖 AI-WhatsApp-Notification-Router

An AI-powered WhatsApp Message Notification Router that intelligently classifies incoming messages into **Notify**, **Digest**, or **Mute** using contextual AI reasoning, semantic retrieval, deterministic rule validation, OCR, speech understanding, and user personalization.

---

## 📌 Overview

With the growing number of WhatsApp notifications, users often miss important messages while being overwhelmed by spam, promotions, and forwarded content.

**AI-WhatsApp-Notification-Router** is an intelligent notification routing system that analyzes every incoming message using AI and contextual information to determine whether it should:

- 🔔 **Notify** – Important messages that require immediate attention.
- 📰 **Digest** – Less urgent messages that can be viewed later.
- 🔇 **Mute** – Spam, scams, promotions, and irrelevant messages.

The system combines AI reasoning with deterministic business rules to provide safe, explainable, and reliable notification routing.

---

# ✨ Key Features

- 🧠 AI-powered contextual message understanding
- 📚 Semantic evidence retrieval using Sentence Transformers
- 🛡️ Rule Engine for deterministic post-AI validation
- 🖼️ OCR support for image-based messages
- 🎙️ Speech transcript analysis for voice notes
- 👤 User preference personalization
- 💼 Business verification & trust scoring
- 👥 Group notification management
- 📊 Historical message context retrieval
- 📈 Evaluation metrics and prediction confidence
- 🔄 Optional Google Gemini API integration with offline fallback

---

# 🏗️ System Architecture

```
Incoming WhatsApp Message
            │
            ▼
      Dataset Loader
            │
            ▼
   Feature Engineering
            │
            ▼
 OCR / Voice Processing
            │
            ▼
 Semantic Evidence Retrieval
            │
            ▼
      AI Reasoning Engine
     (Gemini / Local AI)
            │
            ▼
 Deterministic Rule Engine
            │
            ▼
 Final Notification Decision

 Notify | Digest | Mute
```

---

# 📂 Project Structure

```
AI-WhatsApp-Notification-Router/

├── dataset/
│   ├── messages.csv
│   ├── users.csv
│   ├── groups.csv
│   ├── group_members.csv
│   ├── business_accounts.csv
│   ├── user_business_history.csv
│   ├── message_history.csv
│   ├── message_events.csv
│   ├── images.csv
│   ├── voice_notes.csv
│   ├── daily_notification_summary.csv
│   ├── sample_messages.csv
│   └── output.csv
│
├── config.py
├── createdataset.py
├── dataset_loader.py
├── evidence_retriever.py
├── evaluation.py
├── feature_engineering.py
├── llm_reasoner.py
├── logger.py
├── main.py
├── ocr_engine.py
├── prompts.py
├── rule_engine.py
├── speech_engine.py
├── utils.py
└── README.md
```

---

# ⚙️ Technologies Used

### Programming
- Python 3.12

### Artificial Intelligence
- Google Gemini API (Optional)
- Local Zero-Shot AI Reasoning

### NLP
- Sentence Transformers
- Semantic Similarity Search
- Prompt Engineering

### Data Processing
- Pandas
- NumPy

### Computer Vision
- OCR Text Extraction

### Speech Processing
- Voice Note Transcript Analysis

---

# 🧠 AI Workflow

The routing pipeline follows these stages:

1. Load message and user datasets
2. Enrich contextual features
3. Extract OCR text from images
4. Extract speech transcripts from voice notes
5. Retrieve semantically similar historical messages
6. Perform AI reasoning
7. Apply deterministic rule validation
8. Generate the final routing decision
9. Evaluate predictions and export results

---

# 📊 Dataset

The project uses **12 supporting datasets**, including:

| Dataset | Purpose |
|----------|----------|
| messages.csv | Incoming WhatsApp messages |
| users.csv | User profiles and preferences |
| groups.csv | Group metadata |
| group_members.csv | Group notification settings |
| business_accounts.csv | Business verification and trust |
| user_business_history.csv | User-business interaction history |
| message_history.csv | Historical routing decisions |
| message_events.csv | User interaction logs |
| images.csv | OCR metadata |
| voice_notes.csv | Voice transcript metadata |
| daily_notification_summary.csv | Notification load statistics |
| sample_messages.csv | Evaluation samples |

---

# 🛡️ Rule Engine

The Rule Engine ensures safe and explainable AI decisions.

Implemented Rules:

- Scam Detection
- Emergency Alerts
- Payment Notifications
- Muted Group Handling
- High Forward Count Detection
- Business Spam Detection
- Promotional Broadcast Filtering

---

# 📈 Evaluation

Example evaluation metrics:

```
Accuracy              : 75.00%
Precision (Macro)     : 73.81%
Recall (Macro)        : 76.39%
F1 Score (Macro)      : 73.81%
Weighted F1 Score     : 74.26%
```

---

# 📤 Example Predictions

| Message | Action |
|----------|--------|
| Internship Deadline Today | 🔔 Notify |
| Card Payment Successful | 🔔 Notify |
| QR Code Scam | 🔇 Mute |
| Promotional Sale | 📰 Digest |
| Viral Forward | 🔇 Mute |
| Team Meeting Reminder | 🔔 Notify |

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/your-username/AI-WhatsApp-Notification-Router.git
```

Navigate to the project

```bash
cd AI-WhatsApp-Notification-Router
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python main.py
```

---

# 📁 Output

The pipeline generates:

```
output.csv
```

Each prediction contains:

- Action
- Message Type
- Confidence Score
- Reason
- Supporting Evidence

---

# 🔮 Future Enhancements

- Fine-tuned Transformer Model
- Reinforcement Learning from User Feedback
- Hybrid ML + LLM Ensemble
- WhatsApp Business API Integration
- Real-time Notification Service
- Interactive Analytics Dashboard
- Multilingual Support
- Active Learning Pipeline

---

# 👨‍💻 Author

**Rahul Charan Boola**

**B.Tech – Data Analytics**

### Interests

- Artificial Intelligence
- Machine Learning
- Natural Language Processing
- Data Analytics
- Backend Development

**GitHub:**  
https://github.com/Rahul-22-max

---

## ⭐ Support

If you found this project useful, please consider **starring ⭐ the repository**. Your support helps motivate future development and improvements.
