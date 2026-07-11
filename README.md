# 🩺 AI Health Symptom Checker

> **⚠️ Educational use only.** This application is NOT a substitute for professional medical advice, diagnosis, or treatment.
> Always consult a qualified healthcare provider for medical concerns.
> **For emergencies call 911 (US) / 112 (EU) / 999 (UK) immediately.**

An AI-powered health symptom checker built with **Python Flask** and **IBM Watsonx.ai Granite 3.x**.
Users describe symptoms in natural language and receive structured educational guidance including possible conditions, severity level, home care tips, prevention advice, and emergency detection.

---

## ✨ Features

| Feature | Description |
|---|---|
| 💬 **Natural Language Chat** | Multi-turn conversation with context-aware follow-ups |
| 🔬 **Condition Analysis** | IBM Granite 3.x LLM identifies likely health conditions |
| 🚦 **Severity Assessment** | Low / Medium / High with plain-English reasoning |
| 🏠 **Home Care Tips** | Practical self-care steps for non-emergency situations |
| 🛡️ **Preventive Advice** | Steps to reduce risk and prevent recurrence |
| 🏥 **Doctor Referral Guidance** | Specific triggers for seeking professional care |
| 🚨 **Emergency Detection** | Dual-layer: keyword scan + AI flag for life-threatening symptoms |
| ⏳ **Skeleton Loading UI** | Result cards animate in with a shimmer loader during analysis |
| 📱 **Fully Responsive** | Bootstrap 5 — works on mobile, tablet, and desktop |
| 🔒 **XSS Protected** | All user and model output is HTML-escaped before rendering |

---

## 🏗️ Project Structure

```
health-symptom-checker/
├── app.py                  # Flask backend + IBM Watsonx.ai Granite integration
├── requirements.txt        # Python dependencies (ibm-watsonx-ai 1.5.14)
├── .env.example            # Environment variable template — copy to .env
├── .gitignore              # Excludes .env, __pycache__, venv
├── Dockerfile              # Production gunicorn container
├── README.md
└── templates/
    └── index.html          # Responsive Bootstrap 5 SPA frontend
```

---

## 🚀 Local Setup

### Prerequisites

- Python **3.11 or higher** (required by `ibm-watsonx-ai 1.5.x`)
- An [IBM Cloud account](https://cloud.ibm.com) with Watsonx.ai access
- Git

### Step 1 — Clone the repository

```bash
git clone https://github.com/<your-username>/health-symptom-checker.git
cd health-symptom-checker
```

### Step 2 — Create a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Windows (CMD)
venv\Scripts\activate.bat
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `ibm-watsonx-ai 1.5.x` has several transitive dependencies (pandas, httpx, etc.). Installation may take 1–2 minutes.

### Step 4 — Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` with your actual IBM credentials:

```dotenv
# IBM Watsonx.ai Credentials
IBM_API_KEY=your_ibm_cloud_api_key_here
IBM_PROJECT_ID=your_watsonx_project_id_here
IBM_WATSONX_URL=https://us-south.ml.cloud.ibm.com

# Flask Configuration
FLASK_SECRET_KEY=change-this-to-a-long-random-string
FLASK_DEBUG=False
```

### Step 5 — Run the application

```bash
python app.py
```

Open your browser at **[http://localhost:5000](http://localhost:5000)**

---

## 🔑 Obtaining IBM Watsonx.ai Credentials

### IBM Cloud API Key

1. Log in to [IBM Cloud](https://cloud.ibm.com)
2. Navigate to **Manage → Access (IAM) → API keys**
3. Click **Create an IBM Cloud API key**
4. Copy the key — **you can only see it once**
5. Set it as `IBM_API_KEY` in your `.env` file

### Watsonx.ai Project ID

1. Open [IBM watsonx.ai](https://dataplatform.cloud.ibm.com)
2. Create a new project or open an existing one
3. Navigate to the project's **Manage → General** tab
4. Copy the **Project ID** (UUID format)
5. Set it as `IBM_PROJECT_ID` in your `.env` file

### IBM Cloud Region & URL

| Region | `IBM_WATSONX_URL` |
|---|---|
| Dallas, US South | `https://us-south.ml.cloud.ibm.com` *(default)* |
| Frankfurt, EU | `https://eu-de.ml.cloud.ibm.com` |
| Tokyo, AP | `https://jp-tok.ml.cloud.ibm.com` |
| London, EU | `https://eu-gb.ml.cloud.ibm.com` |
| Sydney, AP | `https://au-syd.ml.cloud.ibm.com` |

---

## 🤖 Model Details

| Parameter | Value |
|---|---|
| Model | `ibm/granite-3-8b-instruct` |
| Max new tokens | 1024 |
| Temperature | 0.2 (near-deterministic for medical consistency) |
| Top-P | 0.85 |
| Repetition penalty | 1.1 |
| SDK | `ibm-watsonx-ai==1.5.14` |

The model is instantiated once per process as a **lazy singleton** and reused across all requests for efficiency.

---

## 📡 API Reference

### `POST /api/analyze`

Analyze a symptom description with the Granite LLM.

**Request**
```json
{
  "symptoms": "I have a headache, high fever and body aches since yesterday",
  "chat_history": []
}
```

**Success Response (200)**
```json
{
  "disclaimer": "This analysis is for educational purposes only...",
  "possible_conditions": ["Influenza", "Common Cold", "Viral Pharyngitis"],
  "severity": "Medium",
  "severity_reason": "Fever with body aches warrants monitoring but is not immediately life-threatening",
  "home_care_tips": ["Rest and sleep", "Stay hydrated — 8+ glasses of water", "Use OTC fever reducers if temperature exceeds 38.5°C"],
  "preventive_advice": ["Wash hands frequently for 20+ seconds", "Avoid contact with sick individuals"],
  "when_to_see_doctor": ["Fever above 39.5°C", "Symptoms persist more than 5 days", "Difficulty breathing develops"],
  "is_emergency": false,
  "emergency_message": "",
  "summary": "Your symptoms are consistent with a viral upper respiratory infection or influenza..."
}
```

**Error Responses**

| Status | Meaning |
|---|---|
| 400 | Missing or too-long symptoms input |
| 503 | IBM credentials not configured |
| 502 | Watsonx.ai API error or unexpected model output |

### `GET /api/health`

Liveness probe — confirms server is up and credentials are loaded.

```json
{
  "status": "ok",
  "model": "ibm/granite-3-8b-instruct",
  "watsonx_url": "https://us-south.ml.cloud.ibm.com",
  "credentials_present": true
}
```

---

## 🐳 Docker

A `Dockerfile` is included for production deployment using Gunicorn.

```bash
# Build
docker build -t health-symptom-checker .

# Run (pass .env file)
docker run -p 5000:5000 --env-file .env health-symptom-checker
```

---

## ☁️ Cloud Deployment

### Heroku

```bash
heroku create health-symptom-checker
heroku config:set \
  IBM_API_KEY=<key> \
  IBM_PROJECT_ID=<id> \
  IBM_WATSONX_URL=https://us-south.ml.cloud.ibm.com \
  FLASK_SECRET_KEY=<random-secret>
git push heroku main
```

### Railway / Render

1. Connect your GitHub repository
2. Set the environment variables in the platform dashboard
3. Set the start command to: `gunicorn app:app`

### IBM Code Engine

```bash
ibmcloud ce app create \
  --name health-symptom-checker \
  --image icr.io/<namespace>/health-symptom-checker:latest \
  --env IBM_API_KEY=<key> \
  --env IBM_PROJECT_ID=<id> \
  --env IBM_WATSONX_URL=https://us-south.ml.cloud.ibm.com \
  --env FLASK_SECRET_KEY=<secret>
```

---

## 🔒 Security Notes

- **Never commit `.env`** — it is listed in `.gitignore`
- Rotate your IBM API Key via IBM Cloud IAM regularly
- User input is validated and limited to **2000 characters** on both client and server
- All model output rendered to HTML is **XSS-escaped** via the `esc()` helper
- The Granite model singleton is **reset on API errors** to allow fresh reconnection

---

## 🛠️ Development

```bash
# Run with debug mode (auto-reload)
FLASK_DEBUG=true python app.py

# Check server health
curl http://localhost:5000/api/health
```

---

## 📁 Environment Variables Reference

| Variable | Required | Default | Description |
|---|---|---|---|
| `IBM_API_KEY` | ✅ Yes | — | IBM Cloud API key for Watsonx.ai authentication |
| `IBM_PROJECT_ID` | ✅ Yes | — | Watsonx.ai project UUID |
| `IBM_WATSONX_URL` | No | `https://us-south.ml.cloud.ibm.com` | Regional Watsonx.ai endpoint |
| `FLASK_SECRET_KEY` | No | `dev-secret-key-change-in-prod` | Flask session signing key |
| `FLASK_DEBUG` | No | `False` | Enable Flask debug mode (`true`/`false`) |
| `PORT` | No | `5000` | HTTP port to listen on |

---

## ⚠️ Medical Disclaimer

This application is intended **solely for educational and informational purposes**. It does not provide medical advice, professional diagnosis, or treatment recommendations.

- Do **not** rely on this tool for medical decisions
- Always consult a qualified healthcare professional for symptoms
- In a medical emergency, call your local emergency services **immediately**:
  - 🇺🇸 USA: **911**
  - 🇪🇺 Europe: **112**
  - 🇬🇧 UK: **999**

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

Pull requests are welcome. Please open an issue first to discuss significant changes.

---

*Built with IBM Watsonx.ai Granite · Python Flask · Bootstrap 5*
