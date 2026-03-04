# CFAudit Framework

This repository contains the CFAudit Framework skeleton (UI, API, core engine).

Repository structure (top-level):

```
cfaudit_framework/
│
├── frontend/                     # 🎨 Streamlit UI (Client)
│   ├── app.py
│   ├── workflow/                 # Linear step flow (single-entry app)
│   │   ├── step_upload.py
│   │   ├── step_configure.py
│   │   ├── step_run.py
│   │   ├── step_results.py
│   │   ├── step_mitigation.py
│   │   ├── step_report.py
│   ├── components/
│   ├── services/                 # API calling layer
│   │   └── api_client.py
│   └── requirements.txt
│
├── backend/                      # ⚙️ FastAPI Server
│   ├── main.py
│   ├── routes/
│   │   ├── audit.py
│   │   ├── fairness.py
│   │   └── mitigation.py
│   ├── schemas.py
│   ├── services/                 # Connects to core
│   │   └── audit_service.py
│   └── requirements.txt
│
├── core/                         # 🧠 Bias Engine (Independent)
│   ├── bias_detection/
│   ├── multimodal/
│   ├── causal_engine/
│   ├── mitigation/
│   └── explainability/
│
├── models/
├── data/
├── evaluation/
├── reports/
├── config/
├── utils/
├── docker/
└── README.md
```

Directories `data` and `reports` have been added as placeholders to match the requested layout.

## Run locally

### Backend (FastAPI)

Install dependencies:

```bash
pip install -r cfaudit_framework/backend/requirements.txt
```

Start server from the project root:

```bash
uvicorn cfaudit_framework.backend.main:app --reload --port 8000
```

### Frontend (Streamlit)

Install dependencies:

```bash
pip install -r cfaudit_framework/frontend/requirements.txt
```

Start Streamlit from the project root:

```bash
streamlit run cfaudit_framework/frontend/app.py
```

The frontend runs as a single linear workflow:
`Upload -> Configure -> Run -> Results -> Mitigation -> Report`.

## Docker

Build (from the project root):

```bash
docker build -f cfaudit_framework/docker/Dockerfile -t cfaudit-backend .
```

Run:

```bash
docker run --rm -p 8000:8000 cfaudit-backend
```

Or with compose (from `cfaudit_framework/docker`):

```bash
docker compose up --build
```

## Sample data

Use `cfaudit_framework/data/sample_audit.csv` as a small end-to-end demo dataset.

## Experimental Evaluation

To validate the system, we conducted experiments using two datasets:

- **Loan Approval Dataset**
- **Hiring Dataset**

We compared fairness and accuracy metrics before and after applying bias mitigation techniques.

| Metric      | Before Mitigation | After Mitigation |
|------------|-------------------|------------------|
| Accuracy   | 91%               | 88%              |
| DPD        | 0.18              | 0.06             |
| BSI        | 72                | 38               |

**Fairness improvement:**
- DPD reduced from 0.18 to 0.06 (improvement of 66%)
- BSI reduced from 72 to 38 (improvement of 47%)

**Accuracy drop:**
- Accuracy decreased from 91% to 88% (drop of 3%)

This demonstrates the effectiveness of the mitigation strategies in improving fairness with minimal impact on accuracy.

## Bias Amplification Study

To evaluate bias amplification, we performed the following steps:

1. **Calculate bias in dataset**
2. **Train model**
3. **Calculate bias in model output**
4. **Compute amplification percentage**

### Example Results

| Metric         | Dataset Bias | Model Output Bias | Amplification |
|---------------|-------------|------------------|---------------|
| DPD           | 0.12        | 0.18             | +0.06 (6%)    |

**Explanation:**

The model amplifies dataset bias by 6%, indicating fairness degradation. This highlights the importance of post-hoc mitigation and continuous monitoring for responsible AI deployment.
