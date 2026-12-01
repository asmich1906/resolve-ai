# 🛡️ Resolve.AI — Systemic Root-Cause Intelligence (CM Helpline 181)

Resolve.AI shifts public grievance redressal from reactive ticket routing to preventive systemic failure epidemiology.

## Key Architecture & Guardrails
- **Privacy-by-Design (PII Redaction):** Automatically masks names, phone numbers, Aadhaar, PAN, and Voter IDs into `[REDACTED]` tokens before clustering or LLM inference.
- **K-Anonymity Enforcement (≥ 5 Tickets):** Clusters with fewer than 5 complaints are strictly suppressed from maps and reports.
- **Multilingual Semantic Clustering:** Uses `paraphrase-multilingual-MiniLM-L12-v2` to group Hindi, Hinglish, and English grievances at the ward level.
- **Zombie Ticket & Cross-Dept Detection:** Tracks 30-day re-emergence rates (Resolution Integrity Index) and cross-departmental dependencies.

## Running Automated Tests
```bash
pytest
'''
