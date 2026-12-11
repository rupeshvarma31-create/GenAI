# Agentic AI Cancer Detection System — Design Spec

**Date:** 2026-12-09  
**Status:** Approved  
**Author:** Shweta Saxena  
**Type:** Clinical Decision Support Tool

---

## 1. Overview

An agentic AI system that accepts brain MRI scans and produces a structured radiologist-style report indicating tumor presence, location, type, grade, and risk score. Multiple parallel AI agents — each running an internal ensemble of ML models — analyze the scan independently, and a LangGraph orchestrator synthesizes their findings via an LLM (Claude 3.5 Sonnet) into a clinically-formatted report.

**Target users:** Two tiers — (1) General public: any user can register and upload scans without credentials; (2) Medical professionals (radiologist/oncologist): same access plus clinical detail view and peer review tools.  
**Primary cancer type (v1):** Brain tumors (glioma, meningioma, pituitary, none).  
**Input:** Multi-sequence MRI (T1, T2, FLAIR, T1ce) in DICOM format.  
**Output:** Structured report with findings, differential diagnosis, risk score, recommended next steps, and segmentation mask overlay. All results shown to public users include mandatory medical disclaimer warnings.

---

## 2. Architecture — Five Layers

### Layer 1: Clinical UI (Next.js 14, TypeScript)
- DICOM viewer with segmentation mask overlay (cornerstone.js)
- Three user roles: Public User / Medical Professional (Radiologist or Oncologist) / Admin
- Public users: self-registration (email + password), no credentials required
- Medical professionals: register with role self-declaration (email verified)
- Scan upload with drag-and-drop (all roles)
- Live WebSocket progress panel (per-agent status during inference)
- Structured report viewer with risk score gauge and confidence breakdown
- **Public user results view:** prominent mandatory disclaimer banner, simplified language, "Find a specialist" CTA
- **Medical professional results view:** full clinical detail, segmentation overlay, differential diagnosis, raw confidence scores
- "Flag for Review" action on any report (all roles)

### Layer 2: API Gateway (FastAPI, Python)
- JWT authentication (RS256, httpOnly cookies, 15-min access / 7-day refresh)
- **Open registration:** any user can create an account (email + bcrypt password); role defaults to `public`
- **Role self-upgrade:** users can declare `medical_professional` role at registration (email verified, no credential check in v1)
- DICOM ingestion: magic byte validation, PHI de-identification, MinIO storage
- Enqueues scan jobs to Redis/Celery
- Streams WebSocket events to frontend
- Rate limiting: 10 uploads/min per user (slowapi)
- Append-only audit log on every action (PostgreSQL)
- **Disclaimer enforcement:** API embeds `disclaimer_shown: true` flag in every report response; frontend must render it

### Layer 3: Parallel Task Agents (Celery workers, Python)
Four agents fire simultaneously on job enqueue. Each runs an internal ensemble of 3 models.

**Detection Agent** — "Is there a tumor?"
- 3D ResNet-50 (PyTorch, pretrained Med3D)
- ViT-B/16 (2.5D axial slices)
- Random Forest on PyRadiomics features
- Ensemble: soft voting (average predicted probabilities)
- Output: `{present, confidence, uncertainty}`

**Segmentation Agent** — "Where is it?"
- 3D U-Net (MONAI)
- nnU-Net (self-configuring, state-of-the-art on BraTS)
- Swin UNETR (Swin Transformer + U-Net decoder)
- Ensemble: majority voxel voting across 3 masks
- Output: `{mask_path, dice_consensus, regions: {WT, TC, ET}}`

**Classification Agent** — "What type and grade?"
- EfficientNet-B4 (2.5D multi-slice)
- ViT-B/16 fine-tuned on figshare brain tumor dataset
- ResNet-34 with CBAM attention
- Ensemble: weighted soft voting (weights learned on validation set)
- Output: `{type: glioma|meningioma|pituitary|none, grade: I|II|III|IV, confidence}`

**Risk Scoring Agent** — "How urgent?"
- XGBoost on tabular features (volume, location, grade, metadata) — runs immediately in parallel
- Gradient Boosting (scikit-learn) on same tabular features — runs immediately in parallel
- Lightweight MLP on CNN embeddings from Detection + Classification agents — waits for those two agents' embeddings before running (async within the worker)
- Ensemble: average predicted risk score across all 3 sub-models once available
- Output: `{risk_score: 0-100, urgency: low|moderate|high|critical, contributing_factors}`
- **Note:** Risk Agent starts with XGBoost + GBM immediately; MLP fires as soon as Detection + Classification emit their embeddings to Redis. Full ensemble completes last of the 4 agents by design.

### Layer 4: LangGraph Synthesizer + LLM Report Engine
- LangGraph state machine awaits all 4 agent results (5-min timeout, partial-results fallback)
- Conflict resolution node compares agent outputs, flags disagreements, sets overall confidence
- Claude 3.5 Sonnet generates structured JSON report from synthesized findings
- Quality gate node: flags reports with confidence < 0.6 or critical urgency for radiologist review
- Results persisted to PostgreSQL + MinIO; WebSocket push to frontend

### Layer 5: Data & Storage
- **PostgreSQL 16:** patients, scans, jobs, reports, audit_log (append-only)
- **MinIO (open-source S3-compatible):** raw DICOM, preprocessed NIfTI, segmentation masks, model artifacts, PDF reports
- **Redis 7:** Celery job queue + result cache
- **MLflow:** model registry, experiment tracking, deployed version management

---

## 3. Data Pipeline

### Public Datasets (all free, open-access)

| Dataset | Size | Contents |
|---|---|---|
| BraTS 2023 | ~2,000 cases | 4 MRI sequences + expert segmentation masks + tumor grade |
| TCGA-GBM / TCGA-LGG (TCIA) | ~700 cases | Glioblastoma + low-grade glioma |
| IXI Dataset | ~600 cases | Healthy brain MRIs (negative class) |
| figshare Brain Tumor Dataset | ~3,064 MRIs | Glioma / meningioma / pituitary / no tumor labels |

### Preprocessing Pipeline
1. DICOM → NIfTI conversion (dcm2niix)
2. Skull stripping (HD-BET)
3. Bias field correction (N4ITK via SimpleITK)
4. Registration to MNI152 standard space (ANTs)
5. Intensity normalization (z-score per volume)
6. Resize to 128×128×128 voxels

### Augmentation (training only)
- Random flips, rotations (±15°), elastic deformation
- Intensity jitter, Gaussian noise
- Implemented via MONAI transforms pipeline

### Train / Val / Test Split
- 70% / 15% / 15%, stratified by tumor type and WHO grade

### De-identification
- All DICOM PHI stripped at ingestion using `pydicom` before any storage write
- No names, DOBs, or MRNs stored anywhere outside PostgreSQL `patients` table (UUID-keyed)

---

## 4. ML Training Stack

```
Framework:        PyTorch + MONAI
Experiment:       MLflow (metrics, artifacts, model registry)
Loss functions:
  Detection:      Binary cross-entropy + focal loss
  Segmentation:   Dice loss + cross-entropy (combined)
  Classification: Label-smoothed cross-entropy
  Risk:           MSE on continuous score + ordinal ranking loss
Evaluation:
  Detection:      AUC-ROC, sensitivity, specificity
  Segmentation:   Dice score (WT/TC/ET), Hausdorff distance 95
  Classification: Macro F1, Cohen's kappa
  Risk:           Spearman correlation, calibration curve
```

---

## 5. LangGraph State Machine

### State Schema
```python
class ScanAnalysisState(TypedDict):
    scan_id: str
    patient_id: str
    mri_sequences: dict
    detection_result: DetectionResult | None
    segmentation_result: SegmentationResult | None
    classification_result: ClassificationResult | None
    risk_result: RiskResult | None
    conflict_flags: list[str]
    overall_confidence: float
    structured_report: RadiologyReport | None
    report_status: Literal["pending", "partial", "complete", "failed"]
```

### Node Graph
```
scan_received → await_all_agents → conflict_resolution → report_generation
                      ↓ (timeout)
              partial_report_handler
                                            ↓
                                      quality_gate → persist_report → ws_push
```

### Conflict Resolution Rules
| Conflict | Resolution |
|---|---|
| Detection negative, Segmentation finds mask | Flag: borderline case, requires radiologist review |
| Classification grade disagrees with risk urgency | Reweight risk toward classification; flag in report |
| Any agent confidence < 0.55 | Add `radiologist_flags` entry; never suppress |
| All agents timeout | Incomplete analysis report + admin alert |

### LLM Report Schema (Claude 3.5 Sonnet output)
```json
{
  "summary": "2-3 sentence clinical summary",
  "findings": [{"observation": "", "location": "", "confidence": 0.0}],
  "differential_diagnosis": ["diagnosis 1", "diagnosis 2"],
  "risk_assessment": "narrative risk description",
  "recommended_next_steps": ["step 1", "step 2"],
  "confidence_statement": "explicit uncertainty disclosure",
  "radiologist_flags": ["items requiring human review"]
}
```

---

## 6. API Endpoints

```
POST /auth/login               → JWT tokens
POST /auth/refresh             → new access token
POST /scans/upload             → DICOM ingestion + enqueue
GET  /scans/{scan_id}          → metadata + job status
GET  /scans/{scan_id}/report   → completed report
GET  /scans/                   → paginated scan list
WS   /ws/scans/{scan_id}       → live agent progress
GET  /admin/audit-log          → immutable audit trail (admin only)
GET  /admin/model-versions     → current MLflow model versions
```

---

## 7. PostgreSQL Schema

```sql
users      (id uuid PK, email, role enum[public|medical_professional|admin],
            hashed_password, email_verified bool, created_at)
patients   (id uuid PK, pseudonym_id, created_at)
scans      (id uuid PK, patient_id FK, uploaded_by FK, status, created_at, minio_path)
jobs       (id uuid PK, scan_id FK, agent, status, started_at, completed_at, result_json)
reports    (id uuid PK, scan_id FK, report_json, overall_confidence, urgency,
            disclaimer_shown bool NOT NULL DEFAULT true, created_at)
audit_log  (id uuid PK, user_id FK, action, resource_id, timestamp, ip_hash)
```

---

## 8. Security Design

| Concern | Control |
|---|---|
| PHI / HIPAA-alignment | DICOM de-identification at ingestion; no PII in logs, MinIO, or Redis |
| Authentication | JWT RS256, httpOnly cookies; three roles: public / medical_professional / admin |
| Open registration | Any user can register; `public` role by default; `medical_professional` self-declared at signup |
| Secrets | All credentials in `.env` only; docker-compose reads env vars; never committed |
| Input validation | Pydantic models on all API inputs; DICOM magic byte check before processing |
| Audit trail | Append-only `audit_log` table — every upload, view, report access logged with IP hash |
| Explainability | Grad-CAM for CNNs; PyRadiomics feature importances for RF/XGBoost; shown in full to medical professionals; simplified for public |
| Confidence disclosure | LLM system prompt hard-codes uncertainty statement; confidence < 0.6 auto-flagged for all users |
| Clinical framing | Report always states findings "require clinical confirmation" — enforced at prompt level |
| **Mandatory disclaimer** | All public-role result pages render a non-dismissable warning banner before results; LLM report JSON includes `disclaimer` field populated for every response regardless of role |

---

## 9. User Access Tiers & Disclaimer Design

### Access Tiers

| Feature | Public User | Medical Professional | Admin |
|---|---|---|---|
| Self-register | ✅ email + password | ✅ email + password + role declaration | ❌ provisioned only |
| Upload scan | ✅ | ✅ | ✅ |
| View results | ✅ simplified view | ✅ full clinical view | ✅ |
| Segmentation overlay | ✅ | ✅ | ✅ |
| Raw confidence scores | ❌ hidden | ✅ | ✅ |
| Differential diagnosis | Simplified list | Full clinical list | Full clinical list |
| Grad-CAM heatmaps | ❌ | ✅ | ✅ |
| Flag for review | ✅ | ✅ | ✅ |
| Audit log access | ❌ | ❌ own records only | ✅ all |
| Model version info | ❌ | ✅ | ✅ |

### Mandatory Disclaimer (Public Users)

Displayed as a **non-dismissable sticky banner** above all results for `public` role users:

> ⚠️ **This is not a medical diagnosis.**
> These results are generated by an AI system and have not been reviewed by a medical professional. They may contain errors. Do not use these results to make any medical decisions. Please consult a qualified doctor or specialist.
> [Find a Specialist →]

- Banner cannot be hidden or scrolled past without acknowledgement on first view
- Acknowledgement stored in session (not suppressed permanently — shown on each new report)
- LLM system prompt always appends: *"End your summary with: 'These findings are preliminary and must be reviewed by a qualified medical professional before any clinical decisions are made.'"*
- `disclaimer` field in report JSON is a required non-nullable string; frontend must render it

### "Find a Specialist" CTA
Links to publicly available specialist finder resources (e.g., national cancer society directories). No proprietary referral system in v1.

---

## 10. Local Dev Stack (Docker Compose)

```yaml
services:
  api:       FastAPI          (port 8000)
  worker:    Celery worker    (4 concurrent agents)
  frontend:  Next.js          (port 3000)
  db:        PostgreSQL 16    (port 5432)
  redis:     Redis 7          (port 6379)
  minio:     MinIO            (port 9000, console 9001)
  mlflow:    MLflow server    (port 5000)
  flower:    Celery monitor   (port 5555)
```

Single command: `docker compose up`

---

## 10. Success Metrics

- [ ] Detection AUC-ROC ≥ 0.92 on BraTS 2023 test split
- [ ] Segmentation Dice score (whole tumor) ≥ 0.85
- [ ] Classification macro F1 ≥ 0.88 across 4 classes
- [ ] End-to-end report generation in < 3 minutes per scan
- [ ] Zero PHI stored outside PostgreSQL patients table
- [ ] All agent confidence scores displayed with every report
- [ ] 100% of actions logged in audit trail

---

## 11. Out of Scope (v1)

- Other cancer types (lung, breast, etc.) — architecture is extensible but only brain tumors in v1
- PACS/EMR integration (HL7 FHIR, DICOM worklist)
- Mobile app
- Multi-site federated learning
- Real-time intraoperative use
- FDA 510(k) / CE marking regulatory submission

---

## 12. Subsystem Build Order

This project decomposes into 5 sequential sub-projects:

1. **Data Pipeline** — Dataset download, preprocessing, augmentation, MinIO storage
2. **Model Training** — Train all 12 models (3 per agent), MLflow tracking, evaluation
3. **Agent Workers** — Celery workers, ensemble logic, result schema, Redis integration
4. **LangGraph + LLM** — Orchestrator, conflict resolution, Claude report generation
5. **API + Frontend** — FastAPI gateway, Next.js UI, WebSocket, auth, audit log
