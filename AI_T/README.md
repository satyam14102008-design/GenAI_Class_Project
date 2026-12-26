# AI Intelligent Tutoring System (Separated Encoder–Decoder Architecture)

A locally runnable, multimodal **AI Intelligent Tutoring System** built with FastAPI and **genuinely separated, independent Encoder and Decoder Transformer components** extracted from LoRA fine-tuned `google/flan-t5-small`, alongside BLIP, Whisper, OpenCV, and PyMuPDF.

Supports **CUDA**, **Apple Silicon (MPS)**, and **CPU** automatically, with zero external paid APIs.

---

## 1. Separated Architecture

Instead of wrapping the combined `T5ForConditionalGeneration` model, the Transformer is split at the **model and weight level**:

```mermaid
flowchart LR
    subgraph Input["Input & Multimodal Adapters"]
        T["Text Prompt"]
        I["Image (BLIP Caption)"]
        A["Audio (Whisper Transcript)"]
        V["Video (OpenCV + BLIP Frames)"]
        D["PDF (PyMuPDF Excerpt)"]
    end

    subgraph EncSvc["Independent Encoder Service (:8001)"]
        EP["EncoderPreprocessor"]
        ET["EncoderTokenizer"]
        EM["IndependentT5Encoder<br/>(models/encoder, 35.3M params)<br/>shared + encoder.* only"]
    end

    subgraph Store["Safe Representation Store"]
        RS[("safetensors + JSON sidecar<br/>SHA-256 verified + LRU cache<br/>artifacts/representations/")]
    end

    subgraph DecSvc["Independent Decoder Service (:8002)"]
        DM["IndependentT5Decoder<br/>(models/decoder, 58.1M params)<br/>shared + decoder.* + lm_head.*"]
        DG["Autoregressive Engine<br/>(greedy / beam / sampling)"]
        DP["DecoderPostprocessor"]
    end

    GW["FastAPI Gateway (:8000)<br/>/api/v1/encoder/* | /decoder/*<br/>/pipeline/* | /tutor/*"]

    Input --> GW
    GW --> EP --> ET --> EM --> RS
    RS --> DM --> DG --> DP --> GW
```

### Weight Separation & Weight-Tying Fidelity
- **`models/encoder/` (`IndependentT5Encoder`, 35,332,800 params, 75 tensors):** Contains `shared.weight` (aliased to `encoder.embed_tokens`) and the 8-layer bidirectional encoder `T5Stack` (`is_decoder=False`). **Zero** decoder layers, **zero** cross-attention layers, **zero** `lm_head`.
- **`models/decoder/` (`IndependentT5Decoder`, 58,077,888 params, 116 tensors):** Contains its own `shared.weight` copy (aliased to `decoder.embed_tokens`), the 8-layer causal/cross-attention decoder `T5Stack` (`is_decoder=True`, `is_encoder_decoder=True`), and `lm_head.weight`. **Zero** encoder layers.
- **FLAN-T5 Untied Embeddings Preserved:** `google/flan-t5-small` ships with **distinct** `shared.weight` and `lm_head.weight` values (max diff `176.67`) and `scale_decoder_outputs=False`. Our export and loader inspect actual tensor equality so `lm_head.weight` is never overwritten by naive weight tying.
- **Multimodal Models Reused:** BLIP (`Salesforce/blip-image-captioning-base`), Whisper (`openai/whisper-tiny`), OpenCV, and PyMuPDF feed captions, transcripts, frame timelines, and PDF excerpts through `app/multimodal/` adapters into the independent Encoder.

### Execution Modes
1. **Encoder-only:** `POST /api/v1/encoder/encode` → runs only the Encoder, returns `representation_id` + metadata.
2. **Decoder-only:** `POST /api/v1/decoder/decode` → loads saved `.safetensors` hidden states by `representation_id`, runs only the Decoder.
3. **Combined Pipeline:** `POST /api/v1/pipeline/generate` (and all 7 `/api/v1/tutor/*` endpoints) → runs `Encoder → RepresentationStore → Decoder` sequentially. Supports both `modular` (in-process) and `distributed` (HTTP calls to `:8001` and `:8002`).

---

## 2. Project Structure

```text
AI_T/
├── app/
│   ├── main.py                         # Main FastAPI gateway (port 8000)
│   ├── config.py                       # Pydantic Settings (.env, ports, paths, limits)
│   ├── encoder/
│   │   ├── __init__.py
│   │   ├── model.py                    # IndependentT5Encoder (zero decoder weights)
│   │   ├── tokenizer.py                # Independent EncoderTokenizer
│   │   ├── preprocessing.py            # Normalization & multimodal prompt adapters
│   │   └── service.py                  # EncoderService + standalone app (port 8001)
│   ├── decoder/
│   │   ├── __init__.py
│   │   ├── model.py                    # IndependentT5Decoder (zero encoder weights)
│   │   ├── generation.py               # Autoregressive greedy / beam / sampling engine
│   │   ├── postprocessing.py           # Detokenization & structured parsers
│   │   └── service.py                  # DecoderService + standalone app (port 8002)
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── representation.py           # Safe safetensors serialization, SHA-256, LRU cache
│   │   └── orchestrator.py             # 3-mode modular & distributed pipeline
│   ├── multimodal/
│   │   ├── image_adapter.py            # BLIP adapter -> encoder prompt
│   │   ├── audio_adapter.py            # Whisper adapter -> encoder prompt
│   │   ├── video_adapter.py            # OpenCV + BLIP adapter -> encoder prompt
│   │   └── document_adapter.py         # PyMuPDF adapter -> encoder prompt
│   ├── api/
│   │   ├── dependencies.py             # FastAPI Depends providers
│   │   ├── encoder_decoder_routes.py   # /api/v1/encoder/*, /decoder/*, /pipeline/*, /models/info
│   │   ├── health.py                   # GET /health
│   │   └── routes.py                   # All 7 preserved /api/v1/tutor/* endpoints
│   ├── core/
│   │   ├── device.py                   # CUDA -> MPS -> CPU detection & memory stats
│   │   ├── exceptions.py               # Domain exceptions & JSON error handlers
│   │   ├── logging.py                  # Structured JSON logging
│   │   ├── model_manager.py            # Lazy singleton coordinator
│   │   └── prompts.py                  # Canonical task prompts
│   ├── schemas/
│   │   ├── common.py                   # DifficultyLevel, HealthResponse, ErrorResponse
│   │   ├── encoder_decoder.py          # Encoder / Decoder / Pipeline / ModelsInfo schemas
│   │   └── tutor.py                    # All 7 AI Tutor request/response schemas
│   ├── services/                       # All 7 preserved AI Tutor feature services
│   └── utils/
│       └── file_utils.py               # Upload validation & temp cleanup
├── models/
│   ├── encoder/                        # Exported IndependentT5Encoder weights & config
│   ├── decoder/                        # Exported IndependentT5Decoder weights & config
│   └── flan_t5_lora/                   # Original LoRA adapter (preserved for parity checks)
├── training/
│   ├── export_split_models.py          # Extract real pretrained (+LoRA) split checkpoints
│   ├── checkpoint_utils.py             # Encoder/Decoder compatibility & leak validator
│   ├── train_encoder.py                # Encoder-only multi-task fine-tuning
│   ├── train_decoder.py                # Decoder-only fine-tuning (frozen encoder reps)
│   ├── train_joint.py                  # Joint encoder-decoder fine-tuning
│   ├── compare_architectures.py        # Deterministic combined vs split benchmark
│   ├── train_lora.py                   # Original combined LoRA training script
│   └── evaluate.py                     # Original base vs LoRA test evaluation
├── artifacts/
│   ├── encoder/                        # Encoder training checkpoints & summaries
│   ├── decoder/                        # Decoder checkpoints & frozen representations
│   ├── representations/                # Persisted encoded hidden states (.safetensors)
│   ├── eval_report.json                # Original base vs LoRA eval report
│   └── parity_report.json              # Combined vs split parity benchmark report
├── data/                               # 500-example educational dataset & builders
├── tests/
│   ├── test_encoder.py                 # Independent encoder unit tests
│   ├── test_decoder.py                 # Independent decoder unit tests
│   ├── test_pipeline.py                # Safe representation store & 3-mode pipeline tests
│   ├── test_api.py                     # All 7 tutor + 6 new API endpoint tests
│   ├── test_services.py                # Services & standalone microservice app tests
│   ├── test_dataset.py                 # Dataset integrity tests
│   ├── test_prompts_parsers.py         # Prompt/parser/file-util tests
│   └── test_e2e_real_models.py         # Real-model E2E verification
├── requirements.txt
├── .env.example
└── README.md
```

---

## 3. Running Locally (Modular & Distributed Modes)

### Option A — Single Modular Gateway (Port 8000)
Runs Gateway, Independent Encoder, and Independent Decoder in one process with lazy loading and zero duplicate model loads.

**Windows PowerShell:**
```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**WSL / Linux:**
```bash
source .venv-wsl/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Option B — Three Independent Microservices (Ports 8000, 8001, 8002)
Run each component as its own process communicating via safe `.safetensors` representations and HTTP.

**Windows PowerShell (3 separate terminals):**
```powershell
# Terminal 1: Independent Encoder Service (port 8001)
python -m uvicorn app.encoder.service:app --host 127.0.0.1 --port 8001

# Terminal 2: Independent Decoder Service (port 8002)
python -m uvicorn app.decoder.service:app --host 127.0.0.1 --port 8002

# Terminal 3: FastAPI Gateway in distributed mode (port 8000)
$env:EXECUTION_MODE="distributed"
$env:ENCODER_SERVICE_URL="http://127.0.0.1:8001"
$env:DECODER_SERVICE_URL="http://127.0.0.1:8002"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**WSL / Linux (3 separate terminals):**
```bash
# Terminal 1: Encoder Service (port 8001)
source .venv-wsl/bin/activate
uvicorn app.encoder.service:app --host 127.0.0.1 --port 8001

# Terminal 2: Decoder Service (port 8002)
source .venv-wsl/bin/activate
uvicorn app.decoder.service:app --host 127.0.0.1 --port 8002

# Terminal 3: Gateway in distributed mode (port 8000)
source .venv-wsl/bin/activate
EXECUTION_MODE=distributed \
ENCODER_SERVICE_URL=http://127.0.0.1:8001 \
DECODER_SERVICE_URL=http://127.0.0.1:8002 \
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Swagger UI:
- Gateway: `http://127.0.0.1:8000/docs` (sections: **Encoder**, **Decoder**, **Combined Pipeline**, **AI Tutor**, **Models & Diagnostics**, **Health**)
- Encoder Service: `http://127.0.0.1:8001/docs`
- Decoder Service: `http://127.0.0.1:8002/docs`

---

## 4. API Endpoints

### New Separated Architecture Endpoints
| Section | Method & Path | Purpose |
| :--- | :--- | :--- |
| Encoder | `POST /api/v1/encoder/encode` | Run Encoder only; save & return `representation_id` + metadata |
| Encoder | `GET /api/v1/encoder/health` | Encoder readiness, device, metadata, cache stats |
| Encoder | `GET /api/v1/encoder/representations/{id}` | Inspect stored representation metadata |
| Encoder | `DELETE /api/v1/encoder/representations/{id}` | Remove stored representation |
| Decoder | `POST /api/v1/decoder/decode` | Run Decoder only from saved `representation_id` |
| Decoder | `GET /api/v1/decoder/health` | Decoder readiness, device, checkpoint metadata |
| Combined Pipeline | `POST /api/v1/pipeline/generate` | Sequential Encoder → Hidden States → Decoder |
| Models & Diagnostics | `GET /api/v1/models/info` | Full compatibility, memory, and readiness diagnostics |

### Preserved AI Tutor Endpoints
| Feature | Method & Path | Payload |
| :--- | :--- | :--- |
| Health | `GET /health` | — |
| 1. Text Tutoring | `POST /api/v1/tutor/text` | JSON (`question`, `level`, `subject`) |
| 2. Image Analysis | `POST /api/v1/tutor/image` | Multipart (`file`, `level`, `question`) |
| 3. Audio Answer Evaluation | `POST /api/v1/tutor/audio` | Multipart (`file`, `question`, `level`, `expected_answer`) |
| 4. Video Analysis | `POST /api/v1/tutor/video` | Multipart (`file`, `level`, `question`) |
| 5. PDF Document Analysis | `POST /api/v1/tutor/document` | Multipart (`file`, `level`, `question`) |
| 6. Mock Test Generation | `POST /api/v1/tutor/mock-test` | JSON (`topic`, `level`, `num_questions`) |
| 7. Knowledge Gap Identification | `POST /api/v1/tutor/knowledge-gaps` | JSON (`topic`, `student_response`, `level`, `reference_answer`) |

---

## 5. Independent Export & Training Scripts

All scripts reuse pretrained weights and support checkpoint compatibility validation via `training/checkpoint_utils.py`.

```powershell
# Export separated Encoder & Decoder weights from pretrained FLAN-T5 + merged LoRA
python -m training.export_split_models --local-only

# 1. Encoder-only fine-tuning (task + difficulty heads; never loads Decoder)
python -m training.train_encoder --epochs 3 --batch-size 8 --lr 5e-5 --freeze-bottom-layers 4

# 2. Decoder-only fine-tuning (caches frozen encoder representations once, then unloads Encoder)
python -m training.train_decoder --epochs 3 --batch-size 8 --lr 5e-5

# 3. Joint fine-tuning (separate encoder/decoder LRs and independent checkpoints)
python -m training.train_joint --epochs 3 --batch-size 4 --encoder-lr 2e-5 --decoder-lr 5e-5

# Deterministic parity benchmark (Combined FLAN-T5+LoRA vs Split Encoder+Decoder)
python -m training.compare_architectures --num-samples 7 --max-new-tokens 96
```

---

## 6. Verified Parity Benchmark & Test Results

Measured on **NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA)**, Python 3.14.2, `transformers 5.25.1`, deterministic greedy decoding (`num_beams=1`, `do_sample=False`, `max_new_tokens=96`), across 7 held-out test examples (one per tutoring task). Full data in `artifacts/parity_report.json`.

| Metric | Original Combined (`flan-t5-small + LoRA`) | Separated (`IndependentT5Encoder + Decoder`) |
| :--- | :---: | :---: |
| Parameters | 76,961,152 | 35,332,800 (Encoder) + 58,077,888 (Decoder) = 93,410,688* |
| Encoder Hidden-State Max Abs Diff | — | **`0.0`** |
| Decoder Logits Max Abs Diff | — | **`0.0`** |
| Exact Output Match Rate | — | **`7 / 7 (100.0%)`** |
| Token F1 vs. Combined Model | — | **`1.0000`** |
| Avg Encoder Latency | (bundled) | **69.76 ms** |
| Avg Decoder Latency | (bundled) | 7,931.00 ms** |
| Avg Total Latency | 2,768.21 ms | 8,000.76 ms** |

\* *Split total includes an independent copy of `shared.weight` (16.4M params, `32128 × 512`) inside the Decoder so both components run with zero shared memory.*

\** *The current standalone autoregressive loop passes `use_cache=False` (recomputing prefix tokens per step) for strict compatibility across `transformers 4.x` and `5.x`. Implementing incremental `EncoderDecoderCache` reuse in `app/decoder/generation.py` is the primary optimization opportunity to match or beat the combined HF `generate()` latency.*

### Running Tests
```powershell
# Unit, API, pipeline, and standalone microservice tests (offline)
python -m pytest -v

# Real-model end-to-end tests using exported models/encoder and models/decoder
$env:RUN_REAL_MODEL_TESTS="1"; python -m pytest tests/test_e2e_real_models.py -v
```

Latest unit/API/pipeline/service run: **`42 passed, 2 skipped in 12.01s`** (baseline before refactor: `22 passed, 1 skipped`).

Latest real-model E2E run (`RUN_REAL_MODEL_TESTS=1`): **`2 passed in 109.33s`**.

---

## 7. Documented Limitations
1. **Autoregressive Latency Overhead:** The standalone decoder generation loop uses `use_cache=False` for cross-version `transformers` stability, making decoding ~2.9× slower than Hugging Face's cached `generate()` on 96-token sequences.
2. **Duplicate Embedding Footprint:** Independent processes hold separate `shared.weight` copies (`~63 MB` in fp32) to guarantee strict memory isolation.
3. **Scanned PDFs (No OCR):** `PyMuPDF` extracts embedded digital text streams only; image-only PDFs return HTTP `422` (`empty_content`).
4. **Image Captioning vs. Dense OCR:** BLIP describes visual scenes/diagrams rather than transcribing dense equations or small table text.
5. **Video Audio Track:** `/api/v1/tutor/video` analyzes sampled visual frames only; use `/api/v1/tutor/audio` for spoken answer transcription.
6. **Base Model Capacity (`google/flan-t5-small`):** ~77M base parameters excel at structured formatting (99.33% compliance) but may produce concise explanations on complex advanced prompts.
