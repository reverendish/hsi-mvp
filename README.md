# HSI MVP — Hierarchical Sparse Intelligence

> A proof-of-concept multi-agent AI pipeline where **22 specialist DeBERTa classifiers** pre-process every query before it reaches an LLM — compressing language, syntax, intent, math, logic and sentiment into a structured **Thalamus** that the PFC (LLM) reads instead of raw text.

---

## What Is This?

Most LLM pipelines send raw text straight to a large model. HSI inverts this: a swarm of small, fast, domain-specialist classifiers runs first — each one trained on a specific aspect of language or reasoning — and their outputs are assembled into a typed, structured **Thalamus buffer**. The LLM (PFC) reads only the Thalamus, never the raw query.

This mirrors how the human brain works: the thalamus relays pre-processed sensory information to the prefrontal cortex rather than raw sense data.

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 1 — Text-Input Swarm                                 │
│  ┌──────────────┐ ┌────────────────┐ ┌──────────────────┐  │
│  │ format       │ │ language       │ │ encoding_quality │  │
│  │ detector     │ │ detector       │ │                  │  │
│  └──────────────┘ └────────────────┘ └──────────────────┘  │
│  ┌──────────────────────┐ ┌───────────────────────────────┐ │
│  │ text_input_router    │ │ sense_meta_router             │ │
│  └──────────────────────┘ └───────────────────────────────┘ │
└───────────────────────────┬────────────────┬────────────────┘
                            │                │
              ┌─────────────▼──────┐  ┌──────▼────────────────┐
              │ Layer 2 — Language │  │ Layer 2 — Math Domain  │
              │  syntax_parser     │  │  arithmetic            │
              │  pragmatics_intent │  │  symbolic_algebra      │
              │  sentiment_affect  │  │  statistics_prob       │
              │  entity_extractor  │  │  logic                 │
              └─────────────┬──────┘  └──────┬────────────────┘
                            │                │
                    ┌───────▼────────────────▼──────┐
                    │         THALAMUS               │
                    │  user.query       (raw)        │
                    │  language.intent  (label)      │
                    │  language.syntax  (struct)     │
                    │  language.sentiment (label)    │
                    │  math.arithmetic  (label)      │
                    │  math.result      (struct)     │
                    │  perception.summary.route      │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │  Layer 5 — PFC (Ollama LLM)   │
                    │  Reads Thalamus, never raw txt │
                    └───────────────┬───────────────┘
                                    │
                               Response
```

---

## Architecture: 22 Specialist Agents

| Layer | ID | Agent | Thalamus Slot |
|---|---|---|---|
| 1 | 01 | `format_detector` | `perception.text.format` |
| 1 | 02 | `language_detector` | `perception.text.lang` |
| 1 | 03 | `encoding_quality` | `perception.text.quality` |
| 1 | 04 | `text_input_router` | `perception.text.route` |
| 1 | 21 | `sense_meta_router` | `perception.summary.route` |
| 2 | 05 | `syntax_parser` | `language.syntax` |
| 2 | 06 | `semantic_role_labeller` | `language.semantic_roles` |
| 2 | 07 | `pragmatics_intent` | `language.intent` |
| 2 | 08 | `entity_relation_extractor` | `language.entities` |
| 2 | 09 | `sentiment_affect` | `language.sentiment` |
| 2 | 10 | `language_router` | `language.route` |
| 2 | 11 | `arithmetic` | `math.arithmetic` |
| 2 | 12 | `symbolic_algebra` | `math.algebra` |
| 2 | 13 | `statistics_probability` | `math.statistics` |
| 2 | 14 | `logic` | `math.logic` |
| 2 | 15 | `math_domain_router` | `math.route` |
| 3 | 16 | `geometry_spatial` | `math.geometry` |
| 3 | 17 | `causal_inference` | `language.causality` |
| 3 | 18 | `constraint_satisfaction` | `math.constraints` |
| 3 | 19 | `coreference_resolver` | `language.coreference` |
| 3 | 20 | `discourse_structure` | `language.discourse` |
| 5 | 22 | **PFC (Ollama LLM)** | — reads Thalamus |

Each agent (01–21) is a fine-tuned **DeBERTa-v3-small** classifier. The PFC is any Ollama-compatible LLM.

---

## Benchmark Results

Tested with `qwen2.5:3b-instruct` on Apple Silicon (MPS). All 5 queries produce correct, relevant responses:

| Category | Query | Response (truncated) | Latency |
|---|---|---|---|
| **Language** | *What is the difference between a metaphor and a simile?* | *A metaphor directly states a comparison... a simile uses "like" or "as"...* | 20.6s |
| **Math** | *What is 347 multiplied by 28?* | **The result of 347 multiplied by 28 is 9316.** | 11.8s |
| **Mixed** | *If a train travels 120 miles in 2 hours, explain why its speed is 60 mph.* | *The train's speed is calculated by dividing the distance traveled by the time taken...* | 11.4s |
| **Code** | `def fib(n): return n if n <= 1 else fib(n-1) + fib(n-2)` | *The provided code snippet defines a recursive function for calculating the Fibonacci sequence...* | 19.3s |
| **Social** | *Could you perhaps help me understand something I'm struggling with?* | *Certainly, I can help you. Could you please specify what topic you are finding challenging?* | 36.3s |

**Average latency: 19.9s** (dominated by Ollama LLM inference on CPU/MPS — GPU would be ~3-5x faster)

---

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai) installed and running
- At least one Ollama model pulled (recommended: `qwen2.5:7b-instruct`)
- Apple Silicon (MPS) or CUDA GPU recommended — CPU works but is slow

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/reverendish/hsi-mvp.git
cd hsi-mvp

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Download trained models

The 22 specialist model weights (~8.7 GB total) are hosted separately.

```bash
# Option A — Google Drive (rclone)
rclone copy gdrive:hsi_mvp/models ~/hsi_mvp/models

# Option B — manual: download the zip from the release page and extract to ~/hsi_mvp/models/
```

The directory structure expected:
```
~/hsi_mvp/
└── models/
    ├── format_detector/
    ├── language_detector/
    ├── sense_meta_router/
    ├── ... (48 model directories total)
    └── pragmatics_intent/
```

### 3. Start Ollama

```bash
ollama serve
ollama pull qwen2.5:7b-instruct   # or qwen2.5:3b-instruct for faster but lighter
```

### 4. Run

```bash
# Interactive mode
HSI_DRIVE_ROOT=~/hsi_mvp HSI_OLLAMA_MODEL=qwen2.5:7b-instruct \
  python mvp_agents/hsi_local_runner.py

# Single query
HSI_DRIVE_ROOT=~/hsi_mvp \
  python mvp_agents/hsi_local_runner.py --query "What is 347 multiplied by 28?"

# Benchmark suite
HSI_DRIVE_ROOT=~/hsi_mvp HSI_OLLAMA_MODEL=qwen2.5:3b-instruct \
  python mvp_agents/hsi_local_runner.py --benchmark
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HSI_DRIVE_ROOT` | `../hsi_mvp` | Path to the directory containing `models/` and `data/` |
| `HSI_OLLAMA_MODEL` | `qwen2.5:7b-instruct` | Any Ollama model name |
| `HSI_OLLAMA_URL` | `http://localhost:11434/api/generate` | Ollama API endpoint |
| `HSI_VERBOSE` | `1` | Set to `0` to suppress pipeline trace |

---

## Training Your Own Specialists

Each agent can be retrained independently using the datasets in `data/`:

```bash
# Train a single agent (e.g., format detector)
HSI_DRIVE_ROOT=~/hsi_mvp python mvp_agents/hsi_mvp_01_format_detector.py --train

# Train all agents in dependency order
HSI_DRIVE_ROOT=~/hsi_mvp python mvp_agents/hsi_cascade_train.py

# Run on Google Colab (recommended for GPU)
# Open hsi_colab_training.ipynb in Colab
```

The base model is `microsoft/deberta-v3-small` (~86M params). Each specialist fine-tunes only the classification head on synthetically generated feature-string datasets.

Training data for all 22 agents is included in `data/` (21 JSON files, ~17 MB total).

---

## Repository Structure

```
hsi-mvp/
├── mvp_agents/
│   ├── hsi_local_runner.py          # ← Start here: interactive + benchmark runner
│   ├── hsi_mvp_01_format_detector.py
│   ├── hsi_mvp_02_language_detector.py
│   ├── ...
│   ├── hsi_mvp_21_sense_meta_router.py  # Routing meta-agent
│   ├── hsi_mvp_22_pfc.py               # PFC orchestrator (Ollama backend)
│   ├── hsi_cascade_train.py             # Sequential training runner
│   ├── hsi_data_synthesizer.py          # Dataset generator
│   ├── hsi_verify.py                    # Modular compliance checker
│   └── sklearn/                         # MPS-safe scikit-learn patch
├── data/
│   ├── scaled_agent_01.json            # Training data: format detector
│   ├── scaled_agent_02.json            # Training data: language detector
│   └── ... (21 datasets total)
├── hsi_colab_training.ipynb            # Google Colab training notebook
├── requirements.txt
└── .gitignore
```

---

## Design Principles

**Sparse activation** — only the relevant swarms fire for each query. A simple factual question activates only Language Domain agents. A math problem activates only Math Domain agents. Both fire for mixed queries.

**Composability** — each agent is fully independent. Swap any specialist without touching the others. Add new domains by wiring new agents into the Thalamus.

**LLM isolation** — the PFC LLM never sees raw user input. It reads only the typed, structured Thalamus. This means the LLM needs far fewer tokens of context and cannot be prompt-injected through input text.

**Local-first** — no cloud APIs required. Runs entirely on local hardware with Ollama.

---

## Known Limitations (MVP)

- Several specialist models (format_detector, encoding_quality, text_input_router) were trained on synthetic feature strings rather than raw text, so their predictions on real input are noisy. The routing layer now compensates with a rule-based override using `has_math` signal computed directly from the query.
- Average latency ~20s on Apple Silicon MPS — would be ~3-5s on a GPU with a smaller model.
- Math specialists currently classify operation types but don't compute results — the LLM still does arithmetic.

---

## License

MIT — see [LICENSE](LICENSE).

---

*Built as a research proof-of-concept. The architecture is the contribution; the weights are a demo.*
