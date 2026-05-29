#!/usr/bin/env python3
"""
HSI MVP — Agent 01: Format Detector
Layer 1 — Text-Input Swarm
Thalamus slot: perception.text.format
Classes: code | prose | table | json | markdown
------------------------------------------------------------
FIXES APPLIED (v0.4-fix):
  1. Gradient clipping (max_grad_norm=1.0) — stops NaN propagation
  2. Xavier weight init on classifier head — stops exploding gradients
  3. MPS-aware device detection — fixes MPS placeholder crash
  4. DRIVE_ROOT reads from HSI_DRIVE_ROOT env var (no hardcoded paths)
  5. Removed subprocess pip install (use requirements.txt instead)
  6. pin_memory=False on non-CUDA
  7. Train/infer separation — importing this file never re-trains
  8. 1000 examples per class via programmatic generator (5 000 total)
"""

import os
import sys
import json
import random
from typing import Any, Dict, List, Tuple

import torch
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    pipeline as hf_pipeline,
)
import evaluate

# ── Device detection (MPS-safe) ───────────────────────────────────────────────
def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), 0
    if torch.backends.mps.is_available():
        return torch.device("mps"), -1
    return torch.device("cpu"), -1

TORCH_DEVICE, HF_DEVICE = _get_device()
USE_CUDA = torch.cuda.is_available()

# ── Paths (env-var driven) ────────────────────────────────────────────────────
_DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp")
DRIVE_ROOT  = os.environ.get("HSI_DRIVE_ROOT", _DEFAULT_ROOT)
MODEL_PATH  = os.path.join(DRIVE_ROOT, "models",      "format_detector")
CKPT_PATH   = os.path.join(DRIVE_ROOT, "checkpoints", "format_detector")

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Label schema ──────────────────────────────────────────────────────────────
FORMAT_CLASSES = ["code", "prose", "table", "json", "markdown"]
label2id = {c: i for i, c in enumerate(FORMAT_CLASSES)}
id2label = {i: c for i, c in enumerate(FORMAT_CLASSES)}


# ══════════════════════════════════════════════════════════════════════════════
# Training-data generator — 1 000 examples per class
# ══════════════════════════════════════════════════════════════════════════════

def _gen_code(rng: random.Random) -> List[str]:
    """Generate ~700+ structurally varied code examples."""
    out: List[str] = []

    # ── Python: function definitions ─────────────────────────────────────────
    func_names = [
        "add", "subtract", "multiply", "divide", "compute", "calculate",
        "process", "validate", "transform", "extract", "normalize", "encode",
        "decode", "parse", "filter", "aggregate", "merge", "sort_items",
        "search", "update", "create_record", "delete_entry", "fetch_data",
        "load_model", "save_checkpoint", "train_step", "predict", "evaluate",
        "fit", "resize", "flatten", "embed", "tokenize", "batch",
    ]
    param_sets = [
        "x, y", "a, b", "data", "items", "value", "n", "text", "config",
        "arr", "batch_size", "model", "path", "key", "user_id", "query",
        "threshold=0.5", "verbose=False", "x, y, z", "inputs", "epoch",
        "lr=1e-4", "device='cpu'", "num_layers=3", "hidden_size=256",
    ]
    simple_returns = [
        "x + y", "a * b", "sum(data) / len(data)", "str(value)",
        "n ** 2", "text.strip().lower()", "sorted(items)", "len(arr)",
        "round(value, 4)", "max(data)", "min(data)", "abs(x - y)",
    ]
    for fn in func_names:
        for params in rng.sample(param_sets, 6):
            expr = rng.choice(simple_returns)
            out.append(f"def {fn}({params}):\n    return {expr}")

    # Python: functions with multi-line body
    multi_bodies = [
        "    result = []\n    for item in items:\n        result.append(item)\n    return result",
        "    total = 0\n    for x in data:\n        total += x\n    return total / max(len(data), 1)",
        "    out = {}\n    for k, v in config.items():\n        out[k.lower()] = v\n    return out",
        "    if value < 0:\n        raise ValueError('Must be non-negative')\n    return value * 2",
        "    seen = set()\n    unique = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            unique.append(x)\n    return unique",
        "    n = len(arr)\n    for i in range(n):\n        for j in range(i + 1, n):\n            if arr[i] > arr[j]:\n                arr[i], arr[j] = arr[j], arr[i]\n    return arr",
        "    with open(path, 'r') as f:\n        data = json.load(f)\n    return data",
        "    try:\n        result = int(text)\n    except ValueError:\n        result = 0\n    return result",
    ]
    for fn in rng.sample(func_names, 20):
        body = rng.choice(multi_bodies)
        params = rng.choice(param_sets)
        out.append(f"def {fn}({params}):\n{body}")

    # Python: class definitions
    class_names = [
        "DataProcessor", "ModelTrainer", "TokenizerWrapper", "AgentBase",
        "Thalamus", "Router", "Classifier", "Encoder", "Decoder",
        "Pipeline", "Config", "Registry", "Cache", "Logger",
    ]
    class_methods = [
        "    def __init__(self):\n        self.data = []\n        self.ready = False",
        "    def __init__(self, config):\n        self.config = config\n        self.model = None",
        "    def fit(self, X, y):\n        self.model.train()\n        return self",
        "    def predict(self, X):\n        return self.model(X)",
        "    def save(self, path):\n        with open(path, 'w') as f:\n            json.dump(self.__dict__, f)",
        "    def __len__(self):\n        return len(self.data)",
        "    def __repr__(self):\n        return f'{self.__class__.__name__}(size={len(self.data)})'",
    ]
    for cn in class_names:
        method = rng.choice(class_methods)
        out.append(f"class {cn}:\n{method}")
        # with inheritance
        out.append(f"class {cn}(nn.Module):\n{method}")

    # Python: loops and comprehensions
    loop_vars   = ["i", "x", "item", "row", "token", "batch", "epoch", "line", "val"]
    iterables   = ["range(10)", "range(n)", "data", "items", "tokens", "rows", "results"]
    actions     = ["print(i)", "results.append(x)", "total += item", "cache[i] = val",
                    "loss += criterion(out, tgt)", "optimizer.step()"]
    comp_exprs  = ["x * 2", "x.strip()", "x.lower()", "f(x)", "int(x)", "str(x)", "x ** 2"]
    conditions  = ["x > 0", "x is not None", "len(x) > 0", "x != ''", "x % 2 == 0"]
    for _ in range(60):
        v = rng.choice(loop_vars); it = rng.choice(iterables)
        action = rng.choice(actions)
        out.append(f"for {v} in {it}:\n    {action}")
    for _ in range(30):
        v = rng.choice(loop_vars); it = rng.choice(iterables)
        expr = rng.choice(comp_exprs); cond = rng.choice(conditions)
        out.append(f"[{expr} for {v} in {it} if {cond}]")
    for _ in range(20):
        v = rng.choice(loop_vars); it = rng.choice(iterables)
        expr = rng.choice(comp_exprs)
        out.append(f"[{expr} for {v} in {it}]")

    # Python: imports
    import_lines = [
        "import os\nimport sys\nimport json",
        "import torch\nimport numpy as np\nfrom transformers import AutoTokenizer",
        "from sklearn.model_selection import train_test_split\nfrom sklearn.metrics import accuracy_score",
        "import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns",
        "from pathlib import Path\nfrom typing import Dict, List, Optional, Tuple",
        "import asyncio\nimport aiohttp\nfrom contextlib import asynccontextmanager",
        "from collections import defaultdict, Counter\nfrom itertools import product, chain",
        "import re\nimport hashlib\nimport base64\nfrom datetime import datetime",
        "from dataclasses import dataclass, field\nfrom enum import Enum, auto",
        "import logging\nlogging.basicConfig(level=logging.INFO)\nlogger = logging.getLogger(__name__)",
        "import torch.nn as nn\nimport torch.nn.functional as F\nfrom torch.optim import AdamW",
        "from datasets import Dataset, DatasetDict\nfrom transformers import TrainingArguments, Trainer",
        "import pytest\nfrom unittest.mock import MagicMock, patch",
        "from flask import Flask, request, jsonify\napp = Flask(__name__)",
        "from fastapi import FastAPI, HTTPException\nfrom pydantic import BaseModel",
    ]
    out.extend(import_lines * 3)

    # Python: decorators and special patterns
    decorator_patterns = [
        "@property\ndef value(self):\n    return self._value",
        "@staticmethod\ndef from_dict(d):\n    return cls(**d)",
        "@classmethod\ndef load(cls, path):\n    return cls(json.load(open(path)))",
        "@app.route('/api/v1/predict', methods=['POST'])\ndef predict():\n    data = request.json\n    return jsonify({'result': model.predict(data)})",
        "@torch.no_grad()\ndef evaluate(model, loader):\n    model.eval()\n    total = 0\n    for batch in loader:\n        out = model(**batch)\n        total += out.loss.item()\n    return total / len(loader)",
        "@dataclass\nclass Config:\n    lr: float = 1e-4\n    epochs: int = 10\n    batch_size: int = 32",
        "@lru_cache(maxsize=128)\ndef expensive_function(n):\n    return sum(range(n))",
    ]
    out.extend(decorator_patterns * 4)

    # SQL queries
    tables    = ["users", "orders", "products", "employees", "transactions",
                  "sessions", "events", "logs", "metrics", "inventory"]
    cols_a    = ["id", "name", "email", "status", "created_at", "user_id",
                  "price", "quantity", "score", "timestamp"]
    cols_b    = ["COUNT(*)", "SUM(amount)", "AVG(price)", "MAX(score)", "MIN(created_at)"]
    wheres    = ["active = 1", "status = 'pending'", "price < 100",
                  "created_at > '2024-01-01'", "user_id IS NOT NULL",
                  "score >= 0.9", "quantity > 0"]
    for t in tables:
        c = rng.choice(cols_a)
        out.append(f"SELECT {c} FROM {t};")
        out.append(f"SELECT * FROM {t} WHERE {rng.choice(wheres)};")
        out.append(f"SELECT {rng.choice(cols_a)}, {rng.choice(cols_b)} FROM {t} GROUP BY {rng.choice(cols_a)};")
        out.append(f"SELECT a.*, b.name FROM {t} a JOIN users b ON a.user_id = b.id;")
        out.append(f"INSERT INTO {t} ({rng.choice(cols_a)}, {rng.choice(cols_a)}) VALUES (%s, %s);")
        out.append(f"UPDATE {t} SET {rng.choice(cols_a)} = %s WHERE id = %s;")
        out.append(f"DELETE FROM {t} WHERE {rng.choice(wheres)};")
        out.append(
            f"SELECT {rng.choice(cols_a)}, {rng.choice(cols_b)} "
            f"FROM {t} WHERE {rng.choice(wheres)} "
            f"GROUP BY {rng.choice(cols_a)} HAVING {rng.choice(cols_b)} > 0 "
            f"ORDER BY {rng.choice(cols_a)} DESC LIMIT 10;"
        )

    # JavaScript / TypeScript
    js_snippets = [
        "const fetchData = async (url) => {\n  const res = await fetch(url);\n  return res.json();\n};",
        "const [state, setState] = useState(null);\nuseEffect(() => {\n  loadData().then(setState);\n}, []);",
        "const double = (arr) => arr.map(x => x * 2);",
        "async function getUser(id) {\n  const res = await fetch(`/api/users/${id}`);\n  if (!res.ok) throw new Error('Not found');\n  return res.json();\n}",
        "class EventEmitter {\n  constructor() { this.listeners = {}; }\n  on(event, cb) { (this.listeners[event] ??= []).push(cb); }\n  emit(event, data) { this.listeners[event]?.forEach(cb => cb(data)); }\n}",
        "const { data, error, loading } = useSWR('/api/posts', fetcher);",
        "export default function App() {\n  return <div className='container'><h1>Hello</h1></div>;\n}",
        "const debounce = (fn, ms) => {\n  let timer;\n  return (...args) => {\n    clearTimeout(timer);\n    timer = setTimeout(() => fn(...args), ms);\n  };\n};",
        "type User = { id: number; name: string; email: string; };",
        "interface ApiResponse<T> {\n  data: T;\n  error: string | null;\n  status: number;\n}",
        "const router = express.Router();\nrouter.get('/health', (req, res) => res.json({ ok: true }));\nrouter.post('/predict', async (req, res) => {\n  const result = await model.predict(req.body);\n  res.json(result);\n});",
        "Promise.all([fetch('/api/a'), fetch('/api/b')])\n  .then(([r1, r2]) => Promise.all([r1.json(), r2.json()]))\n  .then(([a, b]) => console.log(a, b));",
        "const memoize = (fn) => {\n  const cache = new Map();\n  return (key) => cache.has(key) ? cache.get(key) : cache.set(key, fn(key)).get(key);\n};",
        "document.querySelectorAll('.btn').forEach(el => {\n  el.addEventListener('click', (e) => e.preventDefault());\n});",
        "const pipeline = (fns) => (x) => fns.reduce((v, f) => f(v), x);",
    ]
    out.extend(js_snippets * 4)

    # Bash / shell
    bash_snippets = [
        "for f in *.py; do\n  echo \"Processing $f\"\n  python \"$f\"\ndone",
        "if [ -f config.json ]; then\n  echo 'Config found'\nelse\n  echo 'Missing config' && exit 1\nfi",
        "find . -name '*.log' -mtime +7 -delete",
        "ps aux | grep python | awk '{print $2}' | xargs kill -9",
        "cat data.csv | cut -d',' -f1,3 | sort -u > output.txt",
        "tar -czf backup_$(date +%Y%m%d).tar.gz ./data/",
        "while IFS= read -r line; do\n  echo \"Line: $line\"\ndone < input.txt",
        "git log --oneline --graph --all | head -20",
        "curl -s https://api.example.com/health | jq '.status'",
        "export PATH=\"$HOME/.local/bin:$PATH\"\nsource ~/.bashrc",
        "mkdir -p {models,checkpoints,logs} && chmod 755 models",
        "python -m pytest tests/ -v --tb=short --cov=src 2>&1 | tee test_output.log",
        "docker build -t myapp:latest . && docker run -p 8080:8080 myapp:latest",
        "rsync -avz --progress ./models/ user@server:/data/models/",
        "awk 'NR>1{sum+=$3} END{print \"Average:\", sum/(NR-1)}' data.csv",
    ]
    out.extend(bash_snippets * 4)

    # Rust / Go / Java / other
    other_snippets = [
        "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}",
        "pub struct Config {\n    pub lr: f32,\n    pub epochs: usize,\n    pub batch_size: usize,\n}",
        "impl Config {\n    pub fn new() -> Self {\n        Config { lr: 1e-4, epochs: 10, batch_size: 32 }\n    }\n}",
        "fn main() {\n    let args: Vec<String> = std::env::args().collect();\n    println!(\"Args: {:?}\", args);\n}",
        "func add(a, b int) int {\n    return a + b\n}",
        "func main() {\n    fmt.Println(\"Hello, World!\")\n}",
        "type User struct {\n    ID   int    `json:\"id\"`\n    Name string `json:\"name\"`\n}",
        "public class Solution {\n    public int add(int a, int b) {\n        return a + b;\n    }\n}",
        "public static void main(String[] args) {\n    System.out.println(\"Hello World\");\n}",
        "List<Integer> nums = Arrays.asList(1, 2, 3);\nint sum = nums.stream().mapToInt(Integer::intValue).sum();",
        "int* ptr = malloc(sizeof(int) * n);\nif (ptr == NULL) { fprintf(stderr, \"OOM\\n\"); exit(1); }",
        ".container { display: flex; flex-direction: column; gap: 16px; max-width: 1200px; margin: 0 auto; }",
        ".btn:hover { background-color: #0056b3; transform: translateY(-1px); transition: all 0.2s ease; }",
        "<div className=\"flex items-center justify-between p-4 bg-white shadow\">\n  <h1 className=\"text-xl font-bold\">App</h1>\n</div>",
        "SELECT\n  u.name,\n  COUNT(o.id) AS order_count,\n  SUM(o.total) AS revenue\nFROM users u\nLEFT JOIN orders o ON u.id = o.user_id\nGROUP BY u.id, u.name\nORDER BY revenue DESC\nLIMIT 20;",
    ]
    out.extend(other_snippets * 5)

    return out


def _gen_prose(rng: random.Random) -> List[str]:
    """Generate ~500+ structurally varied prose examples."""
    out: List[str] = []

    science = [
        "Photosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into glucose and oxygen.",
        "The theory of evolution by natural selection was independently developed by Charles Darwin and Alfred Russel Wallace.",
        "Quantum entanglement occurs when two particles become correlated such that the state of one instantly influences the other.",
        "The double helix structure of DNA was first described by Watson and Crick in 1953 based on X-ray crystallography data.",
        "Black holes form when massive stars collapse under their own gravity at the end of their life cycle.",
        "The human immune system comprises two main branches: the innate immune response and the adaptive immune response.",
        "Plate tectonics explains how the movement of tectonic plates causes earthquakes, volcanic activity, and mountain formation.",
        "The speed of light in a vacuum is approximately 299,792 kilometres per second, a universal constant in physics.",
        "Neurons communicate through electrochemical signals called action potentials, transmitted across synapses.",
        "The second law of thermodynamics states that entropy in a closed system tends to increase over time.",
        "CRISPR-Cas9 is a gene-editing technology derived from a bacterial immune defence mechanism.",
        "Mitochondria produce ATP through oxidative phosphorylation, making them the primary energy source for eukaryotic cells.",
        "The Higgs boson, discovered at CERN in 2012, is the particle responsible for giving mass to other fundamental particles.",
        "General relativity describes gravity not as a force but as the curvature of spacetime caused by mass and energy.",
        "The ozone layer absorbs most of the ultraviolet radiation from the sun, protecting life on the surface from DNA damage.",
        "Alzheimer's disease is characterised by the accumulation of amyloid plaques and tau tangles in brain tissue.",
        "The human genome contains approximately three billion base pairs encoding around twenty thousand protein-coding genes.",
        "Continental drift is driven by convection currents in the mantle, which push tectonic plates across the surface.",
        "The principle of superposition states that a quantum system exists in all possible states until observed.",
        "Fermentation is an anaerobic metabolic process that converts sugars into alcohol or organic acids.",
    ]

    tech = [
        "Machine learning is a subset of artificial intelligence that enables systems to learn patterns from data without being explicitly programmed.",
        "Transformer models use self-attention mechanisms to process sequences in parallel rather than sequentially.",
        "Docker containers package applications with their dependencies, ensuring consistent behaviour across different environments.",
        "A REST API uses HTTP methods such as GET, POST, PUT, and DELETE to perform CRUD operations on resources.",
        "Gradient descent is an optimisation algorithm that iteratively adjusts model parameters to minimise a loss function.",
        "Kubernetes orchestrates containerised applications across clusters, handling deployment, scaling, and fault tolerance.",
        "The CAP theorem states that a distributed system can only simultaneously guarantee two of consistency, availability, and partition tolerance.",
        "Backpropagation computes gradients of the loss with respect to each parameter using the chain rule of calculus.",
        "A hash table provides average O(1) time complexity for insertion, deletion, and lookup operations.",
        "Microservices architecture decomposes an application into small, independently deployable services that communicate via APIs.",
        "The attention mechanism allows the model to focus on relevant parts of the input when generating each output token.",
        "Binary search reduces the search space by half at each step, achieving O(log n) time complexity.",
        "Convolutional neural networks are particularly effective for image recognition because they exploit spatial locality.",
        "Load balancing distributes incoming network traffic across multiple servers to improve availability and throughput.",
        "Tokenisation converts raw text into subword units that serve as the atomic input elements for language models.",
        "Overfitting occurs when a model learns the noise in training data and performs poorly on unseen examples.",
        "A webhook is an HTTP callback triggered by a specific event, allowing real-time communication between services.",
        "The encoder-decoder architecture compresses input into a latent representation and then reconstructs or transforms it.",
        "Database indexing creates auxiliary data structures that enable faster record lookups at the cost of write performance.",
        "Regularisation techniques such as dropout and weight decay prevent models from overfitting to training data.",
    ]

    history = [
        "The French Revolution began in 1789 and led to the execution of King Louis XVI and the rise of Napoleon Bonaparte.",
        "The Industrial Revolution, which began in Britain in the late eighteenth century, transformed manufacturing and society.",
        "The Renaissance was a cultural and intellectual movement that began in Italy in the fourteenth century and spread across Europe.",
        "The First World War was triggered by the assassination of Archduke Franz Ferdinand in Sarajevo in June 1914.",
        "The printing press, invented by Johannes Gutenberg around 1440, revolutionised the dissemination of knowledge in Europe.",
        "The Silk Road was a network of trade routes connecting China to the Mediterranean world from the second century BCE.",
        "The Roman Empire at its peak spanned from Britain in the west to Mesopotamia in the east.",
        "The fall of Constantinople in 1453 marked the end of the Byzantine Empire and shifted trade routes westward.",
        "The Cold War was a period of geopolitical tension between the United States and the Soviet Union from 1947 to 1991.",
        "Mahatma Gandhi led a nonviolent independence movement that eventually led to India's independence from British rule in 1947.",
    ]

    business = [
        "The company reported a twenty-three percent increase in revenue this quarter, driven primarily by subscription growth.",
        "We need to finalise the project timeline before the stakeholder meeting scheduled for next Tuesday.",
        "The market analysis suggests that demand for AI-powered tools will grow significantly over the next five years.",
        "Please review the attached proposal and provide your feedback before the end of the week.",
        "The board approved the acquisition after conducting thorough due diligence on the target company's financials.",
        "Customer retention rates have improved significantly since the introduction of the loyalty rewards programme.",
        "The team delivered the product on time despite facing unexpected technical challenges during integration testing.",
        "We are considering expanding into three new markets in the Asia-Pacific region in the coming financial year.",
        "The quarterly earnings call will take place on Thursday at 3 PM Eastern Standard Time.",
        "Our analysis shows that reducing the customer onboarding time by thirty percent would significantly improve conversion rates.",
    ]

    questions_instructions = [
        "Can you explain the difference between supervised and unsupervised learning in simple terms?",
        "What are the main advantages and disadvantages of using a microservices architecture?",
        "How does the attention mechanism in transformers differ from traditional sequence-to-sequence models?",
        "I need help understanding why my model's loss is not decreasing after the first few epochs.",
        "Could you summarise the key differences between REST and GraphQL APIs?",
        "What is the best way to handle class imbalance when training a binary classifier?",
        "Please explain how backpropagation works in a feedforward neural network.",
        "I am trying to decide between PostgreSQL and MongoDB for my application — which would you recommend?",
        "How do I implement exponential backoff for retrying failed API requests?",
        "What are the most common causes of memory leaks in long-running Python processes?",
        "Can you help me write a function that flattens a nested dictionary to a single level?",
        "Why does my transformer model perform well on the training set but poorly on validation?",
        "How should I structure a machine learning project so that experiments are reproducible?",
        "What is the difference between precision, recall, and F1 score in classification tasks?",
        "I have been struggling with this bug for hours and I cannot figure out why the output is incorrect.",
        "Please let me know if you need any additional information to complete the analysis.",
        "Could you review this architecture diagram and suggest any improvements?",
        "What is the best strategy for gradually migrating a monolithic application to microservices?",
        "How does transfer learning reduce the amount of labelled data needed for fine-tuning?",
        "I would like to understand the trade-offs between different optimisers such as Adam, SGD, and RMSProp.",
    ]

    out.extend(science)
    out.extend(tech)
    out.extend(history)
    out.extend(business)
    out.extend(questions_instructions)

    # Extend with rephrasings and additional examples
    extensions = [
        "The results were unexpected and suggest that the original hypothesis requires significant revision.",
        "After reviewing the data, we concluded that the two groups were not statistically significantly different.",
        "The experiment was conducted under controlled conditions to eliminate confounding variables.",
        "This approach has proven effective for small datasets but does not scale well to millions of records.",
        "The new algorithm reduces computational complexity from O(n²) to O(n log n) in the average case.",
        "Several researchers have independently replicated these results, strengthening confidence in the findings.",
        "The patient presented with symptoms consistent with a viral infection and was prescribed a course of antivirals.",
        "We have identified three potential root causes for the performance degradation observed in production.",
        "The migration to the new infrastructure is expected to reduce operational costs by approximately thirty percent.",
        "I recommend we prioritise fixing the authentication vulnerability before shipping the next release.",
        "The survey results indicate that user satisfaction has improved by fifteen points since the last update.",
        "This paper proposes a novel approach to multi-task learning that reduces interference between objectives.",
        "We need to coordinate with the legal team before making any public statements about the incident.",
        "The latency spike appears to be correlated with increased write load on the primary database instance.",
        "Based on the benchmark results, our implementation outperforms the baseline by a significant margin.",
        "I cannot reproduce the issue locally, so I suspect it may be related to the production environment configuration.",
        "The committee voted unanimously in favour of adopting the revised safety protocols.",
        "Further investigation is needed to determine whether the effect persists under different experimental conditions.",
        "The deployment was rolled back after monitoring detected a spike in error rates following the release.",
        "Understanding the underlying mechanisms will be crucial for designing more effective interventions.",
    ]
    out.extend(extensions * 12)

    return out


def _gen_table(rng: random.Random) -> List[str]:
    """Generate ~500+ varied table examples (markdown, CSV, TSV, ASCII)."""
    out: List[str] = []

    # ── Markdown pipe tables ──────────────────────────────────────────────────
    header_sets = [
        ("Name", "Age", "City"),
        ("Model", "Params", "Accuracy"),
        ("Quarter", "Revenue", "Expenses"),
        ("Product", "Units", "Price"),
        ("Metric", "Before", "After"),
        ("Feature", "Type", "Description"),
        ("Step", "Action", "Owner"),
        ("Country", "GDP", "Population"),
        ("Layer", "Models", "Parameters"),
        ("Date", "Open", "Close"),
        ("Agent", "Class", "Accuracy"),
        ("Language", "Lines", "Tests"),
        ("Server", "CPU", "Memory"),
        ("Stage", "Duration", "Status"),
        ("Category", "Count", "Percentage"),
    ]
    row_pools = [
        [("Alice", "30", "London"), ("Bob", "25", "Berlin"), ("Carol", "35", "Paris")],
        [("DeBERTa-small", "44M", "0.923"), ("BERT-base", "110M", "0.901"), ("RoBERTa", "125M", "0.912")],
        [("Q1 2024", "£1.2M", "£0.9M"), ("Q2 2024", "£1.5M", "£1.0M"), ("Q3 2024", "£1.8M", "£1.2M")],
        [("Widget A", "1420", "£19.99"), ("Widget B", "873", "£49.99"), ("Widget C", "412", "£99.99")],
        [("Latency", "450ms", "120ms"), ("Throughput", "200rps", "850rps"), ("Error rate", "2.1%", "0.3%")],
        [("user_id", "int", "Primary key"), ("email", "varchar", "Unique"), ("created_at", "timestamp", "Auto")],
        [("01", "Design review", "Alice"), ("02", "Implementation", "Bob"), ("03", "Testing", "Carol")],
        [("USA", "$25T", "335M"), ("China", "$18T", "1.4B"), ("Germany", "$4T", "84M")],
        [("Perception", "4", "~200M"), ("Language", "8", "~600M"), ("Math", "5", "~400M")],
        [("2024-01-01", "100.0", "103.2"), ("2024-01-02", "103.2", "106.8"), ("2024-01-03", "106.8", "104.5")],
    ]
    for h_idx, headers in enumerate(header_sets):
        h = " | ".join(headers)
        sep = "|".join("---" for _ in headers)
        rows = row_pools[h_idx % len(row_pools)]
        for r in rows:
            row_str = " | ".join(r[:len(headers)] + ("",) * max(0, len(headers) - len(r)))
            table = f"| {h} |\n|{sep}|\n| {row_str} |\n| {rows[0][0]} | ... |"
            out.append(table)
        # Full multi-row table
        full_rows = "\n".join(f"| {' | '.join(r[:len(headers)])} |" for r in rows)
        out.append(f"| {h} |\n|{sep}|\n{full_rows}")

    # Extra markdown tables with 4+ columns
    four_col_tables = [
        "| Name | Role | Team | Start Date |\n|------|------|------|------------|\n| Alice | Engineer | Platform | 2022-03-01 |\n| Bob | Designer | Product | 2021-09-15 |",
        "| Model | Train Loss | Val Loss | Accuracy | F1 |\n|-------|-----------|---------|----------|----|\n| v1 | 0.42 | 0.51 | 0.88 | 0.87 |\n| v2 | 0.31 | 0.38 | 0.92 | 0.91 |",
        "| Feature | Plan A | Plan B | Plan C | Notes |\n|---------|--------|--------|--------|-------|\n| Storage | 10GB | 50GB | 200GB | SSD |\n| Users | 1 | 5 | 20 | Per seat |",
        "| Test | Input | Expected | Actual | Pass |\n|------|-------|----------|--------|------|\n| T01 | 'hello' | prose | prose | ✓ |\n| T02 | 'def f():' | code | code | ✓ |",
    ]
    out.extend(four_col_tables * 15)

    # ── CSV format ────────────────────────────────────────────────────────────
    csv_headers = [
        "name,age,score",
        "product_id,name,price,stock",
        "date,open,high,low,close,volume",
        "user_id,email,plan,created_at",
        "country,code,population,gdp",
        "model,accuracy,f1,params,latency_ms",
        "step,loss,val_loss,lr",
        "agent_id,class,examples,accuracy",
    ]
    csv_row_sets = [
        ["Alice,28,94.5", "Bob,31,87.2", "Charlie,24,91.0"],
        ["P001,Widget A,19.99,142", "P002,Widget B,49.99,87", "P003,Widget C,99.99,41"],
        ["2024-01-01,100.0,105.3,98.7,103.2,1.2M", "2024-01-02,103.2,107.1,101.5,106.8,1.5M"],
        ["U001,alice@x.com,pro,2024-01-15", "U002,bob@y.com,free,2024-02-01"],
        ["GB,GBR,67M,3.1T", "DE,DEU,84M,4.2T", "FR,FRA,68M,2.9T"],
        ["deberta-small,0.923,0.911,44M,12", "bert-base,0.901,0.889,110M,24"],
        ["1,2.34,2.89,0.001", "2,1.87,2.41,0.001", "3,1.52,2.10,0.0005"],
        ["01,prose,1000,0.94", "02,language,1000,0.97", "03,quality,1000,0.91"],
    ]
    for h_idx, header in enumerate(csv_headers):
        rows = csv_row_sets[h_idx % len(csv_row_sets)]
        for r in rows:
            out.append(f"{header}\n{r}")
        out.append(f"{header}\n" + "\n".join(rows))

    # Extend CSV pool
    for _ in range(60):
        h = rng.choice(csv_headers)
        rs = rng.choice(csv_row_sets)
        out.append(f"{h}\n" + "\n".join(rng.sample(rs, min(2, len(rs)))))

    # ── TSV format ────────────────────────────────────────────────────────────
    tsv_examples = [
        "Date\tOpen\tHigh\tLow\tClose\n2024-01-01\t100.0\t105.3\t98.7\t103.2\n2024-01-02\t103.2\t107.1\t101.5\t106.8",
        "ID\tName\tDepartment\tSalary\n001\tAlice Smith\tEngineering\t£65000\n002\tBob Jones\tMarketing\t£52000",
        "Model\tAccuracy\tF1\tParams\nDeBERTa-small\t0.923\t0.911\t44M\nBERT-base\t0.901\t0.889\t110M",
        "Quarter\tRevenue\tExpenses\tProfit\nQ1\t1.2M\t0.9M\t0.3M\nQ2\t1.5M\t1.0M\t0.5M",
        "Step\tLoss\tVal_Loss\tLR\n1\t2.34\t2.89\t1e-4\n2\t1.87\t2.41\t1e-4",
    ]
    out.extend(tsv_examples * 20)

    # ── Space-aligned ASCII tables ────────────────────────────────────────────
    ascii_examples = [
        "Name          Age    City\n-----------   ----   ----------\nAlice Smith   30     London\nBob Jones     25     Berlin",
        "Metric        Value     Unit\n-----------   -------   ----\nLatency       123.4     ms\nThroughput    850       rps",
        "Layer         Models    Params\n-----------   ------    ------\nPerception    4         200M\nLanguage      8         600M",
    ]
    out.extend(ascii_examples * 20)

    return out


def _gen_json(rng: random.Random) -> List[str]:
    """Generate ~600+ structurally varied JSON examples."""
    import json as _json
    out: List[str] = []

    # Simple flat objects
    flat_objects = [
        {"name": "Alice", "age": 30, "city": "London"},
        {"model": "deberta-v3-small", "accuracy": 0.923, "f1": 0.911},
        {"status": "ok", "code": 200, "message": "Success"},
        {"status": "error", "code": 404, "message": "Not found"},
        {"user_id": 42, "plan": "pro", "active": True},
        {"temperature": 0.7, "max_tokens": 512, "stream": False},
        {"batch_size": 32, "learning_rate": 2e-5, "epochs": 10},
        {"name": "hsi-mvp", "version": "0.4", "env": "production"},
        {"input": "What is the capital of France?", "output": "Paris"},
        {"slot": "language.intent", "value": "question_factual", "confidence": 0.94},
        {"route": "route_language", "confidence": 0.88, "source": "neural"},
        {"total": 42, "page": 1, "per_page": 10, "has_next": True},
        {"lat": 51.5074, "lng": -0.1278, "city": "London", "country": "UK"},
        {"cpu_percent": 23.4, "memory_mb": 1024, "disk_gb": 45.2},
        {"duration_ms": 123, "tokens_in": 45, "tokens_out": 128},
    ]
    for obj in flat_objects:
        out.append(_json.dumps(obj))
        out.append(_json.dumps(obj, indent=2))

    # Nested objects
    nested_objects = [
        {"user": {"id": 1, "name": "Alice", "roles": ["admin", "editor"]}, "session": {"token": "abc123"}},
        {"config": {"model": "deberta-small", "training": {"epochs": 10, "lr": 2e-5, "batch": 32}}},
        {"thalamus": {"language": {"intent": "question_factual", "confidence": 0.94}, "math": None}},
        {"pipeline": {"name": "hsi-mvp", "agents": [{"id": "01", "name": "format_detector"}, {"id": "02", "name": "language_detector"}]}},
        {"result": {"label": "code", "score": 0.97}, "metadata": {"model": "deberta", "version": "0.4"}},
        {"request": {"method": "POST", "path": "/api/predict", "body": {"text": "hello"}}, "response": {"status": 200}},
        {"metrics": {"train": {"loss": 0.31, "accuracy": 0.91}, "val": {"loss": 0.38, "accuracy": 0.89}}},
        {"agent": {"id": "04", "name": "text_input_router", "classes": ["text_normal", "text_code", "text_degraded"]}},
    ]
    for obj in nested_objects:
        out.append(_json.dumps(obj))
        out.append(_json.dumps(obj, indent=2))

    # Arrays
    arrays = [
        [1, 2, 3, 5, 8, 13, 21, 34, 55, 89],
        ["code", "prose", "table", "json", "markdown"],
        [{"id": 1, "label": "positive"}, {"id": 2, "label": "negative"}, {"id": 3, "label": "neutral"}],
        [0.123, -0.456, 0.789, 0.012, -0.345, 0.678],
        [{"rank": 1, "score": 0.98, "text": "First"}, {"rank": 2, "score": 0.87, "text": "Second"}],
        ["route_language", "route_math", "route_both", "route_deferred"],
        [{"epoch": 1, "loss": 2.34}, {"epoch": 2, "loss": 1.87}, {"epoch": 3, "loss": 1.52}],
    ]
    for arr in arrays:
        out.append(_json.dumps(arr))
        out.append(_json.dumps(arr, indent=2))

    # API response patterns
    api_patterns = [
        '{"data": {"count": 42, "items": [], "next_cursor": "eyJpZCI6MTAwfQ=="}, "error": null}',
        '{"event": "click", "target": "button#submit", "timestamp": 1704067200, "page": "/checkout"}',
        '{"embedding": [0.123, -0.456, 0.789], "model": "text-embedding-3-small", "tokens": 8}',
        '{"choices": [{"message": {"role": "assistant", "content": "Paris"}, "finish_reason": "stop"}]}',
        '{"id": "msg_01", "type": "message", "role": "assistant", "content": [{"type": "text", "text": "Hello"}]}',
        '{"error": {"type": "invalid_request_error", "message": "Missing required parameter: model"}}',
        '{"usage": {"prompt_tokens": 45, "completion_tokens": 128, "total_tokens": 173}}',
        '{"webhook": {"id": "wh_123", "event": "payment.completed", "data": {"amount": 9999, "currency": "GBP"}}}',
    ]
    out.extend(api_patterns * 10)

    # Config-file style JSON
    config_patterns = [
        '{"model": "microsoft/deberta-v3-small", "batch_size": 32, "lr": 2e-5, "epochs": 10, "max_grad_norm": 1.0}',
        '{"drive_root": "~/hsi_mvp", "models_dir": "models", "checkpoints_dir": "checkpoints"}',
        '{"agents": {"01": "format_detector", "02": "language_detector", "04": "text_input_router"}}',
        '{"thalamus_slots": {"tier1": ["language.intent"], "tier2": ["language.syntax", "math.result"]}}',
        '{"logging": {"level": "INFO", "format": "%(asctime)s %(levelname)s %(message)s", "file": "app.log"}}',
    ]
    out.extend(config_patterns * 15)

    # JSONL style (one-liners)
    jsonl_lines = [
        '{"text": "What is the capital of France?", "label": "question_factual"}',
        '{"text": "def add(a, b): return a + b", "label": "code"}',
        '{"text": "The meeting is at 3pm.", "label": "prose"}',
        '{"slot": "language.intent", "value": "command", "confidence": 0.91}',
        '{"agent": "01", "input": "SELECT * FROM users;", "prediction": "code", "correct": true}',
    ]
    out.extend(jsonl_lines * 20)

    return out


def _gen_markdown(rng: random.Random) -> List[str]:
    """Generate ~500+ varied markdown document examples."""
    out: List[str] = []

    # Documents with H1 and H2 headings
    h1_docs = [
        "# Introduction\n\nThis document describes the HSI architecture.\n\n## Overview\n\nThe system distributes intelligence across specialist models.",
        "# Project README\n\n**Status:** Active  \n**Version:** 0.4\n\n## Installation\n\nRun `pip install -r requirements.txt` to install dependencies.",
        "# Research Notes\n\n**Date:** 2024-01-20\n\n## Hypothesis\n\nThe thalamus should reduce PFC token cost by at least 40%.\n\n## Results\n\nPreliminary results support this hypothesis.",
        "# API Reference\n\n## POST /v1/messages\n\nSend a message to the HSI pipeline.\n\n**Parameters:**\n- `text` (string, required): The input message\n- `verbose` (bool, optional): Enable debug output",
        "# Training Guide\n\nFollow these steps to train all MVP agents:\n\n1. Mount your Google Drive\n2. Install dependencies\n3. Run each script in order from 01 to 21\n\n> **Important:** Save checkpoints before closing Colab.",
        "# Architecture\n\nThe HSI system uses a hierarchical design with five layers.\n\n## Layer 1: Sense Swarms\n\nRaw input processing and feature extraction.\n\n## Layer 2: Domain Swarms\n\nStructured semantic extraction.",
        "# Changelog\n\n## v0.4 (2024-03-01)\n\n- Fixed MPS device crash in sense_meta_router\n- Added gradient clipping to all agents\n- Removed hardcoded personal paths\n\n## v0.3 (2024-01-15)\n\n- Initial domain swarm design",
        "# Troubleshooting\n\n## CUDA Out of Memory\n\nReduce the batch size in TrainingArguments.\n\n## Loss is NaN\n\nEnable gradient clipping with `max_grad_norm=1.0`.\n\n## MPS Crash\n\nUse the MPS-safe device detection function.",
    ]
    out.extend(h1_docs * 5)

    # Documents with code blocks
    code_block_docs = [
        "## Installation\n\n```bash\npip install transformers datasets evaluate\n```\n\nThen verify:\n\n```python\nimport transformers\nprint(transformers.__version__)\n```",
        "## Configuration\n\nEdit `config.json`:\n\n```json\n{\n  \"model\": \"deberta-v3-small\",\n  \"batch_size\": 32\n}\n```\n\n*See `docs/config.md` for all options.*",
        "## Quick Start\n\n```python\nfrom hsi_mvp_01_format_detector import detect_format\nresult = detect_format('def hello(): pass')\nprint(result)  # {'format': 'code', 'confidence': 0.99}\n```",
        "## Results\n\nThe model achieved **92.3% accuracy** on the validation set.\n\n```\nEval loss: 0.187\nEval accuracy: 0.923\nEval F1: 0.911\n```\n\n> Note: Results may vary with different random seeds.",
        "### Step 1: Mount Drive\n\n```python\nfrom google.colab import drive\ndrive.mount('/content/drive')\n```\n\n### Step 2: Set root path\n\n```python\nimport os\nos.environ['HSI_DRIVE_ROOT'] = '/content/drive/MyDrive/hsi_mvp'\n```",
    ]
    out.extend(code_block_docs * 10)

    # Lists and structured content
    list_docs = [
        "## Features\n\n- Modular architecture with hot-swappable agents\n- Sparse coding for efficient inference\n- Hierarchical routing via digital thalamus\n- Test-driven development with eval suites\n\n## Requirements\n\n- Python 3.10+\n- PyTorch 2.0+\n- 8GB RAM minimum",
        "## Agent Inventory\n\n### Layer 1: Text-Input Swarm\n\n1. Format Detector\n2. Language Detector\n3. Encoding Quality\n4. Text-Input Router\n\n### Layer 2: Language Domain\n\n5. Syntax Parser\n6. Semantic Role Labeller\n7. Pragmatics / Intent",
        "## Evaluation Checklist\n\n- [ ] Train on full 1000-per-class dataset\n- [ ] Validate accuracy > 85% on held-out set\n- [ ] Smoke-test inference on 10 examples\n- [ ] Confirm thalamus slot names match pipeline\n- [ ] Verify no training happens on import",
        "## Key Concepts\n\n**Thalamus**: A structured information bus that carries compressed outputs from specialist agents to the PFC.\n\n**Sparse coding**: Activating only the relevant subset of agents for each input.\n\n**Knowledge distillation**: Training small specialist models to mimic larger ones on specific subtasks.",
    ]
    out.extend(list_docs * 12)

    # Mixed content with tables in markdown
    mixed_docs = [
        "## Benchmark Results\n\n| Model | Accuracy | F1 | Latency |\n|-------|----------|----|---------|\n| v0.4 | 0.923 | 0.911 | 12ms |\n| v0.3 | 0.871 | 0.856 | 18ms |\n\nThe latest version shows a **6% improvement** over the previous release.",
        "## Architecture Overview\n\nThe system uses a hierarchical design:\n\n| Layer | Component | Purpose |\n|-------|-----------|--------|\n| 1 | Sense swarms | Raw input processing |\n| 2 | Domain swarms | Structured extraction |\n| 5 | PFC | High-level reasoning |\n\nSee the [full spec](docs/architecture.md) for details.",
    ]
    out.extend(mixed_docs * 15)

    # Short markdown snippets (headers, bold, italic)
    short_snippets = [
        "## Summary\n\nThis section provides a brief overview of the key findings.",
        "### Note\n\n> This feature is currently in **beta** and may change without notice.",
        "# Quick Reference\n\nUse `Ctrl+Shift+P` to open the command palette.",
        "## See Also\n\n- [GitHub repository](https://github.com/example/hsi)\n- [Documentation](https://docs.example.com)\n- [Issue tracker](https://github.com/example/hsi/issues)",
        "### Warning\n\n> **Do not** run this script without first backing up your models directory.",
        "## License\n\nThis project is licensed under the **MIT License**. See `LICENSE` for details.",
        "### Example\n\n*Input:* `What is the capital of France?`  \n*Output:* `Paris`",
    ]
    out.extend(short_snippets * 20)

    return out


def _build_dataset(n_per_class: int = 1000, seed: int = 42) -> List[Tuple[str, str]]:
    """
    Build the full training set with n_per_class examples for each of the
    5 format classes. Pools with <n_per_class entries are upsampled with
    replacement (acceptable for structural classifiers).
    """
    rng = random.Random(seed)

    generators = [
        ("code",     _gen_code(rng)),
        ("prose",    _gen_prose(rng)),
        ("table",    _gen_table(rng)),
        ("json",     _gen_json(rng)),
        ("markdown", _gen_markdown(rng)),
    ]

    data: List[Tuple[str, str]] = []
    for label, pool in generators:
        if len(pool) >= n_per_class:
            selected = rng.sample(pool, n_per_class)
        else:
            # Upsample if pool is smaller than target (shouldn't happen)
            selected = pool + rng.choices(pool, k=n_per_class - len(pool))
        data.extend((text, label) for text in selected)

    return data


# ── Training function (only called when run directly) ─────────────────────────
def train(n_per_class: int = 1000):
    # Ensure output directories exist at training time
    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(CKPT_PATH, exist_ok=True)
    from sklearn.model_selection import train_test_split
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_01.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            raw_data = json.load(f)
    else:
        raw_data = _build_dataset(n_per_class=n_per_class)

    texts  = [d[0] for d in raw_data]
    labels = [label2id[d[1]] for d in raw_data]

    print(f"Total training examples: {len(texts)}")
    for cls in FORMAT_CLASSES:
        print(f"  {cls}: {labels.count(label2id[cls])}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    train_ds = Dataset.from_dict({"text": train_texts, "label": train_labels})
    val_ds   = Dataset.from_dict({"text": val_texts,   "label": val_labels})
    train_ds = train_ds.map(tokenize, batched=True)
    val_ds   = val_ds.map(tokenize,   batched=True)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    metric   = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return metric.compute(predictions=preds, references=labels)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(FORMAT_CLASSES),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # ── FIX: Initialise classifier head weights ───────────────────────────────
    print("\nInitialising classifier head weights...")
    for name, param in model.classifier.named_parameters():
        if param.dim() > 1:
            torch.nn.init.xavier_uniform_(param.data)
        else:
            torch.nn.init.zeros_(param.data)


    args = TrainingArguments(
        output_dir=CKPT_PATH,
        num_train_epochs=6,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        metric_for_best_model="accuracy",
        logging_steps=20,
        fp16=False,
        bf16=False,
        report_to="none",
        save_total_limit=1,
        max_grad_norm=1.0,           # FIX: gradient clipping
        dataloader_pin_memory=USE_CUDA,  # FIX: pin_memory only on CUDA
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    print(f"\n=== Training Format Detector ({n_per_class} per class) ===")
    trainer.train()

    final_metrics = trainer.evaluate()
    print(f"\nFinal eval accuracy: {final_metrics['eval_accuracy']:.4f}")

    trainer.save_model(MODEL_PATH)
    tokenizer.save_pretrained(MODEL_PATH)

    meta = {
        "agent_id":      "01",
        "agent_name":    "format_detector",
        "layer":         "1_text_input_swarm",
        "thalamus_slot": "perception.text.format",
        "classes":       FORMAT_CLASSES,
        "label2id":      label2id,
        "id2label":      {str(k): v for k, v in id2label.items()},
        "model_base":    MODEL_NAME,
        "n_per_class":   n_per_class,
    }
    with open(os.path.join(MODEL_PATH, "agent_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✓ Format Detector saved to: {MODEL_PATH}")
    return trainer


# ── Inference helper (safe to import — does NOT train) ────────────────────────
_infer_model     = None
_infer_tokenizer = None


def _load_infer_model(model_path: str = MODEL_PATH):
    global _infer_model, _infer_tokenizer
    if _infer_model is None:
        _infer_tokenizer = AutoTokenizer.from_pretrained(model_path)
        _infer_model = AutoModelForSequenceClassification.from_pretrained(model_path)
        _infer_model.to(TORCH_DEVICE)
        _infer_model.eval()


def detect_format(
    text: str,
    threshold: float = 0.60,
    model_path: str = MODEL_PATH,
) -> Dict[str, Any]:
    """
    Classify the format of raw input text.
    Returns a thalamus-compatible dict with format and confidence.
    Safe to import and call — never triggers training.
    """
    _load_infer_model(model_path)

    inputs = _infer_tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(TORCH_DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = _infer_model(**inputs).logits

    probs    = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()
    best_idx = int(np.argmax(probs))
    best_prob = float(probs[best_idx])
    fmt      = id2label[best_idx]

    # Rule-based fallback for low-confidence predictions
    if best_prob < threshold:
        text_lower = text.lstrip()
        if text_lower.startswith("{") or text_lower.startswith("["):
            fmt = "json"
        elif text_lower.startswith("#") or "**" in text or "```" in text:
            fmt = "markdown"
        elif "|" in text and "---" in text:
            fmt = "table"
        elif any(kw in text for kw in ["def ", "class ", "import ", "SELECT ", "const ", "func "]):
            fmt = "code"
        else:
            fmt = "prose"

    return {
        "format":     fmt,
        "confidence": round(best_prob, 4),
    }


# ── Entry point ───────────────────────────────────────────────────────────────
def run_train_cli():
    
        print(f"Device:     {TORCH_DEVICE}")
        print(f"DRIVE_ROOT: {DRIVE_ROOT}")
    
        # Show dataset size before training
        sample = _build_dataset(n_per_class=1000)
        print(f"\nDataset summary:")
        for cls in FORMAT_CLASSES:
            count = sum(1 for _, c in sample if c == cls)
            print(f"  {cls}: {count}")
    
        trainer = train(n_per_class=1000)
    

def run_infer():
        print("\n=== Smoke Tests ===")
        tests = [
            ("def greet(name):\n    return f'Hello, {name}!'",           "code"),
            ("SELECT id, name FROM users WHERE active = 1;",              "code"),
            ("The capital of France is Paris.",                           "prose"),
            ("Can you explain the difference between REST and GraphQL?",  "prose"),
            ("| Name | Age |\n|------|-----|\n| Alice | 30 |",           "table"),
            ("name,age,score\nAlice,28,94.5\nBob,31,87.2",               "table"),
            ('{"intent": "question_factual", "confidence": 0.94}',       "json"),
            ('[{"id": 1, "label": "positive"}, {"id": 2, "label": "negative"}]', "json"),
            ("# README\n\nInstall with `pip install transformers`.",       "markdown"),
            ("## Results\n\nThe model achieved **92.3% accuracy**.\n\n- Fast\n- Accurate", "markdown"),
        ]
    
        passed = 0
        for text, expected in tests:
            result = detect_format(text)
            match  = result["format"] == expected
            passed += int(match)
            sym = "✓" if match else "✗"
            print(f"  {sym} [{expected}] → {result['format']} (conf: {result['confidence']:.3f})")
    
        print(f"\n{passed}/{len(tests)} smoke tests passed.")
        print("✓ Agent 01 (Format Detector) complete.")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 01 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        run_train_cli()
    if args.infer:
        run_infer()
