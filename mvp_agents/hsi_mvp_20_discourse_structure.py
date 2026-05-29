#!/usr/bin/env python3
"""
HSI MVP — Agent 20: Discourse Structure
Layer 2, Language Domain
------------------------------------------------------------
FIXES APPLIED (v0.4-fix):
  1. Gradient clipping (max_grad_norm=1.0) — stops NaN propagation         [Bug #1]
  2. Xavier weight init on classifier heads — stops exploding gradients    [Bug #1]
  3. Train/infer separation — importing never re-trains                    [Bug #2]
  4. MPS-aware device detection — fixes placeholder storage crash          [Bug #4]
  5. DRIVE_ROOT reads from HSI_DRIVE_ROOT env var (no hardcoded paths)     [Bug #5]
  6. Expanded training data — ~15-20 examples per class                   [Bug #6]
  7. Removed subprocess pip install — use requirements.txt instead         [Bug #8]
  8. Failures flagged in thalamus slot, not silently defaulted             [Bug #11]
  9. Global clf state noted as not thread-safe                             [Bug #12]

Classifies the DISCOURSE STRUCTURE of text.
Output slot: language.discourse

Receives compressed Layer 1 text output and determines the high-level
rhetorical and communicative structure of the input. This tells the
PFC what kind of text organisation to expect, enabling appropriate
reasoning strategies (e.g. narrative → timeline reasoning;
argument → premise/conclusion extraction).

Outputs (structured):
  discourse_type:       str   — argument | narrative | list |
                                question_answer | explanation |
                                instruction | description | dialogue |
                                other
  structure_confidence: float
  has_thesis:           bool  — an explicit central claim is present
  has_evidence:         bool  — supporting evidence/examples detected
  has_counterargument:  bool  — opposing view acknowledged
  has_conclusion:       bool  — explicit conclusion or summary
  coherence_score:      str   — high | medium | low | unknown
  multi_turn_flag:      bool  — text contains speaker turns or exchanges
  anomaly_flag:         bool  — incoherent or fragmented structure
  confidence:           float

Architecture: Two DeBERTa-v3-small classifiers (discourse_type,
coherence_score) + a rule-based extractor for boolean structural flags.

Training:
  python hsi_mvp_20_discourse_structure.py   # train and save models

Inference (import):
  from hsi_mvp_20_discourse_structure import analyse_discourse
  result = analyse_discourse("I argue that renewable energy is essential.")

Saves to: $HSI_DRIVE_ROOT/models/discourse_type/
          $HSI_DRIVE_ROOT/models/discourse_coherence/
"""

import os
import json
import re
from typing import Any, Dict

import torch
import numpy as np

# ── Paths (env-var driven, no hardcoded personal paths) ───────────────────────
# Bug #5 fix: read from environment variable, fall back to ~/hsi_mvp
DRIVE_ROOT  = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_TYPE  = os.path.join(DRIVE_ROOT, "models", "discourse_type")
MODEL_COH   = os.path.join(DRIVE_ROOT, "models", "discourse_coherence")
CKPT_TYPE   = os.path.join(DRIVE_ROOT, "checkpoints", "discourse_type")
CKPT_COH    = os.path.join(DRIVE_ROOT, "checkpoints", "discourse_coherence")
META_PATH   = os.path.join(DRIVE_ROOT, "models", "discourse_structure")

# ── Device (MPS → CUDA → CPU) ─────────────────────────────────────────────────
# Bug #4 fix: proper 3-way device detection for Apple Silicon and other hardware
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# pipeline() wants an int (-1 = cpu) or device string
PIPELINE_DEVICE: Any = -1
if torch.cuda.is_available():
    PIPELINE_DEVICE = 0
elif torch.backends.mps.is_available():
    PIPELINE_DEVICE = "mps"

print(f"Device: {DEVICE}")

# ── Label schemas ─────────────────────────────────────────────────────────────
DISCOURSE_TYPES = [
    "argument", "narrative", "list", "question_answer",
    "explanation", "instruction", "description", "dialogue", "other",
]
COHERENCE_LEVELS = ["high", "medium", "low", "unknown"]

type_label2id = {c: i for i, c in enumerate(DISCOURSE_TYPES)}
type_id2label = {i: c for i, c in enumerate(DISCOURSE_TYPES)}
coh_label2id  = {c: i for i, c in enumerate(COHERENCE_LEVELS)}
coh_id2label  = {i: c for i, c in enumerate(COHERENCE_LEVELS)}


# ── Rule-based feature extractor ──────────────────────────────────────────────
class DiscourseFeatureExtractor:
    THESIS_MARKERS   = re.compile(
        r'\b(I argue|I claim|the main point is|the thesis is|'
        r'my position is|this essay argues|we propose|I contend|'
        r'the key claim is|in this paper)\b', re.I)
    EVIDENCE_MARKERS = re.compile(
        r'\b(for example|for instance|such as|as shown|according to|'
        r'evidence suggests|studies show|data indicates|for proof|'
        r'as demonstrated|the data shows|research finds)\b', re.I)
    COUNTER_MARKERS  = re.compile(
        r'\b(however|on the other hand|critics argue|some may say|'
        r'counterargument|opponents claim|while some|despite this|'
        r'admittedly|although|even though|nevertheless|yet)\b', re.I)
    CONCLUSION_MARK  = re.compile(
        r'\b(in conclusion|to summarise|to summarize|therefore|'
        r'thus|hence|in summary|overall|to conclude|finally|'
        r'in closing|to wrap up)\b', re.I)
    TURN_MARKERS     = re.compile(
        r'(^[A-Z][a-z]+:|^User:|^Assistant:|^Q:|^A:|^Speaker \d:)',
        re.MULTILINE)
    INCOHERENCE      = re.compile(
        r'(\.{4,}|[A-Z]{5,}|\?\?\?|!!!|lorem ipsum)', re.I)
    LIST_MARKERS     = re.compile(
        r'(^\s*[-•*]\s|^\s*\d+[.)]\s|^\s*[a-z][.)]\s)', re.MULTILINE)

    def extract(self, text: str) -> Dict[str, Any]:
        sentences  = re.split(r'(?<=[.!?])\s+', text.strip())
        n_sents    = len(sentences)
        word_count = len(text.split())

        has_thesis     = bool(self.THESIS_MARKERS.search(text))
        has_evidence   = bool(self.EVIDENCE_MARKERS.search(text))
        has_counter    = bool(self.COUNTER_MARKERS.search(text))
        has_conclusion = bool(self.CONCLUSION_MARK.search(text))
        multi_turn     = len(self.TURN_MARKERS.findall(text)) >= 2
        has_list       = len(self.LIST_MARKERS.findall(text)) >= 2
        is_incoherent  = bool(self.INCOHERENCE.search(text))

        if is_incoherent or word_count < 3:
            coherence = "low"
        elif n_sents >= 3 and (has_thesis or has_evidence or has_conclusion):
            coherence = "high"
        elif n_sents >= 2:
            coherence = "medium"
        else:
            coherence = "unknown"

        return {
            "has_thesis":          has_thesis,
            "has_evidence":        has_evidence,
            "has_counterargument": has_counter,
            "has_conclusion":      has_conclusion,
            "multi_turn_flag":     multi_turn,
            "anomaly_flag":        is_incoherent,
            "_coherence_rule":     coherence,
            "_has_list":           has_list,
        }


_extractor = DiscourseFeatureExtractor()

# ── Lazy-loaded inference pipelines ───────────────────────────────────────────
# Bug #12 note: module-level globals are fine for single-threaded use;
# documented here that they are not thread-safe.
_clf_type = None
_clf_coh  = None


def _get_clfs():
    """Load both pipelines once and cache them."""
    global _clf_type, _clf_coh
    if _clf_type is None or _clf_coh is None:
        from transformers import pipeline as hf_pipeline
        _clf_type = hf_pipeline(
            "text-classification",
            model=MODEL_TYPE,
            device=PIPELINE_DEVICE,
        )
        _clf_coh = hf_pipeline(
            "text-classification",
            model=MODEL_COH,
            device=PIPELINE_DEVICE,
        )
    return _clf_type, _clf_coh


def analyse_discourse(text: str) -> Dict[str, Any]:
    """
    Returns structured thalamus-compatible language.discourse output.
    Safe to call at inference time — does NOT trigger training.
    Failures are flagged in the output rather than silently defaulted.
    """
    # Bug #11 fix: failures surface to thalamus rather than silently defaulting
    try:
        clf_type, clf_coh = _get_clfs()
        r_type = clf_type(text[:512])[0]
        r_coh  = clf_coh(text[:512])[0]
        dtype  = r_type["label"]
        coher  = r_coh["label"]
        conf   = round((r_type["score"] + r_coh["score"]) / 2, 4)
        s_conf = round(r_type["score"], 4)
        error  = None
    except Exception as exc:
        dtype  = "other"
        coher  = "unknown"
        conf   = 0.0
        s_conf = 0.0
        error  = str(exc)
        print(f"[agent20] classifier error: {exc}")

    flags  = _extractor.extract(text)
    result = {
        "discourse_type":       dtype,
        "structure_confidence": s_conf,
        "has_thesis":           flags["has_thesis"],
        "has_evidence":         flags["has_evidence"],
        "has_counterargument":  flags["has_counterargument"],
        "has_conclusion":       flags["has_conclusion"],
        "coherence_score":      coher,
        "multi_turn_flag":      flags["multi_turn_flag"],
        "anomaly_flag":         flags["anomaly_flag"],
        "confidence":           conf,
    }
    if error:
        result["_error"] = error
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Training — only executed when this file is run directly
# Bug #2 fix: training is fully separated from inference; importing this
# module never triggers a training loop.
# ══════════════════════════════════════════════════════════════════════════════
def train():
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_20.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global RAW_DATA
            RAW_DATA = json.load(f)
    
        # Bug #8 fix: no subprocess pip install — use requirements.txt instead.
        # All imports needed only at training time are done here.
        from datasets import Dataset
        from sklearn.model_selection import train_test_split
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
            TrainingArguments,
            Trainer,
            DataCollatorWithPadding,
        )
        import evaluate
    
        for path in [MODEL_TYPE, MODEL_COH, CKPT_TYPE, CKPT_COH, META_PATH]:
            os.makedirs(path, exist_ok=True)
    
        MODEL_NAME = "microsoft/deberta-v3-small"
    
        # ── Training data ─────────────────────────────────────────────────────────
        # Format: (text, discourse_type, coherence_level)
        # Bug #6 fix — expanded to ~15-20 examples per class for reliable fine-tuning
        RAW_DATA = [
            # ══ argument / high ══
            ("I argue that renewable energy is the only viable long-term solution to climate change. "
             "Fossil fuels are finite and contribute to greenhouse gas emissions. "
             "Studies show that solar costs have fallen 89% in the last decade. "
             "Critics argue that renewables are intermittent; however, battery storage addresses this. "
             "In conclusion, the transition is both necessary and economically viable.",
             "argument", "high"),
    
            ("We should increase the minimum wage. Evidence from multiple studies shows it does not "
             "cause significant unemployment. Opponents claim it hurts small businesses; however, "
             "the data indicates consumer spending increases offset those costs. Therefore, "
             "raising the minimum wage is a net positive for the economy.",
             "argument", "high"),
    
            ("The death penalty should be abolished. It is applied unevenly across racial lines, "
             "according to multiple criminological studies. Furthermore, wrongful convictions occur: "
             "185 death row inmates have been exonerated since 1973. Although some argue it deters crime, "
             "research finds no such correlation. I conclude that it is both unjust and ineffective.",
             "argument", "high"),
    
            ("Open-source software is superior to proprietary software for scientific research. "
             "Reproducibility requires access to tools. For example, Python and R have become "
             "dominant in data science. While proprietary tools offer support contracts, "
             "the community support for open-source alternatives is often stronger. In summary, "
             "openness enables better science.",
             "argument", "high"),
    
            ("Mandatory vaccination policies are justified on public health grounds. Herd immunity "
             "requires high coverage rates. The evidence from measles eradication campaigns is clear. "
             "Critics raise autonomy concerns; however, individual freedom does not extend to "
             "endangering others. Thus, mandates are defensible.",
             "argument", "high"),
    
            ("Universal basic income is an effective tool to reduce poverty. Pilot studies in Finland "
             "and Kenya show participants report higher wellbeing and more productive use of time. "
             "Critics argue it reduces work incentives; however, evidence suggests the opposite. "
             "I contend that a UBI would modernise our social safety net.",
             "argument", "high"),
    
            ("Social media platforms should be regulated like public utilities. They exert enormous "
             "control over public discourse. For example, a single algorithm change can silence "
             "millions of voices. Opponents argue this stifles free enterprise; nevertheless, "
             "the public interest outweighs commercial interests. Therefore, regulation is warranted.",
             "argument", "high"),
    
            ("Four-day work weeks improve productivity. Studies from Iceland and Japan confirm this. "
             "Employees are less burned out and more focused. Some argue output will fall; "
             "however, the data shows otherwise. In conclusion, a four-day week benefits both "
             "workers and employers.",
             "argument", "high"),
    
            ("The HSI architecture is preferable to scaling a single monolithic transformer. "
             "It distributes intelligence across specialist models at lower cost. "
             "Critics may argue that coordination overhead reduces gains; however, "
             "the evidence from modular systems suggests otherwise. "
             "Therefore, sparse hierarchical architectures should be preferred.",
             "argument", "high"),
    
            ("Nuclear energy should be included in green energy policy. It produces near-zero "
             "carbon emissions during operation. Evidence from France shows reliable low-carbon "
             "baseload power at scale. Although concerns about waste exist, modern reactor designs "
             "mitigate these risks. In summary, nuclear power is a necessary part of the transition.",
             "argument", "high"),
    
            # ══ argument / medium ══
            ("Electric cars are better for the environment than petrol cars. They produce no "
             "tailpipe emissions. However, their batteries require mining. Overall, the lifecycle "
             "emissions are lower.",
             "argument", "medium"),
    
            ("I think remote work is more productive. Studies show output increases. Some miss "
             "the office, but flexibility matters.",
             "argument", "medium"),
    
            ("AI tools should be used in schools. They personalise learning. Some teachers worry "
             "about dependency, but guidance can address that.",
             "argument", "medium"),
    
            ("Public transport is better than driving in cities. It reduces congestion and emissions. "
             "Not everyone agrees, but the data supports it.",
             "argument", "medium"),
    
            ("Higher education should be free. It reduces inequality. Critics say costs must be "
             "covered somehow, but graduate taxes are one solution.",
             "argument", "medium"),
    
            # ══ narrative / high ══
            ("The project began in January when the team first sketched out the architecture. "
             "By March, the first prototype was running. In April, a critical bug was discovered "
             "that delayed the timeline by three weeks. The team resolved it by rewriting the "
             "routing module. By June, the system passed all tests and was deployed.",
             "narrative", "high"),
    
            ("Alice started her career as a junior developer in 2015. She spent three years "
             "learning backend systems before moving to a startup in 2018. The startup failed "
             "in 2020 during the pandemic. She then joined a research lab, where she published "
             "her first paper. By 2023, she had built the system she had always envisioned.",
             "narrative", "high"),
    
            ("The experiment ran smoothly at first. Then, on the third day, an unexpected power "
             "outage corrupted the checkpoint files. The team spent two days recovering the data. "
             "After that setback, they implemented hourly backups. The final results were saved "
             "successfully two weeks later.",
             "narrative", "high"),
    
            ("First the router classified the input. Then the relevant swarms activated in parallel. "
             "Their outputs were compressed and written to the thalamus. Finally, the PFC read "
             "the structured slots and generated a response.",
             "narrative", "high"),
    
            ("The company was founded in 2010 by two university friends. They raised their first "
             "round of funding in 2012. After three failed product launches, they pivoted in 2015 "
             "to enterprise software. By 2019 they had 200 employees. The company was acquired "
             "in 2022 for $400 million.",
             "narrative", "high"),
    
            ("He opened the terminal and typed the command. The process hung for several minutes. "
             "He Ctrl-C'd and checked the logs. The error pointed to a missing environment variable. "
             "He set it and reran. This time the job completed in 40 seconds.",
             "narrative", "high"),
    
            ("The training run started at midnight. By 3am, loss had plateaued. At dawn, the team "
             "reviewed the metrics and spotted a data leakage issue. They fixed it, deleted the "
             "corrupt checkpoints, and restarted. Two days later, the model converged cleanly.",
             "narrative", "high"),
    
            ("The spacecraft launched successfully. It entered orbit after 90 minutes. Over the "
             "next six months it conducted 47 experiments. A micrometeorite struck the solar panel "
             "in month four, reducing power by 15%. The mission was extended by three months "
             "before the spacecraft re-entered the atmosphere.",
             "narrative", "high"),
    
            # ══ narrative / medium ══
            ("The training started. It ran for 6 hours. The session disconnected at epoch 8. "
             "We resumed from the checkpoint the next day.",
             "narrative", "medium"),
    
            ("She applied for the job. She was rejected. She applied again six months later and got it.",
             "narrative", "medium"),
    
            ("The bug was found on Monday. A fix was proposed on Tuesday. It was merged on Wednesday.",
             "narrative", "medium"),
    
            ("The model was trained, then evaluated, then deployed to production.",
             "narrative", "medium"),
    
            # ══ list / high ══
            ("The main advantages of the HSI architecture are:\n"
             "- Lower inference cost due to sparse activation\n"
             "- Modular components that can be retrained independently\n"
             "- Interpretable outputs at each layer\n"
             "- Scalable from 22 models (MVP) to 71 models (v1.0)",
             "list", "high"),
    
            ("Steps to train a new agent:\n"
             "1. Mount Google Drive\n"
             "2. Install required dependencies\n"
             "3. Define the label schema\n"
             "4. Prepare the training data\n"
             "5. Run the Trainer\n"
             "6. Save the model and metadata to Drive",
             "list", "high"),
    
            ("Key differences between HSI and standard MoE:\n"
             "• MoE uses one shared model; HSI uses independently trained models\n"
             "• MoE routes tokens; HSI routes structured domain outputs\n"
             "• MoE shares weights; HSI has no shared weights between layers\n"
             "• MoE is end-to-end trained; HSI uses hierarchical distillation",
             "list", "high"),
    
            ("Common causes of NaN gradients:\n"
             "1. Uninitialised classification heads\n"
             "2. Missing gradient clipping\n"
             "3. fp16 training on unstable hardware\n"
             "4. Extremely small or imbalanced datasets\n"
             "5. Learning rate set too high",
             "list", "high"),
    
            ("Required packages for the HSI training environment:\n"
             "- transformers>=4.40\n"
             "- datasets>=2.18\n"
             "- accelerate>=0.28\n"
             "- evaluate>=0.4\n"
             "- scikit-learn>=1.4\n"
             "- torch>=2.2",
             "list", "high"),
    
            ("The thalamus exposes the following typed slots:\n"
             "• perception.text — raw and compressed text representation\n"
             "• language.intent — detected communicative intent\n"
             "• language.syntax — syntactic feature profile\n"
             "• language.discourse — discourse structure output (this agent)\n"
             "• math.result — mathematical reasoning output",
             "list", "high"),
    
            ("Bug fixes applied in this rewrite:\n"
             "1. Gradient clipping added\n"
             "2. Xavier initialisation on classifier head\n"
             "3. MPS device detection corrected\n"
             "4. Hardcoded paths replaced with env vars\n"
             "5. Training separated from inference",
             "list", "high"),
    
            # ══ list / medium ══
            ("Required packages: transformers, datasets, accelerate, evaluate, scikit-learn",
             "list", "medium"),
    
            ("Three reasons: cost, speed, interpretability.",
             "list", "medium"),
    
            ("The key files are: train_agent.py, infer_agent.py, requirements.txt.",
             "list", "medium"),
    
            ("Options: A) full fine-tune, B) LoRA, C) prefix tuning.",
             "list", "medium"),
    
            # ══ question_answer / high ══
            ("Q: What is the digital thalamus?\n"
             "A: The thalamus is a passive, structured data store — not a model. "
             "It receives compressed outputs from all domain swarms and organises them "
             "into named, typed slots for the PFC to read selectively.",
             "question_answer", "high"),
    
            ("What is DeBERTa-v3-small? It is a 44-million-parameter transformer model "
             "from Microsoft, optimised for classification tasks. It uses disentangled "
             "attention and enhanced masking. It is the backbone for all router agents in "
             "the HSI architecture.",
             "question_answer", "high"),
    
            ("How does sparse coding work in HSI? Each subagent produces a structured output "
             "with most fields null or zero. Only the relevant fields are populated. This "
             "reduces the token cost to the PFC from hundreds of raw tokens to a small "
             "number of structured fields.",
             "question_answer", "high"),
    
            ("What causes NaN gradients during fine-tuning? The most common cause is an "
             "uninitialised classification head. The randomly initialised head produces "
             "very large logits, which cause large losses, which cause exploding gradients. "
             "Gradient clipping and Xavier initialisation both help.",
             "question_answer", "high"),
    
            ("Q: Why does the pipeline return generic answers?\n"
             "A: The most likely cause is that the thalamus slot names do not match what "
             "the PFC expects. The tier readiness check fails silently, and the PFC fires "
             "with zero Tier 1 slots filled.",
             "question_answer", "high"),
    
            ("Q: What is the difference between training and inference in this codebase?\n"
             "A: Training runs only when the script is executed directly with python. "
             "Inference runs when the analyse function is imported. They are fully separated "
             "by the if __name__ == '__main__' guard.",
             "question_answer", "high"),
    
            ("Q: How many parameters does the PFC have?\n"
             "A: The default PFC uses qwen2.5:3b-instruct, which has 3 billion parameters. "
             "The architecture document specifies 7b, but 3b is used on machines without "
             "a dedicated GPU.",
             "question_answer", "high"),
    
            # ══ question_answer / medium ══
            ("What is the capital of France? Paris.",
             "question_answer", "medium"),
    
            ("When was the transformer architecture introduced? In 2017, in the paper "
             "Attention Is All You Need.",
             "question_answer", "medium"),
    
            ("How do I mount Google Drive in Colab? Use drive.mount('/content/drive').",
             "question_answer", "medium"),
    
            # ══ explanation / high ══
            ("Gradient descent works by computing the gradient of the loss function with "
             "respect to the model's parameters. The parameters are then updated in the "
             "direction that reduces the loss. This process repeats for many iterations "
             "until the model converges.",
             "explanation", "high"),
    
            ("The thalamus is not a model; it is an engineered data structure. Its role is "
             "to organise the compressed outputs of all active domain swarms into named slots. "
             "The PFC reads only the slots that are relevant to its current reasoning task, "
             "which reduces its token consumption significantly.",
             "explanation", "high"),
    
            ("LoRA works by adding low-rank decomposition matrices to the weight matrices of "
             "a pre-trained model. Instead of updating all parameters, only the small adapter "
             "matrices are trained. This reduces memory and compute requirements dramatically "
             "while preserving most of the model's original knowledge.",
             "explanation", "high"),
    
            ("Backpropagation computes gradients by applying the chain rule from the output "
             "layer back through the network. Each layer's gradient depends on the gradients "
             "of the layers above it. The result is a gradient for every parameter in the "
             "network, which is used to update weights via gradient descent.",
             "explanation", "high"),
    
            ("Attention mechanisms work by computing a weighted sum of value vectors, "
             "where the weights are determined by the similarity between a query vector and "
             "a set of key vectors. This allows the model to focus on the most relevant parts "
             "of the input for each position in the output.",
             "explanation", "high"),
    
            ("The softmax function converts a vector of raw scores into a probability "
             "distribution. It exponentiates each score and divides by the sum of all "
             "exponentiated scores. This ensures the output values are positive and sum to one.",
             "explanation", "high"),
    
            ("Tokenisation splits raw text into subword units before feeding it to a "
             "transformer. The tokeniser maps each subword to an integer ID. Padding ensures "
             "all sequences in a batch have the same length. Truncation limits sequences to "
             "the model's maximum context window.",
             "explanation", "high"),
    
            ("The reason NaN loss propagates silently is that once a single gradient becomes "
             "NaN, all subsequent multiplications with it also produce NaN. The weight updates "
             "become NaN and the model stops learning entirely. Gradient clipping prevents this "
             "by capping the gradient norm before the update step.",
             "explanation", "high"),
    
            # ══ explanation / medium ══
            ("Xavier initialisation sets weights using a uniform distribution scaled by the "
             "number of input and output units. It prevents gradients from vanishing or "
             "exploding at the start of training.",
             "explanation", "medium"),
    
            ("The batch size controls how many training examples are processed together. "
             "Smaller batches use less memory but produce noisier gradient estimates.",
             "explanation", "medium"),
    
            # ══ instruction / high ══
            ("To fine-tune a DeBERTa model on Colab: first mount your Google Drive. "
             "Then install the required libraries. Prepare your dataset as a Hugging Face "
             "Dataset object. Define your TrainingArguments with checkpoint saving enabled. "
             "Run the Trainer. After training, save the model to Drive immediately.",
             "instruction", "high"),
    
            ("Step 1: Open a new Colab notebook. Step 2: Mount your Drive with "
             "drive.mount('/content/drive'). Step 3: Upload the training script. "
             "Step 4: Run the script with !python your_script.py. Step 5: Download the "
             "model from Drive once training completes.",
             "instruction", "high"),
    
            ("To restart training from a checkpoint, set the resume_from_checkpoint argument "
             "in TrainingArguments to the path of the most recent checkpoint folder. "
             "The Trainer will automatically load the model state, optimiser state, "
             "and scheduler before resuming training.",
             "instruction", "high"),
    
            ("To fix the MPS device crash: replace DEVICE = 0 with a three-way check. "
             "First test torch.backends.mps.is_available(). If true, set device to mps. "
             "Otherwise test torch.cuda.is_available(). If true, set device to cuda. "
             "Otherwise fall back to cpu.",
             "instruction", "high"),
    
            ("To add gradient clipping to a Hugging Face Trainer: set max_grad_norm=1.0 "
             "in TrainingArguments. Also disable fp16 and bf16 unless you are on CUDA. "
             "Before calling trainer.train(), initialise the classifier head weights with "
             "Xavier uniform for 2D parameters and zeros for 1D parameters.",
             "instruction", "high"),
    
            ("To separate training from inference: move all training code inside the "
             "if __name__ == '__main__' block. Place the inference function at module level. "
             "Use lazy loading so the model is only loaded the first time it is called. "
             "This ensures that importing the module never triggers a training loop.",
             "instruction", "high"),
    
            ("To set up environment variables for HSI: export HSI_DRIVE_ROOT=/path/to/models "
             "before running any agent script. Alternatively, set it in your .bashrc or "
             "in a .env file loaded at startup. All agent scripts read this variable "
             "and fall back to ~/hsi_mvp if it is not set.",
             "instruction", "high"),
    
            ("To install all HSI dependencies: create a requirements.txt file listing "
             "transformers, datasets, accelerate, evaluate, and scikit-learn. "
             "Run pip install -r requirements.txt once before training. "
             "Do not use subprocess pip install inside agent scripts.",
             "instruction", "high"),
    
            # ══ instruction / medium ══
            ("Run python train_agent.py to train. Run python infer_agent.py to infer.",
             "instruction", "medium"),
    
            ("Set HSI_DRIVE_ROOT before running the script.",
             "instruction", "medium"),
    
            ("Install dependencies first: pip install -r requirements.txt",
             "instruction", "medium"),
    
            # ══ description / high ══
            ("The HSI MVP consists of 22 models organised into two layers. Layer 1 handles "
             "raw text input through four specialist subagents and a router. Layer 2 processes "
             "the compressed output through language and mathematics domain swarms, each "
             "with five to eight specialist models and a DeBERTa router.",
             "description", "high"),
    
            ("DeBERTa-v3-small is a 44M parameter encoder-only transformer. It uses "
             "disentangled attention, which separates content and position encodings. "
             "It achieves strong performance on classification tasks while remaining "
             "small enough to train on a free Colab T4 GPU.",
             "description", "high"),
    
            ("The digital thalamus is a typed, named memory map with approximately 20 slots. "
             "Each slot corresponds to a specific domain output: perception, language, "
             "mathematics, attention, memory, and social cognition. Slots are written by "
             "domain routers and read selectively by the PFC.",
             "description", "high"),
    
            ("Agent 20 is a discourse structure classifier operating at Layer 2 of the HSI "
             "pipeline. It takes compressed text from Layer 1 and produces nine-class discourse "
             "type labels plus coherence scores and boolean structural flags. Its output is "
             "written to the language.discourse thalamus slot.",
             "description", "high"),
    
            ("The prefrontal cortex model in HSI is a 3B-parameter instruction-tuned language "
             "model served locally via Ollama. It reads structured slot data from the thalamus "
             "rather than raw tokens. This reduces its effective context window usage and "
             "allows cheaper, faster inference.",
             "description", "high"),
    
            ("The DiscourseFeatureExtractor uses regular expressions to extract boolean "
             "structural flags from text. It detects thesis markers, evidence markers, "
             "counterargument signals, conclusion language, speaker turn markers, "
             "and incoherence patterns. It does not use a neural model.",
             "description", "high"),
    
            ("The hsi_local_runner.py script orchestrates the full pipeline. It loads each "
             "agent's infer function, passes the query through Layer 1 and Layer 2, "
             "assembles the thalamus, and calls the PFC. It is the only entry point "
             "for end-to-end inference.",
             "description", "high"),
    
            ("The HSI v1.0 architecture includes approximately 71 models across six domains: "
             "perception, language, mathematics, attention, memory, and social cognition. "
             "Each domain has a swarm of 5–10 specialist models and one DeBERTa router. "
             "A sense meta-router at Layer 1 directs inputs to the appropriate domains.",
             "description", "high"),
    
            # ══ description / medium ══
            ("The project uses DeBERTa-v3-small as the backbone for all classifier agents.",
             "description", "medium"),
    
            ("The runner sets HSI_DRIVE_ROOT as an environment variable before importing agents.",
             "description", "medium"),
    
            ("This agent writes its output to the language.discourse thalamus slot.",
             "description", "medium"),
    
            # ══ dialogue / high ══
            ("User: I'm getting a CUDA out-of-memory error when training.\n"
             "Assistant: Try reducing the batch size from 16 to 8 and enable fp16 training. "
             "Also ensure you clear the CUDA cache between runs.\n"
             "User: I tried batch size 8 and it still crashed.\n"
             "Assistant: In that case, try gradient checkpointing. Add "
             "gradient_checkpointing=True to your TrainingArguments.",
             "dialogue", "high"),
    
            ("Alice: Should we use LoRA or full fine-tuning for the PFC?\n"
             "Bob: LoRA is much cheaper and usually sufficient for instruction tuning.\n"
             "Alice: But won't we lose some capacity?\n"
             "Bob: Possibly, but the PFC only sees structured inputs, so the task is simpler "
             "than raw text generation. LoRA should be fine.",
             "dialogue", "high"),
    
            ("User: The loss is showing as 0 and grad_norm is NaN. What's wrong?\n"
             "Assistant: That means the classifier head was randomly initialised and the "
             "gradients exploded. Add Xavier initialisation before training and set "
             "max_grad_norm=1.0 in TrainingArguments.\n"
             "User: Do I need to disable fp16?\n"
             "Assistant: Yes, disable fp16 and bf16 unless you are on CUDA.",
             "dialogue", "high"),
    
            ("Q: Why is my pipeline retraining every time I run a query?\n"
             "A: The training loop is not guarded by if __name__ == '__main__'. "
             "Importing the module triggers the training code.\n"
             "Q: How do I fix it?\n"
             "A: Move all training code inside that guard and separate it into train_agent.py.",
             "dialogue", "high"),
    
            ("Engineer: The thalamus always returns generic answers for simple queries.\n"
             "Reviewer: Check whether the slot names match TIER1_SLOTS and TIER2_SLOTS in the PFC.\n"
             "Engineer: They don't — the pipeline writes 'perception.text' but the PFC expects 'language.intent'.\n"
             "Reviewer: That's Bug 3. The tier readiness check fails silently with zero slots filled.",
             "dialogue", "high"),
    
            ("Dev: The MPS device is crashing with a placeholder storage error.\n"
             "Lead: You're passing device=0 which maps to CUDA index 0, but there's no CUDA on Apple Silicon.\n"
             "Dev: What's the fix?\n"
             "Lead: Use torch.backends.mps.is_available() to detect MPS and set device accordingly.",
             "dialogue", "high"),
    
            # ══ dialogue / medium ══
            ("A: What model do we use for the PFC? B: Qwen 2.5 3B instruct via Ollama.",
             "dialogue", "medium"),
    
            ("User: How many epochs? Assistant: 8 for most agents, 10 for smaller datasets.",
             "dialogue", "medium"),
    
            ("Q: Is the thalamus a model? A: No. It is a structured data store.",
             "dialogue", "medium"),
    
            # ══ other / low ══
            ("Hmm. Not sure what to write here.", "other", "low"),
            ("...", "other", "low"),
            ("Random words: cat table sky model training", "other", "low"),
            ("asdf jkl qwerty uiop zxcvbnm", "other", "low"),
            ("!!!! ??? AAAAAAA lorem ipsum dolor sit", "other", "low"),
    
            # ══ other / medium ══
            ("The thing about it is, well, it's complicated.", "other", "medium"),
            ("This is just a test.", "other", "medium"),
            ("OK so basically what happened was... never mind.", "other", "medium"),
            ("I don't know. Maybe. Possibly not.", "other", "medium"),
            ("Whatever you say.", "other", "medium"),
        ]
    
        print(f"\nTotal training examples: {len(RAW_DATA)}")
        for cls in DISCOURSE_TYPES:
            c = sum(1 for _, d, _ in RAW_DATA if d == cls)
            print(f"  discourse/{cls}: {c}")
        for cls in COHERENCE_LEVELS:
            c = sum(1 for _, _, coh in RAW_DATA if coh == cls)
            print(f"  coherence/{cls}: {c}")
    
        # ── Dataset helpers ────────────────────────────────────────────────────────
        def build_dataset(data, label_col_idx, label2id):
            texts  = [d[0] for d in data]
            labels = [label2id[d[label_col_idx]] for d in data]
    
            n_classes    = len(set(labels))
            n_test       = max(1, int(len(labels) * 0.2))
            use_stratify = n_test >= n_classes
            if not use_stratify:
                print(f"  ⚠️  Stratification disabled: {n_test} test samples < {n_classes} classes")
    
            tr_t, val_t, tr_l, val_l = train_test_split(
                texts, labels, test_size=0.2, random_state=42,
                stratify=labels if use_stratify else None,
            )
            return (Dataset.from_dict({"text": tr_t,  "label": tr_l}),
                    Dataset.from_dict({"text": val_t, "label": val_l}))
    
        acc_metric = evaluate.load("accuracy")
    
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return acc_metric.compute(predictions=preds, references=labels)
    
        def train_head(model_name, train_ds, val_ds, label2id, id2label,
                       output_dir, ckpt_dir, num_labels, epochs=8):
            tokenizer = AutoTokenizer.from_pretrained(model_name)
    
            def tok_fn(batch):
                return tokenizer(batch["text"], truncation=True, max_length=512, padding=False)
    
            train_tok = train_ds.map(tok_fn, batched=True).remove_columns(["text"])
            val_tok   = val_ds.map(tok_fn,   batched=True).remove_columns(["text"])
    
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_labels,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
    
            # Bug #1 fix: Xavier init on the new classifier head to prevent NaN gradients
            for param in model.classifier.parameters():
                if param.dim() > 1:
                    torch.nn.init.xavier_uniform_(param.data)
                else:
                    torch.nn.init.zeros_(param.data)
    
            args = TrainingArguments(
                output_dir=ckpt_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=8,
                per_device_eval_batch_size=16,
                learning_rate=2e-5,
                weight_decay=0.01,
                warmup_ratio=0.1,
                eval_strategy="epoch",
                save_strategy="no",
                load_best_model_at_end=False,
                metric_for_best_model="accuracy",
                logging_steps=5,
                report_to="none",
                save_total_limit=1,
                # Bug #1 fix: gradient clipping to stop NaN propagation
                max_grad_norm=1.0,
                # Bug #1 fix: fp16/bf16 off — unsafe on MPS/CPU
                fp16=False,
                bf16=False,
                # Suppress MPS pin_memory warning
                dataloader_pin_memory=torch.cuda.is_available(),
            )
    
            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=train_tok,
                eval_dataset=val_tok,
                data_collator=DataCollatorWithPadding(tokenizer),
                compute_metrics=compute_metrics,
            )
    
            trainer.train()
            results = trainer.evaluate()
            print(f"\n  [{output_dir.split('/')[-1]}] accuracy: {results.get('eval_accuracy', 0):.4f}")
    
            trainer.save_model(output_dir)
            tokenizer.save_pretrained(output_dir)
            return results
    
        # ── Train discourse type classifier ───────────────────────────────────────
        print("\n=== Training: Discourse Type Classifier ===")
        tr_type, val_type = build_dataset(RAW_DATA, 1, type_label2id)
        train_head(MODEL_NAME, tr_type, val_type, type_label2id, type_id2label,
                   MODEL_TYPE, CKPT_TYPE, len(DISCOURSE_TYPES))
    
        # ── Train coherence classifier ─────────────────────────────────────────────
        print("\n=== Training: Coherence Level Classifier ===")
        tr_coh, val_coh = build_dataset(RAW_DATA, 2, coh_label2id)
        train_head(MODEL_NAME, tr_coh, val_coh, coh_label2id, coh_id2label,
                   MODEL_COH, CKPT_COH, len(COHERENCE_LEVELS))
    
        # ── Save metadata ──────────────────────────────────────────────────────────
        meta = {
            "agent":         "discourse_structure",
            "layer":         "2_language_domain",
            "thalamus_slot": "language.discourse",
            "model_base":    MODEL_NAME,
            "heads": {
                "discourse_type":  {"classes": DISCOURSE_TYPES,  "model_path": MODEL_TYPE},
                "coherence_score": {"classes": COHERENCE_LEVELS, "model_path": MODEL_COH},
            },
            "rule_based_flags": [
                "has_thesis", "has_evidence", "has_counterargument",
                "has_conclusion", "multi_turn_flag", "anomaly_flag",
            ],
            "output_schema": {
                "discourse_type":       "str — argument|narrative|list|question_answer|explanation|instruction|description|dialogue|other",
                "structure_confidence": "float 0-1",
                "has_thesis":           "bool",
                "has_evidence":         "bool",
                "has_counterargument":  "bool",
                "has_conclusion":       "bool",
                "coherence_score":      "str — high|medium|low|unknown",
                "multi_turn_flag":      "bool",
                "anomaly_flag":         "bool",
                "confidence":           "float 0-1",
            },
        }
        os.makedirs(META_PATH, exist_ok=True)
        with open(os.path.join(META_PATH, "agent_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"\nMetadata saved to: {META_PATH}/agent_meta.json")
    

def run_infer():
        # ── Quick inference test ────────────────────────────────────────────────────
        TEST_CASES = [
            ("I argue that renewable energy is the only viable long-term solution. "
             "Evidence shows costs have fallen 89%. Critics raise intermittency concerns; "
             "however, battery storage addresses this. In conclusion, the transition is necessary.",
             "argument"),
    
            ("The project began in January. By March, the prototype was running. "
             "A bug was found in April. By June, the system was deployed.",
             "narrative"),
    
            ("Steps: 1. Mount Drive. 2. Install dependencies. 3. Run the training script. "
             "4. Save the model.",
             "instruction"),
    
            ("Q: What is the thalamus?\nA: It is a structured data store that organises "
             "compressed domain outputs into named slots.",
             "question_answer"),
    
            ("The HSI MVP consists of 22 models across two layers.",
             "description"),
    
            ("User: I'm getting a CUDA OOM error.\nAssistant: Reduce your batch size "
             "and enable fp16.\nUser: Still crashing.\nAssistant: Try gradient checkpointing.",
             "dialogue"),
    
            ("Required packages: transformers, datasets, accelerate, scikit-learn.",
             "list"),
        ]
    
        print("\nDiscourse Structure inference test:")
        for text, expected in TEST_CASES:
            result = analyse_discourse(text)
            match  = "✓" if result["discourse_type"] == expected else "✗"
            print(f"  {match} [{result['discourse_type']}] coherence={result['coherence_score']} "
                  f"thesis={result['has_thesis']} evidence={result['has_evidence']}")
            print(f"    '{text[:70].strip()}'")
    
        print(f"\nAgent 20 ready. Models saved to {DRIVE_ROOT}/models/discourse*/")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 20 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        train()
    if args.infer:
        run_infer()
