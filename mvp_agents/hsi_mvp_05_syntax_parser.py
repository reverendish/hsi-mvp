#!/usr/bin/env python3
"""
HSI MVP — Agent 05: Syntax Parser
Layer 2, Language Domain (first subagent)
------------------------------------------------------------
Analyses the SYNTACTIC STRUCTURE of text.
Output slot: language.syntax

This is the first Layer 2 agent. It receives compressed text from
Layer 1 (the Text-Input Swarm) — NOT raw user input directly.
In the full MVP pipeline, the Sense Meta-Router passes a compressed
perception summary; for training purposes, we train on raw text
and the routing context provides the structured framing.

Outputs (multi-label structured classification):
  parse_type:             declarative | interrogative | imperative | exclamative | fragment
  clause_complexity:      simple | compound | complex | compound_complex
  has_subordinate:        bool — subordinate clause detected
  subject_present:        bool — explicit subject found
  is_question:            bool — convenience duplicate of parse_type == interrogative
  is_command:             bool — convenience duplicate of parse_type == imperative
  verb_density:           low | normal | high
  anomaly_flag:           bool — structural anomaly detected

Architecture note: This uses a MULTI-OUTPUT approach — we train
separate classification heads for parse_type and clause_complexity,
then use fast rule-based checks for the boolean flags.

Usage:
  Training:  python hsi_mvp_05_syntax_parser.py --train
  Inference: import and call parse_syntax(text)

  In Colab:
    1. Mount Drive first: from google.colab import drive; drive.mount('/content/drive')
    2. Train:   %run hsi_mvp_05_syntax_parser.py --train
    3. Infer:   from hsi_mvp_05_syntax_parser import parse_syntax
"""

import os
import sys
import json
import re
import argparse
from typing import Dict, Any

# ── NO subprocess pip install — use requirements.txt ──────────────────────────

import torch
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import evaluate

# ── Device detection (Bug #4 fix: MPS-aware) ─────────────────────────────────
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

DEVICE = get_device()
# hf_pipeline wants int (-1=CPU, 0=first GPU) or a torch.device string
HF_DEVICE = -1 if DEVICE.type == "cpu" else (0 if DEVICE.type == "cuda" else DEVICE)

# ── Paths (Bug #5 fix: env var with fallback) ─────────────────────────────────
DRIVE_ROOT   = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_PARSE  = os.path.join(DRIVE_ROOT, "models", "syntax_parser_parse_type")
MODEL_CLAUSE = os.path.join(DRIVE_ROOT, "models", "syntax_parser_clause_type")
CKPT_PARSE   = os.path.join(DRIVE_ROOT, "checkpoints", "syntax_parse_type")
CKPT_CLAUSE  = os.path.join(DRIVE_ROOT, "checkpoints", "syntax_clause_type")
META_PATH    = os.path.join(DRIVE_ROOT, "models", "syntax_parser")

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Label schemas ─────────────────────────────────────────────────────────────
PARSE_TYPES  = ["declarative", "interrogative", "imperative", "exclamative", "fragment"]
CLAUSE_TYPES = ["simple", "compound", "complex", "compound_complex"]

parse_label2id  = {c: i for i, c in enumerate(PARSE_TYPES)}
parse_id2label  = {i: c for i, c in enumerate(PARSE_TYPES)}
clause_label2id = {c: i for i, c in enumerate(CLAUSE_TYPES)}
clause_id2label = {i: c for i, c in enumerate(CLAUSE_TYPES)}


# ── Boolean feature extractor (fast rule-based) ───────────────────────────────
class SyntaxFeatureExtractor:
    """
    Extracts boolean syntactic features using lightweight rules.
    These complement the neural parse_type / clause_type classifiers.
    """

    QUESTION_WORDS   = re.compile(r'\b(what|who|where|when|why|how|which|whose|whom)\b', re.IGNORECASE)
    IMPERATIVE_VERBS = re.compile(r'^(help|write|calculate|show|explain|tell|give|find|list|describe|create|make|build|fix|debug|review|summarise|translate|compare|define|check|generate|do|please)\b', re.IGNORECASE)
    SUBORDINATORS    = re.compile(r'\b(because|although|since|while|when|if|unless|until|after|before|that|which|who|whom|whose|where|whether|though|even though|as long as|provided that|so that)\b', re.IGNORECASE)
    COORDINATORS     = re.compile(r'\b(and|but|or|nor|for|yet|so)\b', re.IGNORECASE)
    VERB_MARKERS     = re.compile(r'\b(is|are|was|were|have|has|had|will|would|could|should|may|might|can|must|shall|do|does|did|be|been|being)\b', re.IGNORECASE)
    EXCLAMATION      = re.compile(r'!{1,3}$')

    def extract(self, text: str) -> Dict[str, Any]:
        text_stripped = text.strip()
        words = text_stripped.split()
        word_count = len(words)

        # Subject presence heuristic (first word is pronoun/proper noun)
        first_word = words[0].lower() if words else ""
        has_subject = first_word in (
            "i", "you", "he", "she", "it", "we", "they", "the", "a", "an",
            "this", "that", "these", "those", "my", "your", "our", "their"
        ) or (len(words) > 0 and words[0][0].isupper() and first_word not in
              {"what", "who", "where", "when", "why", "how", "which", "please",
               "can", "could", "would", "should", "is", "are", "do", "does"})

        # Verb density
        verb_matches = len(self.VERB_MARKERS.findall(text_stripped))
        verb_ratio   = verb_matches / max(1, word_count)
        if verb_ratio < 0.05:   verb_density = "low"
        elif verb_ratio > 0.15: verb_density = "high"
        else:                   verb_density = "normal"

        # Structural anomaly detection
        anomaly = (
            word_count < 2 or
            (word_count > 60 and not re.search(r'[,;:—–]', text_stripped)) or
            (word_count == 0)
        )

        return {
            "has_subordinate": bool(self.SUBORDINATORS.search(text_stripped)),
            "subject_present": has_subject,
            "is_question":     text_stripped.endswith("?") or bool(self.QUESTION_WORDS.match(text_stripped)),
            "is_command":      bool(self.IMPERATIVE_VERBS.match(text_stripped)),
            "has_coordinator": bool(self.COORDINATORS.search(text_stripped)),
            "verb_density":    verb_density,
            "word_count":      word_count,
            "anomaly_flag":    anomaly,
        }


extractor = SyntaxFeatureExtractor()


# ── Training data ─────────────────────────────────────────────────────────────
# Format: (text, parse_type, clause_type)
PARSE_DATA = [
    # ── declarative / simple ──
    ("The French Revolution began in 1789.", "declarative", "simple"),
    ("Machine learning is a subset of artificial intelligence.", "declarative", "simple"),
    ("The model achieved 94% accuracy.", "declarative", "simple"),
    ("The server is located in Frankfurt.", "declarative", "simple"),
    ("Dogs are mammals.", "declarative", "simple"),
    ("The file is 2.3 gigabytes.", "declarative", "simple"),
    ("Python was created by Guido van Rossum.", "declarative", "simple"),
    ("The deadline is Friday.", "declarative", "simple"),
    ("Water is made of hydrogen and oxygen.", "declarative", "simple"),
    ("The API returns JSON responses.", "declarative", "simple"),
    ("The team has twelve members.", "declarative", "simple"),
    ("Photosynthesis converts sunlight into glucose.", "declarative", "simple"),
    ("The database has 50,000 records.", "declarative", "simple"),
    ("Gravity is a fundamental force.", "declarative", "simple"),
    ("The meeting is scheduled for tomorrow.", "declarative", "simple"),

    # ── declarative / compound ──
    ("The model trained well, but it overfitted on the validation set.", "declarative", "compound"),
    ("The experiment succeeded, and the results were published.", "declarative", "compound"),
    ("The server crashed, so we rolled back the deployment.", "declarative", "compound"),
    ("I reviewed the code, but I found several issues.", "declarative", "compound"),
    ("The team completed the sprint, yet the client requested more changes.", "declarative", "compound"),
    ("The results were promising, but further testing is needed.", "declarative", "compound"),
    ("We added caching, and the response time improved significantly.", "declarative", "compound"),
    ("The pipeline failed at step 3, so the job was aborted.", "declarative", "compound"),

    # ── declarative / complex ──
    ("The model performed well because it was trained on diverse data.", "declarative", "complex"),
    ("Although the results were promising, the sample size was too small.", "declarative", "complex"),
    ("The system flags anomalies when the confidence score falls below 0.65.", "declarative", "complex"),
    ("Since the server was overloaded, the response time increased significantly.", "declarative", "complex"),
    ("The architecture performs well if the subagents are trained in the correct order.", "declarative", "complex"),
    ("We refactored the module after we identified the memory leak.", "declarative", "complex"),
    ("The experiment that we ran last Tuesday produced unexpected results.", "declarative", "complex"),
    ("Unless we add more training data, the classifier will not generalise.", "declarative", "complex"),

    # ── declarative / compound_complex ──
    ("The model trained for 5 epochs, but it overfitted because the dataset was too small, so we added regularisation.", "declarative", "compound_complex"),
    ("Although the results were strong on the test set, the model failed in production because the data distribution shifted, and we had to retrain it.", "declarative", "compound_complex"),
    ("We deployed the update, but it caused errors because the schema changed, so the team rolled back and filed a bug report.", "declarative", "compound_complex"),
    ("The architecture is modular, which means subagents can be retrained independently, but coordination between layers still requires careful design.", "declarative", "compound_complex"),

    # ── interrogative / simple ──
    ("What is the capital of France?", "interrogative", "simple"),
    ("Who invented the telephone?", "interrogative", "simple"),
    ("What year did World War 2 end?", "interrogative", "simple"),
    ("What is photosynthesis?", "interrogative", "simple"),
    ("How many planets are in the solar system?", "interrogative", "simple"),
    ("Where is the Amazon River?", "interrogative", "simple"),
    ("What does DNA stand for?", "interrogative", "simple"),
    ("Is the server running?", "interrogative", "simple"),
    ("What is the current price?", "interrogative", "simple"),
    ("How large is the dataset?", "interrogative", "simple"),
    ("What is machine learning?", "interrogative", "simple"),
    ("Who wrote Hamlet?", "interrogative", "simple"),
    ("Can you help me?", "interrogative", "simple"),
    ("Is this correct?", "interrogative", "simple"),
    ("What time is the meeting?", "interrogative", "simple"),

    # ── interrogative / complex ──
    ("What is the difference between supervised and unsupervised learning?", "interrogative", "complex"),
    ("How does backpropagation work in a neural network that uses dropout?", "interrogative", "complex"),
    ("Can you explain why the model is overfitting even though we applied regularisation?", "interrogative", "complex"),
    ("What happens to the gradient when we use a sigmoid activation in a deep network?", "interrogative", "complex"),
    ("How do we choose the learning rate when training a model that has many layers?", "interrogative", "complex"),
    ("What are the key differences between a transformer and an LSTM for sequence modelling?", "interrogative", "complex"),
    ("Is it better to use batch normalisation or layer normalisation when training on small batches?", "interrogative", "complex"),
    ("What caused the accuracy to drop after we added the new training examples?", "interrogative", "complex"),

    # ── imperative / simple ──
    ("Help me debug this function.", "imperative", "simple"),
    ("Summarise this text.", "imperative", "simple"),
    ("Write a poem about autumn.", "imperative", "simple"),
    ("Calculate the square root of 144.", "imperative", "simple"),
    ("Translate this into French.", "imperative", "simple"),
    ("Review my essay.", "imperative", "simple"),
    ("List the main advantages of HSI.", "imperative", "simple"),
    ("Find the error in this code.", "imperative", "simple"),
    ("Show me the results.", "imperative", "simple"),
    ("Generate a Python function to sort a list.", "imperative", "simple"),
    ("Explain quantum entanglement.", "imperative", "simple"),
    ("Define recursion.", "imperative", "simple"),
    ("Compare REST and GraphQL.", "imperative", "simple"),
    ("Fix this bug.", "imperative", "simple"),
    ("Run the tests.", "imperative", "simple"),

    # ── imperative / complex ──
    ("Help me debug this function, which is supposed to return the Fibonacci sequence.", "imperative", "complex"),
    ("Summarise this article so that I can share it with my team.", "imperative", "complex"),
    ("Write a Python function that sorts a list of dictionaries by a specified key.", "imperative", "complex"),
    ("Explain how the attention mechanism works in a transformer model.", "imperative", "complex"),
    ("Review this code and tell me whether the algorithm is correct.", "imperative", "complex"),
    ("Calculate the compound interest assuming a rate of 5% compounded annually.", "imperative", "complex"),
    ("Translate the following paragraph into French while preserving the technical terminology.", "imperative", "complex"),
    ("Find all the places where this variable is mutated without proper bounds checking.", "imperative", "complex"),

    # ── exclamative ──
    ("What a fascinating result!", "exclamative", "simple"),
    ("How remarkable that the model achieved this accuracy!", "exclamative", "simple"),
    ("That is an incredible improvement!", "exclamative", "simple"),
    ("What a great question!", "exclamative", "simple"),
    ("How interesting!", "exclamative", "simple"),
    ("That is exactly what I was looking for!", "exclamative", "simple"),
    ("What an elegant solution!", "exclamative", "simple"),
    ("How strange that the loss increased after adding more data!", "exclamative", "simple"),

    # ── fragment ──
    ("The capital of France.", "fragment", "simple"),
    ("Just the summary.", "fragment", "simple"),
    ("Error: null pointer exception.", "fragment", "simple"),
    ("Quick question:", "fragment", "simple"),
    ("Machine learning.", "fragment", "simple"),
    ("Three options.", "fragment", "simple"),
    ("Python or JavaScript?", "fragment", "simple"),
    ("Not sure.", "fragment", "simple"),
    ("Deadline: Friday.", "fragment", "simple"),
    ("OK.", "fragment", "simple"),
    ("Done.", "fragment", "simple"),
    ("Two things:", "fragment", "simple"),
    ("The following:", "fragment", "simple"),
    ("Summary:", "fragment", "simple"),
    ("TODO: fix this.", "fragment", "simple"),
]


# ── Helper to train one classification head ────────────────────────────────────
def train_head(texts, labels, label2id, id2label, label_names,
               model_path, ckpt_path, epochs=6, model_name=MODEL_NAME):
    """Train a single DeBERTa classification head."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    tr_texts, val_texts, tr_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    tr_ds  = Dataset.from_dict({"text": tr_texts,  "label": tr_labels})
    val_ds = Dataset.from_dict({"text": val_texts, "label": val_labels})

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128, padding=False)

    tr_tok  = tr_ds.map(tok,  batched=True).remove_columns(["text"])
    val_tok = val_ds.map(tok, batched=True).remove_columns(["text"])

    model_obj = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # Bug #1 fix: initialise the new classification head before training
    # so we don't start with random weights that blow up to NaN gradients.
    for param in model_obj.classifier.parameters():
        if param.dim() > 1:
            torch.nn.init.xavier_uniform_(param.data)
        else:
            torch.nn.init.zeros_(param.data)

    acc_metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, lbls = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": acc_metric.compute(predictions=preds, references=lbls)["accuracy"]}

    args = TrainingArguments(
        output_dir=ckpt_path,
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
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
        fp16=False,                  # Bug #1 fix: keep off for MPS/CPU
        bf16=False,
        max_grad_norm=1.0,           # Bug #1 fix: gradient clipping
    )

    trainer = Trainer(
        model=model_obj,
        args=args,
        train_dataset=tr_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    results = trainer.evaluate()
    print(f"  Final accuracy: {results.get('eval_accuracy', 0):.4f}")

    trainer.save_model(model_path)
    tokenizer.save_pretrained(model_path)
    return results


# ── Training entry point (Bug #2 fix: only runs when called directly) ─────────
def run_training():
    from sklearn.model_selection import train_test_split
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_05.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global PARSE_DATA
            PARSE_DATA = json.load(f)

    for path in [MODEL_PARSE, MODEL_CLAUSE, CKPT_PARSE, CKPT_CLAUSE, META_PATH]:
        os.makedirs(path, exist_ok=True)

    print(f"Device: {DEVICE}")
    print(f"Total training examples: {len(PARSE_DATA)}")
    for cls in PARSE_TYPES:
        count = sum(1 for _, p, _ in PARSE_DATA if p == cls)
        print(f"  parse/{cls}: {count}")
    for cls in CLAUSE_TYPES:
        count = sum(1 for _, _, c in PARSE_DATA if c == cls)
        print(f"  clause/{cls}: {count}")

    parse_texts  = [d[0] for d in PARSE_DATA]
    parse_labels = [parse_label2id[d[1]] for d in PARSE_DATA]

    print("\n" + "="*60)
    print("TRAINING HEAD 1: parse_type classifier")
    print("="*60)
    train_head(
        texts=parse_texts,
        labels=parse_labels,
        label2id=parse_label2id,
        id2label=parse_id2label,
        label_names=PARSE_TYPES,
        model_path=MODEL_PARSE,
        ckpt_path=CKPT_PARSE,
        epochs=7,
    )

    clause_texts  = [d[0] for d in PARSE_DATA]
    clause_labels = [clause_label2id[d[2]] for d in PARSE_DATA]

    print("\n" + "="*60)
    print("TRAINING HEAD 2: clause_complexity classifier")
    print("="*60)
    train_head(
        texts=clause_texts,
        labels=clause_labels,
        label2id=clause_label2id,
        id2label=clause_id2label,
        label_names=CLAUSE_TYPES,
        model_path=MODEL_CLAUSE,
        ckpt_path=CKPT_CLAUSE,
        epochs=7,
    )

    # Save combined meta
    meta = {
        "agent":         "syntax_parser",
        "layer":         "2_language_domain",
        "thalamus_slot": "language.syntax",
        "model_parse":   MODEL_PARSE,
        "model_clause":  MODEL_CLAUSE,
        "parse_types":   PARSE_TYPES,
        "clause_types":  CLAUSE_TYPES,
        "boolean_flags": "rule-based (SyntaxFeatureExtractor)",
        "output_schema": {
            "parse_type":        "str — declarative | interrogative | imperative | exclamative | fragment",
            "parse_confidence":  "float 0-1",
            "clause_complexity": "str — simple | compound | complex | compound_complex",
            "clause_confidence": "float 0-1",
            "has_subordinate":   "bool",
            "subject_present":   "bool",
            "is_question":       "bool",
            "is_command":        "bool",
            "verb_density":      "str — low | normal | high",
            "word_count":        "int",
            "anomaly_flag":      "bool",
        }
    }
    with open(os.path.join(META_PATH, "agent_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nMeta saved to: {META_PATH}")
    print(f"Parse type model: {MODEL_PARSE}")
    print(f"Clause type model: {MODEL_CLAUSE}")

    # Quick inference smoke-test after training
    run_inference_test()


# ── Inference (safe to import — no training triggered) ────────────────────────
from transformers import pipeline as hf_pipeline

_parse_clf  = None
_clause_clf = None


def parse_syntax(text: str,
                 parse_model_path:  str = MODEL_PARSE,
                 clause_model_path: str = MODEL_CLAUSE) -> dict:
    """
    Full syntax parsing. Returns the language.syntax thalamus slot.
    Importing this module does NOT trigger training.
    """
    global _parse_clf, _clause_clf

    # Bug #11 fix: wrap in try/except and surface errors in the slot
    try:
        if _parse_clf is None:
            _parse_clf = hf_pipeline(
                "text-classification",
                model=parse_model_path,
                device=HF_DEVICE,   # Bug #4 fix: MPS-aware device
            )
        if _clause_clf is None:
            _clause_clf = hf_pipeline(
                "text-classification",
                model=clause_model_path,
                device=HF_DEVICE,
            )

        parse_result  = _parse_clf(text[:128])[0]
        clause_result = _clause_clf(text[:128])[0]
        features      = extractor.extract(text)

        return {
            "parse_type":        parse_result["label"],
            "parse_confidence":  round(parse_result["score"], 4),
            "clause_complexity": clause_result["label"],
            "clause_confidence": round(clause_result["score"], 4),
            "has_subordinate":   features["has_subordinate"],
            "subject_present":   features["subject_present"],
            "is_question":       features["is_question"],
            "is_command":        features["is_command"],
            "verb_density":      features["verb_density"],
            "word_count":        features["word_count"],
            "anomaly_flag":      features["anomaly_flag"],
            "error":             None,
        }

    except Exception as exc:
        # Bug #11 fix: return flagged error slot instead of raising silently
        return {
            "parse_type":        "unknown",
            "parse_confidence":  0.0,
            "clause_complexity": "unknown",
            "clause_confidence": 0.0,
            "has_subordinate":   False,
            "subject_present":   False,
            "is_question":       False,
            "is_command":        False,
            "verb_density":      "unknown",
            "word_count":        len(text.split()),
            "anomaly_flag":      True,
            "error":             f"agent_05_error: {exc}",
        }


def run_inference_test():
    """Run a quick smoke-test against known examples."""
    TEST_CASES = [
        ("What is the capital of France?",                                                           "interrogative", "simple"),
        ("The model achieved 94% accuracy on the test set.",                                          "declarative",   "simple"),
        ("Help me debug this Python function.",                                                       "imperative",    "simple"),
        ("Although the results were strong, the model failed in production because the data shifted.", "declarative",   "complex"),
        ("Done.",                                                                                     "fragment",      "simple"),
        ("What a fascinating result!",                                                                "exclamative",   "simple"),
        ("The server crashed, so we rolled back the deployment.",                                     "declarative",   "compound"),
    ]

    print("\nSyntax parser inference test:")
    for text, exp_parse, exp_clause in TEST_CASES:
        result = parse_syntax(text, MODEL_PARSE, MODEL_CLAUSE)
        if result["error"]:
            print(f"  ERROR: {result['error']}")
            continue
        pm = "✓" if result["parse_type"] == exp_parse else "✗"
        cm = "✓" if result["clause_complexity"] == exp_clause else "✗"
        print(f"  {pm}{cm} parse=[{result['parse_type']}] clause=[{result['clause_complexity']}]  '{text[:55]}'")
        print(f"      q={result['is_question']} cmd={result['is_command']} sub={result['has_subordinate']} verbs={result['verb_density']}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HSI Agent 05 — Syntax Parser")
    parser.add_argument("--train", action="store_true", help="Run training then save models")
    parser.add_argument("--test",  action="store_true", help="Run inference smoke-test only")
    args = parser.parse_args()

    if args.train:
        run_training()
    elif args.test:
        run_inference_test()
    else:
        parser.print_help()
