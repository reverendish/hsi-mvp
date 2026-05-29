#!/usr/bin/env python3
"""
HSI MVP — Agent 12: Symbolic Algebra
Layer 2, Mathematics & Formal Reasoning Domain
------------------------------------------------------------
Detects and classifies SYMBOLIC / ALGEBRAIC content in text.
Output slot: math.algebra

Handles expressions with variables, equations, inequalities,
polynomial forms, and abstract mathematical notation.

Outputs (structured):
  has_algebra:          bool  — algebraic content detected
  algebra_type:         str   — equation | inequality | expression |
                                system | polynomial | function | none
  variable_count:       str   — zero | one | multi
  is_linear:            bool  — linear (degree 1) detected
  is_quadratic:         bool  — degree 2 detected
  needs_simplification: bool  — unsimplified form detected
  has_solution:         bool  — solution / answer is stated
  confidence:           float

Architecture: DeBERTa-v3-small for algebra_type + rule-based
extractor for variable detection and structural flags.

Usage:
  Train:   python hsi_mvp_12_symbolic_algebra.py --train
  Infer:   python hsi_mvp_12_symbolic_algebra.py --infer
  Both:    python hsi_mvp_12_symbolic_algebra.py --train --infer
  (default with no flags: --infer only, expects saved model)
"""

# ── No subprocess pip install — use requirements.txt instead ──────────────────
# Bug #8 fix: removed subprocess.run pip install block.

import argparse
import os
import sys
import json
import re
from typing import Dict, Any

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

# ── Bug #2 fix: parse flags up front so training never runs at import time ────
# _ARGS is parsed only under __main__ guard below

# ── Bug #5 fix: drive root from env var, no hardcoded personal path ───────────
DRIVE_ROOT = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_PATH = f"{DRIVE_ROOT}/models/symbolic_algebra"
CKPT_PATH  = f"{DRIVE_ROOT}/checkpoints/symbolic_algebra"

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Bug #4 fix: proper MPS / CUDA / CPU device selection ─────────────────────
if torch.backends.mps.is_available():
    DEVICE     = torch.device("mps")
    DEVICE_INT = -1          # HF pipeline uses -1 for non-CUDA devices
elif torch.cuda.is_available():
    DEVICE     = torch.device("cuda")
    DEVICE_INT = 0
else:
    DEVICE     = torch.device("cpu")
    DEVICE_INT = -1

print(f"Device: {DEVICE}")

# ── Label schema ──────────────────────────────────────────────────────────────
ALGEBRA_TYPES = ["equation", "inequality", "expression", "system",
                 "polynomial", "function", "none"]
label2id = {c: i for i, c in enumerate(ALGEBRA_TYPES)}
id2label = {i: c for i, c in enumerate(ALGEBRA_TYPES)}
print(f"Algebra types: {ALGEBRA_TYPES}")


# ── Rule-based extractor ──────────────────────────────────────────────────────
class AlgebraFeatureExtractor:
    VARIABLE    = re.compile(r'\b([a-zA-Z])\b(?!\s*\()')   # single letter, not fn
    EQUATION    = re.compile(r'(?<![<>!])=(?!=)')           # = but not ==, !=, <=, >=
    INEQUALITY  = re.compile(r'[<>]|≤|≥|\\leq|\\geq|\bless than\b|\bgreater than\b|\bat most\b|\bat least\b', re.I)
    QUADRATIC   = re.compile(r'\bx\s*\^?\s*2\b|x²|\bquadratic\b|\bsquared\b', re.I)
    FUNCTION    = re.compile(r'\bf\s*\(|g\s*\(|h\s*\(|\bfunction\b|\bf\(x\)', re.I)
    SYSTEM_KW   = re.compile(r'\bsystem\b|\bsimultaneous\b|\btwo equations\b|\bsolve for x and y\b', re.I)
    SIMPLIFY_KW = re.compile(r'\bsimplify\b|\bexpand\b|\bfactorise\b|\bfactor\b|\bcollect\b', re.I)
    SOLUTION_KW = re.compile(r'\bx\s*=\s*\d|\bsolution\b|\broot\b|\bsolves?\b|\bthe answer is\b', re.I)
    LINEAR_KW   = re.compile(r'\blinear\b|\by\s*=\s*mx|\by\s*=\s*\d*x', re.I)
    POLY_KW     = re.compile(r'\bpolynomial\b|\bdegree\b|\bcoefficient\b|\bterm\b', re.I)

    def extract(self, text: str) -> Dict[str, Any]:
        vars_found = set(m.group(1).lower() for m in self.VARIABLE.finditer(text)
                         if m.group(1).lower() not in ("a", "i", "e", "o"))
        has_eq    = bool(self.EQUATION.search(text))
        has_ineq  = bool(self.INEQUALITY.search(text))
        has_quad  = bool(self.QUADRATIC.search(text))
        has_lin   = bool(self.LINEAR_KW.search(text)) or (len(vars_found) == 1 and has_eq and not has_quad)

        n_vars    = len(vars_found)
        var_label = "zero" if n_vars == 0 else ("one" if n_vars == 1 else "multi")

        return {
            "has_algebra":          len(vars_found) > 0 or has_eq or has_ineq,
            "variable_count":       var_label,
            "is_linear":            has_lin and not has_quad,
            "is_quadratic":         has_quad,
            "needs_simplification": bool(self.SIMPLIFY_KW.search(text)),
            "has_solution":         bool(self.SOLUTION_KW.search(text)),
        }


extractor = AlgebraFeatureExtractor()


# ── Training data ─────────────────────────────────────────────────────────────
# Bug #6 fix: expanded to 100+ examples (~15 per class) for reliable fine-tuning
RAW_DATA = [
    # ── equation ──
    ("Solve for x: 2x + 5 = 13", "equation"),
    ("Find x if 3x - 7 = 14.", "equation"),
    ("What is x when x + 4 = 10?", "equation"),
    ("Solve: 5x = 35", "equation"),
    ("If 2(x + 3) = 14, what is x?", "equation"),
    ("Solve the equation: x/3 + 2 = 5", "equation"),
    ("What value of x satisfies 4x - 1 = 3x + 5?", "equation"),
    ("Solve 7x = 49.", "equation"),
    ("Find y: 3y + 9 = 0", "equation"),
    ("Solve: 2a + 3b = 12 when b = 2.", "equation"),
    ("What is x if 10 - 2x = 4?", "equation"),
    ("Solve x² + 5x + 6 = 0.", "equation"),
    ("Find the roots of x² - 4 = 0.", "equation"),
    ("Solve: x² - 3x + 2 = 0", "equation"),
    ("What are the solutions to 2x² + x - 3 = 0?", "equation"),
    ("Solve: 3(2x - 1) = 15", "equation"),
    ("Find t if 4t + 8 = 0.", "equation"),

    # ── inequality ──
    ("Solve: 3x + 2 > 11", "inequality"),
    ("For what values of x is 2x - 4 ≤ 8?", "inequality"),
    ("Find x: 5x > 25", "inequality"),
    ("When is x + 3 < 10?", "inequality"),
    ("Solve the inequality: 4x - 1 ≥ 3", "inequality"),
    ("For what x is -2x + 6 > 0?", "inequality"),
    ("Solve: x/2 + 1 < 5", "inequality"),
    ("When is 3(x - 2) ≤ 9?", "inequality"),
    ("Find all x satisfying 2x + 5 > 3x - 1.", "inequality"),
    ("Solve: |x - 3| < 5", "inequality"),
    ("For what values is x² < 16?", "inequality"),
    ("Solve x - 7 ≥ 0.", "inequality"),
    ("Which values of n satisfy 2n + 1 < 9?", "inequality"),
    ("Solve: 5 - x > 2", "inequality"),
    ("For what x is 3x - 6 ≥ 0?", "inequality"),
    ("Solve the compound inequality: 1 < 2x + 3 < 7", "inequality"),

    # ── expression ──
    ("Simplify: 3x + 2x - x", "expression"),
    ("Expand: (x + 3)(x - 2)", "expression"),
    ("Simplify the expression: 4a + 3b - 2a + b", "expression"),
    ("Factorise: x² + 5x + 6", "expression"),
    ("Collect like terms: 5y + 3 - 2y + 7", "expression"),
    ("Expand and simplify: 2(x + 4) - 3(x - 1)", "expression"),
    ("Simplify: (2x²)(3x)", "expression"),
    ("Factorise: 6x² + 9x", "expression"),
    ("Simplify: (x + y)²", "expression"),
    ("Expand: (a + b)(a - b)", "expression"),
    ("Simplify the algebraic fraction: (x² - 4) / (x - 2)", "expression"),
    ("Simplify: 3(2x - 1) + 4(x + 2)", "expression"),
    ("Factorise completely: 12x² - 3", "expression"),
    ("Expand: (2x - 1)²", "expression"),
    ("Simplify: 2x³ / x²", "expression"),

    # ── system ──
    ("Solve simultaneously: x + y = 10, x - y = 4", "system"),
    ("Solve the system: 2x + y = 7 and x - y = 2", "system"),
    ("Find x and y: 3x + 2y = 12, x + y = 5", "system"),
    ("Solve simultaneously: 4x - y = 6 and 2x + y = 8", "system"),
    ("Solve the simultaneous equations: x + 2y = 11, 3x - y = 3", "system"),
    ("Solve for x and y: 5x + 3y = 21, x - y = 1", "system"),
    ("Use elimination to solve: 2x + 3y = 13, x + y = 5", "system"),
    ("Solve by substitution: y = 2x + 1, 3x + y = 16", "system"),
    ("Find x and y if x + y = 7 and 2x - y = 5.", "system"),
    ("Solve the pair of equations: 3x + y = 9 and x - y = 1.", "system"),
    ("Use the elimination method: 4x + 2y = 16, x + y = 5", "system"),
    ("Solve simultaneously: x = 3y and 2x + y = 14", "system"),
    ("Find all solutions: x + 2y = 8, 3x - y = 1", "system"),

    # ── polynomial ──
    ("What is the degree of 3x⁴ + 2x² - 5x + 1?", "polynomial"),
    ("Find the leading coefficient of 4x³ - x + 7.", "polynomial"),
    ("Divide the polynomial x³ + 3x² - x - 3 by (x - 1).", "polynomial"),
    ("Write a polynomial of degree 3 with roots 1, 2, and 3.", "polynomial"),
    ("Is 5x² - 3x + 2 a quadratic polynomial?", "polynomial"),
    ("What are the coefficients of x³ - 4x² + 6x - 4?", "polynomial"),
    ("Use the factor theorem to check if (x - 2) is a factor of x³ - 8.", "polynomial"),
    ("State the multiplicity of each root in (x - 1)²(x + 3).", "polynomial"),
    ("Evaluate the polynomial p(x) = 2x³ - x + 5 at x = 2.", "polynomial"),
    ("Perform synthetic division on x³ - 6x² + 11x - 6 by (x - 1).", "polynomial"),
    ("Find all roots of the polynomial x³ - 3x + 2.", "polynomial"),
    ("What is the remainder when x⁴ - 1 is divided by x - 1?", "polynomial"),
    ("Write a degree-2 polynomial with roots -1 and 4.", "polynomial"),
    ("Expand the polynomial (x + 2)(x - 1)(x + 3).", "polynomial"),

    # ── function ──
    ("What is f(3) if f(x) = 2x + 1?", "function"),
    ("Find g(x) = x² - 4 when x = 5.", "function"),
    ("What is the domain of f(x) = 1/(x - 3)?", "function"),
    ("Find the inverse of f(x) = 3x + 2.", "function"),
    ("Is f(x) = x² an even or odd function?", "function"),
    ("What is the range of f(x) = √x?", "function"),
    ("Find f(g(x)) where f(x) = x + 1 and g(x) = 2x.", "function"),
    ("What is the gradient of f(x) = x² at x = 3?", "function"),
    ("Sketch the function f(x) = |x - 2|.", "function"),
    ("Find where f(x) = x² - 4 crosses the x-axis.", "function"),
    ("What is h(-2) if h(x) = x³ + x?", "function"),
    ("Find the zeros of f(x) = 2x - 6.", "function"),
    ("Is f(x) = x³ an odd function?", "function"),
    ("Evaluate g(4) when g(x) = √x + 1.", "function"),
    ("Find the inverse function of f(x) = (x + 5)/2.", "function"),
    ("Describe the transformation of f(x) = (x - 3)² + 1.", "function"),

    # ── none ──
    ("What is the capital of France?", "none"),
    ("Help me write a cover letter.", "none"),
    ("Summarise this article.", "none"),
    ("What is 15 + 27?", "none"),           # pure arithmetic, no variables
    ("Divide 100 by 4.", "none"),
    ("How does photosynthesis work?", "none"),
    ("Translate this to Spanish.", "none"),
    ("What time is it in Tokyo?", "none"),
    ("Who wrote Pride and Prejudice?", "none"),
    ("Can you recommend a Python library for data visualisation?", "none"),
    ("The meeting is on Wednesday.", "none"),
    ("What is machine learning?", "none"),
    ("Explain the water cycle.", "none"),
    ("Who was the first person on the moon?", "none"),
    ("What is the speed of light?", "none"),
    ("How do I bake sourdough bread?", "none"),
]

print(f"\nTotal training examples: {len(RAW_DATA)}")
for cls in ALGEBRA_TYPES:
    c = sum(1 for _, t in RAW_DATA if t == cls)
    print(f"  {cls}: {c}")


# ── Training ──────────────────────────────────────────────────────────────────
def _init_classifier_weights(model):
    """Bug #1 fix: initialise the new classification head to avoid NaN gradients."""
    for name, param in model.classifier.named_parameters():
        if param.dim() > 1:
            torch.nn.init.xavier_uniform_(param.data)
        else:
            torch.nn.init.zeros_(param.data)
    print("Classifier weights initialised (Xavier / zeros).")


def train():
    from sklearn.model_selection import train_test_split
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_12.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global RAW_DATA
            RAW_DATA = json.load(f)

    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(CKPT_PATH,  exist_ok=True)

    texts  = [d[0] for d in RAW_DATA]
    labels = [label2id[d[1]] for d in RAW_DATA]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    train_ds = Dataset.from_dict({"text": train_texts, "label": train_labels})
    val_ds   = Dataset.from_dict({"text": val_texts,   "label": val_labels})

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256, padding=False)

    train_tok = train_ds.map(tokenize, batched=True).remove_columns(["text"])
    val_tok   = val_ds.map(tokenize,   batched=True).remove_columns(["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(ALGEBRA_TYPES),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    print(f"Model: {MODEL_NAME}  ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params)")

    # Bug #1 fix: initialise classification head before training
    _init_classifier_weights(model)

    accuracy_metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return accuracy_metric.compute(predictions=preds, references=labels)

    # Bug #1 fix: max_grad_norm=1.0 to prevent NaN gradient explosion;
    # fp16/bf16 disabled for MPS / CPU compatibility.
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
        logging_steps=10,
        report_to="none",
        save_total_limit=1,
        fp16=False,    # Bug #1 fix: disabled — unsafe on MPS/CPU
        bf16=False,    # Bug #1 fix: same
        max_grad_norm=1.0,   # Bug #1 fix: clip gradients to prevent NaN
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("\nStarting Symbolic Algebra training...")
    trainer.train()
    results = trainer.evaluate()
    print(f"\nFinal accuracy: {results.get('eval_accuracy', 0):.4f}")

    trainer.save_model(MODEL_PATH)
    tokenizer.save_pretrained(MODEL_PATH)

    meta = {
        "agent":         "symbolic_algebra",
        "layer":         "2_math_domain",
        "thalamus_slot": "math.algebra",
        "model_base":    MODEL_NAME,
        "classes":       ALGEBRA_TYPES,
        "label2id":      label2id,
        "id2label":      id2label,
        "output_schema": {
            "has_algebra":          "bool",
            "algebra_type":         "str — equation|inequality|expression|system|polynomial|function|none",
            "variable_count":       "str — zero|one|multi",
            "is_linear":            "bool",
            "is_quadratic":         "bool",
            "needs_simplification": "bool",
            "has_solution":         "bool",
            "confidence":           "float 0-1",
        }
    }
    with open(f"{MODEL_PATH}/agent_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata saved to: {MODEL_PATH}/agent_meta.json")


# ── Inference ─────────────────────────────────────────────────────────────────
# Bug #11 fix: failures are flagged explicitly rather than swallowed silently.
# Bug #12 fix: lazy singleton — load once, reuse; avoids global state at module level.
_clf_cache: Dict[str, Any] = {}

def _get_clf():
    if "pipeline" not in _clf_cache:
        _clf_cache["pipeline"] = hf_pipeline(
            "text-classification",
            model=MODEL_PATH,
            device=DEVICE_INT,
        )
    return _clf_cache["pipeline"]


def analyse_algebra(text: str) -> Dict[str, Any]:
    """Returns structured thalamus-compatible math.algebra output."""
    try:
        clf   = _get_clf()
        r     = clf(text[:256])[0]
        flags = extractor.extract(text)
        return {
            "has_algebra":          flags["has_algebra"],
            "algebra_type":         r["label"],
            "variable_count":       flags["variable_count"],
            "is_linear":            flags["is_linear"],
            "is_quadratic":         flags["is_quadratic"],
            "needs_simplification": flags["needs_simplification"],
            "has_solution":         flags["has_solution"],
            "confidence":           round(r["score"], 4),
            "error":                None,
        }
    except Exception as exc:
        # Bug #11 fix: surface failure into thalamus slot rather than hiding it
        return {
            "has_algebra":          False,
            "algebra_type":         "none",
            "variable_count":       "zero",
            "is_linear":            False,
            "is_quadratic":         False,
            "needs_simplification": False,
            "has_solution":         False,
            "confidence":           0.0,
            "error":                str(exc),
        }


# ── Smoke tests ───────────────────────────────────────────────────────────────
TESTS = [
    "Solve for x: 2x + 5 = 13",
    "Solve simultaneously: x + y = 10, x - y = 4",
    "What is the domain of f(x) = 1/(x - 3)?",
    "Simplify: 3x + 2x - x",
    "For what values of x is 2x - 4 ≤ 8?",
    "What is 15 + 27?",
    "Who wrote Hamlet?",
]


def run_infer():
    print("\nInference test:")
    for t in TESTS:
        result = analyse_algebra(t)
        print(f"  [{result['algebra_type']:12s}] conf={result['confidence']:.3f}  '{t}'")
        if result["error"]:
            print(f"    !! error: {result['error']}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    def _parse_args():
        p = argparse.ArgumentParser(description="HSI Agent 12 (Symbolic Algebra) CLI")
        p.add_argument("--train", action="store_true", help="Train the model")
        p.add_argument("--infer", action="store_true", help="Run inference smoke tests")
        args = p.parse_args()
        if not args.train and not args.infer:
            args.infer = True
        return args

    _ARGS = _parse_args()
    if _ARGS.train:
        train()
    if _ARGS.infer:
        run_infer()

    print(f"\nSymbolic Algebra agent ready.  Model path: {MODEL_PATH}")
