#!/usr/bin/env python3
"""
HSI MVP — Agent 11: Arithmetic
Layer 2, Mathematics & Formal Reasoning Domain (first subagent)
------------------------------------------------------------
Detects and classifies ARITHMETIC content in text.
Output slot: math.arithmetic

This is the first Layer 2 Math Domain agent. It receives compressed
text from Layer 1 and determines whether arithmetic computation is
present, what operation type is involved, and flags potential issues.

Outputs (structured):
  has_arithmetic:       bool  — arithmetic computation detected
  operation_type:       str   — addition | subtraction | multiplication |
                                division | mixed | exponentiation | none
  operand_type:         str   — integer | decimal | fraction | percentage |
                                currency | mixed | none
  result_present:       bool  — an answer/result is stated in the text
  overflow_risk:        bool  — very large numbers detected
  unit_mismatch_flag:   bool  — mixed unit types detected (e.g. km + miles)
  confidence:           float

Architecture: Two DeBERTa-v3-small classifiers (operation_type,
operand_type) + a fast rule-based extractor for boolean flags.

Usage:
  Train:   python hsi_mvp_11_arithmetic.py --train
  Infer:   python hsi_mvp_11_arithmetic.py --infer
  Both:    python hsi_mvp_11_arithmetic.py --train --infer
  (default with no flags: --infer only, expects saved models)
"""

# ── No subprocess pip install — use requirements.txt instead ─────────────────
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
# evaluate is imported lazily inside training functions

# ── Bug #2 fix: parse flags up front so training never runs at import time ────
# _ARGS is parsed only under __main__ guard below

# ── Bug #5 fix: drive root from env var, no hardcoded personal path ───────────
DRIVE_ROOT    = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_OP      = f"{DRIVE_ROOT}/models/arithmetic_op_type"
MODEL_OPERAND = f"{DRIVE_ROOT}/models/arithmetic_operand_type"
CKPT_OP       = f"{DRIVE_ROOT}/checkpoints/arithmetic_op_type"
CKPT_OPERAND  = f"{DRIVE_ROOT}/checkpoints/arithmetic_operand_type"
META_PATH     = f"{DRIVE_ROOT}/models/arithmetic"

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Bug #4 fix: proper MPS / CUDA / CPU device selection ─────────────────────
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    DEVICE_INT = -1
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    DEVICE_INT = 0
else:
    DEVICE = torch.device("cpu")
    DEVICE_INT = -1

print(f"Device: {DEVICE}")

# ── Label schemas ─────────────────────────────────────────────────────────────
OPERATION_TYPES = ["addition", "subtraction", "multiplication", "division",
                   "exponentiation", "mixed", "none"]
OPERAND_TYPES   = ["integer", "decimal", "fraction", "percentage",
                   "currency", "mixed", "none"]

op_label2id      = {c: i for i, c in enumerate(OPERATION_TYPES)}
op_id2label      = {i: c for i, c in enumerate(OPERATION_TYPES)}
operand_label2id = {c: i for i, c in enumerate(OPERAND_TYPES)}
operand_id2label = {i: c for i, c in enumerate(OPERAND_TYPES)}

print(f"Operation types: {OPERATION_TYPES}")
print(f"Operand types:   {OPERAND_TYPES}")


# ── Rule-based feature extractor ─────────────────────────────────────────────
class ArithmeticFeatureExtractor:
    ADD_WORDS    = re.compile(r'\b(add|plus|sum|total|combined|altogether|and|more than)\b', re.I)
    SUB_WORDS    = re.compile(r'\b(subtract|minus|less|fewer|difference|remaining|take away|reduce)\b', re.I)
    MUL_WORDS    = re.compile(r'\b(multiply|times|product|doubled|tripled|per|each|of)\b', re.I)
    DIV_WORDS    = re.compile(r'\b(divide|divided by|ratio|quotient|per|split|half|third|quarter)\b', re.I)
    EXP_WORDS    = re.compile(r'\b(squared|cubed|power|exponent|\^|\*\*|to the power)\b', re.I)
    LARGE_NUM    = re.compile(r'\b\d{8,}\b')
    CURRENCY     = re.compile(r'[£$€¥₹]\s*\d|(\d+\s*(dollars?|pounds?|euros?|yen|rupees?))', re.I)
    PERCENTAGE   = re.compile(r'\d+\s*%|\d+\s*percent', re.I)
    DECIMAL      = re.compile(r'\b\d+\.\d+\b')
    FRACTION     = re.compile(r'\b\d+/\d+\b|\bhalf\b|\bthird\b|\bquarter\b', re.I)
    RESULT_WORDS = re.compile(r'\b(equals?|=|is|gives?|results? in|answer is|total is)\b', re.I)
    HAS_NUMBER   = re.compile(r'\b\d+\b')

    def extract(self, text: str) -> Dict[str, Any]:
        t = text
        has_num = bool(self.HAS_NUMBER.search(t))
        op_hits = {
            "addition":       bool(self.ADD_WORDS.search(t)) or "+" in t,
            "subtraction":    bool(self.SUB_WORDS.search(t)) or "-" in t,
            "multiplication": bool(self.MUL_WORDS.search(t)) or "*" in t or "×" in t,
            "division":       bool(self.DIV_WORDS.search(t)) or "/" in t or "÷" in t,
            "exponentiation": bool(self.EXP_WORDS.search(t)),
        }
        n_ops = sum(op_hits.values())
        if n_ops == 0:
            op_rule = "none"
        elif n_ops > 1:
            op_rule = "mixed"
        else:
            op_rule = next(k for k, v in op_hits.items() if v)

        has_currency   = bool(self.CURRENCY.search(t))
        has_percentage = bool(self.PERCENTAGE.search(t))
        has_decimal    = bool(self.DECIMAL.search(t))
        has_fraction   = bool(self.FRACTION.search(t))

        operand_types = []
        if has_currency:   operand_types.append("currency")
        if has_percentage: operand_types.append("percentage")
        if has_decimal:    operand_types.append("decimal")
        if has_fraction:   operand_types.append("fraction")

        if len(operand_types) > 1:
            operand_rule = "mixed"
        elif len(operand_types) == 1:
            operand_rule = operand_types[0]
        elif has_num:
            operand_rule = "integer"
        else:
            operand_rule = "none"

        return {
            "has_arithmetic":     has_num and op_rule != "none",
            "overflow_risk":      bool(self.LARGE_NUM.search(t)),
            "unit_mismatch_flag": len(re.findall(
                r'\b(km|miles?|kg|lbs?|litres?|gallons?|celsius|fahrenheit)\b', t, re.I)) > 1,
            "result_present":     bool(self.RESULT_WORDS.search(t)),
            "_op_rule":           op_rule,
            "_operand_rule":      operand_rule,
        }


extractor = ArithmeticFeatureExtractor()


# ── Bug #6 fix: expanded training data (~10+ per class) ──────────────────────
# (text, operation_type, operand_type)
RAW_DATA = [
    # ── addition ──
    ("What is 15 + 27?", "addition", "integer"),
    ("Add 450 and 230 together.", "addition", "integer"),
    ("The total of 8, 12, and 5 is?", "addition", "integer"),
    ("Combine £300 and £150 to get the total.", "addition", "currency"),
    ("What is 3.5 + 2.7?", "addition", "decimal"),
    ("Sum of 1/4 and 1/3 equals what?", "addition", "fraction"),
    ("If I have 45% and add another 20%, what do I get?", "addition", "percentage"),
    ("10 plus 20 plus 30 equals 60.", "addition", "integer"),
    ("Add £1,200.50 to £890.75.", "addition", "currency"),
    ("0.001 + 0.002 + 0.003 = ?", "addition", "decimal"),
    ("What is the sum of 100 and 200 and 300?", "addition", "integer"),
    ("My salary of £35,000 plus a bonus of £5,000 gives me a total of £40,000.", "addition", "currency"),
    ("Three quarters plus one quarter equals one.", "addition", "fraction"),
    ("The combined weight is 45.2 kg + 38.7 kg.", "addition", "decimal"),

    # ── subtraction ──
    ("What is 100 minus 37?", "subtraction", "integer"),
    ("Subtract 15 from 200.", "subtraction", "integer"),
    ("The difference between 500 and 320 is?", "subtraction", "integer"),
    ("How much change from £20 if I spend £13.50?", "subtraction", "currency"),
    ("5.8 - 2.3 = ?", "subtraction", "decimal"),
    ("If 60% is used, how much remains?", "subtraction", "percentage"),
    ("Take 1/3 away from 1/2.", "subtraction", "fraction"),
    ("Revenue fell from £2M to £1.4M, a reduction of £600k.", "subtraction", "currency"),
    ("Remove 0.05 from 1.0.", "subtraction", "decimal"),
    ("1000 minus 999 equals 1.", "subtraction", "integer"),
    ("The budget is £50,000; after spending £32,400, how much is left?", "subtraction", "currency"),
    ("From 100%, subtract 35% for taxes.", "subtraction", "percentage"),

    # ── multiplication ──
    ("What is 7 times 8?", "multiplication", "integer"),
    ("Multiply 15 by 4.", "multiplication", "integer"),
    ("The product of 12 and 9 is?", "multiplication", "integer"),
    ("If each item costs £4.99, what do 6 items cost?", "multiplication", "currency"),
    ("3.14 × 5 = ?", "multiplication", "decimal"),
    ("Double 250.", "multiplication", "integer"),
    ("Triple the amount of 33.", "multiplication", "integer"),
    ("25% of 200 is?", "multiplication", "percentage"),
    ("Multiply 2/3 by 3.", "multiplication", "fraction"),
    ("6 workers each earning £450 per week totals how much?", "multiplication", "currency"),
    ("1.5 times 40 = ?", "multiplication", "decimal"),
    ("What is 3 squared?", "multiplication", "integer"),

    # ── division ──
    ("Divide 100 by 4.", "division", "integer"),
    ("What is 200 divided by 8?", "division", "integer"),
    ("Split £300 equally among 6 people.", "division", "currency"),
    ("What is the ratio of 3 to 9?", "division", "integer"),
    ("15.6 / 3 = ?", "division", "decimal"),
    ("Half of 250 is?", "division", "integer"),
    ("What is one third of 90?", "division", "fraction"),
    ("Divide the 40% share equally among 4 stakeholders.", "division", "percentage"),
    ("Share £1,200 between two partners.", "division", "currency"),
    ("What is 7.5 / 2.5?", "division", "decimal"),
    ("If 360 items are packed into boxes of 12, how many boxes?", "division", "integer"),
    ("Cut 3/4 into three equal parts.", "division", "fraction"),

    # ── exponentiation ──
    ("What is 2 to the power of 10?", "exponentiation", "integer"),
    ("Calculate 5 squared.", "exponentiation", "integer"),
    ("What is 3 cubed?", "exponentiation", "integer"),
    ("Compute 10^6.", "exponentiation", "integer"),
    ("2**8 in Python gives?", "exponentiation", "integer"),
    ("What is the square root of 144?", "exponentiation", "integer"),
    ("Raise 4 to the power of 3.", "exponentiation", "integer"),
    ("Calculate 1.05^10 for compound growth.", "exponentiation", "decimal"),
    ("What is 9 to the power of 0?", "exponentiation", "integer"),
    ("Evaluate 2^32.", "exponentiation", "integer"),
    ("What does 100^0.5 equal?", "exponentiation", "decimal"),
    ("Find 7 to the power of 2.", "exponentiation", "integer"),

    # ── mixed ──
    ("Calculate (5 + 3) × 4 - 2.", "mixed", "integer"),
    ("What is 10% of 250 plus £30?", "mixed", "mixed"),
    ("Divide 100 by 4 then add 15.", "mixed", "integer"),
    ("((200 - 50) * 3) / 5 = ?", "mixed", "integer"),
    ("A 15% discount on £120, then add £10 delivery.", "mixed", "mixed"),
    ("Triple 20 then subtract 10 then halve the result.", "mixed", "integer"),
    ("Compute (3.5 + 1.5) / 2^2.", "mixed", "decimal"),
    ("What is 1/4 of 200 plus 3 times 10?", "mixed", "mixed"),
    ("Start with £500, deduct 20%, then add £50.", "mixed", "mixed"),
    ("Sum the squares of 3 and 4, then find the square root.", "mixed", "integer"),
    ("Multiply 0.5 by 80 then divide by 4.", "mixed", "decimal"),
    ("Take 100, subtract 30%, then multiply by 2.", "mixed", "mixed"),

    # ── none ──
    ("What is the capital of France?", "none", "none"),
    ("Explain how neural networks work.", "none", "none"),
    ("Write a poem about autumn.", "none", "none"),
    ("What are the main causes of the French Revolution?", "none", "none"),
    ("Summarise this article for me.", "none", "none"),
    ("How do I install Python on Windows?", "none", "none"),
    ("Debug this function for me.", "none", "none"),
    ("What does REST stand for?", "none", "none"),
    ("Translate this text into French.", "none", "none"),
    ("Who wrote Hamlet?", "none", "none"),
    ("The meeting is on Thursday.", "none", "none"),
    ("Can you recommend a good book?", "none", "none"),
]


def _print_data_summary():
    print(f"\nTotal training examples: {len(RAW_DATA)}")
    for cls in OPERATION_TYPES:
        c = sum(1 for _, op, _ in RAW_DATA if op == cls)
        print(f"  op/{cls}: {c}")


# ── Bug #1 fix: classifier head init helper ───────────────────────────────────
def _init_classifier_head(model):
    """Xavier-init the new classification head to prevent NaN gradients."""
    for name, param in model.classifier.named_parameters():
        if param.dim() > 1:
            torch.nn.init.xavier_uniform_(param.data)
        else:
            torch.nn.init.zeros_(param.data)


# ── Dataset helpers ───────────────────────────────────────────────────────────
def build_dataset(data, label_col_idx, label2id):
    texts  = [d[0] for d in data]
    labels = [label2id[d[label_col_idx]] for d in data]
    tr_t, val_t, tr_l, val_l = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    return (Dataset.from_dict({"text": tr_t, "label": tr_l}),
            Dataset.from_dict({"text": val_t, "label": val_l}))


def _make_compute_metrics():
    import evaluate
    accuracy_metric = evaluate.load("accuracy")
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return accuracy_metric.compute(predictions=preds, references=labels)
    return compute_metrics


def train_head(model_name, train_ds, val_ds, label2id, id2label,
               output_dir, ckpt_dir, num_labels, epochs=6):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tok_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=200, padding=False)

    train_tok = train_ds.map(tok_fn, batched=True).remove_columns(["text"])
    val_tok   = val_ds.map(tok_fn,   batched=True).remove_columns(["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # Bug #1: initialise classification head before training
    _init_classifier_head(model)

    args = TrainingArguments(
        output_dir=ckpt_dir,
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
        logging_steps=10,
        report_to="none",
        save_total_limit=1,
        fp16=False,        # Bug #1: disabled — crashes on MPS/CPU
        bf16=False,        # Bug #1: disabled — same
        max_grad_norm=1.0, # Bug #1: clip gradients to prevent NaN propagation
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_make_compute_metrics(),
    )

    trainer.train()
    results = trainer.evaluate()
    print(f"\n  [{output_dir.split('/')[-1]}] accuracy: {results.get('eval_accuracy', 0):.4f}")

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return results


# ── Training block — only runs with --train flag ──────────────────────────────
def run_training():
    from sklearn.model_selection import train_test_split
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_11.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global RAW_DATA
            RAW_DATA = json.load(f)

    _print_data_summary()

    for path in [MODEL_OP, MODEL_OPERAND, CKPT_OP, CKPT_OPERAND, META_PATH]:
        os.makedirs(path, exist_ok=True)

    print("\n=== Training: Operation Type Classifier ===")
    tr_op, val_op = build_dataset(RAW_DATA, 1, op_label2id)
    train_head(MODEL_NAME, tr_op, val_op, op_label2id, op_id2label,
               MODEL_OP, CKPT_OP, len(OPERATION_TYPES))

    print("\n=== Training: Operand Type Classifier ===")
    tr_opd, val_opd = build_dataset(RAW_DATA, 2, operand_label2id)
    train_head(MODEL_NAME, tr_opd, val_opd, operand_label2id, operand_id2label,
               MODEL_OPERAND, CKPT_OPERAND, len(OPERAND_TYPES))

    meta = {
        "agent":         "arithmetic",
        "layer":         "2_math_domain",
        "thalamus_slot": "math.arithmetic",
        "model_base":    MODEL_NAME,
        "heads": {
            "operation_type": {"classes": OPERATION_TYPES, "model_path": MODEL_OP},
            "operand_type":   {"classes": OPERAND_TYPES,   "model_path": MODEL_OPERAND},
        },
        "rule_based_flags": ["has_arithmetic", "overflow_risk", "unit_mismatch_flag", "result_present"],
        "output_schema": {
            "has_arithmetic":     "bool",
            "operation_type":     "str — addition|subtraction|multiplication|division|exponentiation|mixed|none",
            "operand_type":       "str — integer|decimal|fraction|percentage|currency|mixed|none",
            "result_present":     "bool",
            "overflow_risk":      "bool",
            "unit_mismatch_flag": "bool",
            "confidence":         "float 0-1",
        }
    }
    with open(f"{META_PATH}/agent_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nMetadata saved to: {META_PATH}/agent_meta.json")


# ── Inference ─────────────────────────────────────────────────────────────────
# Lazy-loaded globals — initialised once, reused across calls.
_clf_op  = None
_clf_opd = None


def analyse_arithmetic(text: str) -> Dict[str, Any]:
    """
    Full structured output for the thalamus math.arithmetic slot.
    Usage: import and call from the Math Domain Router (agent 15).

    Bug #11 fix: exceptions are caught and surfaced as explicit error
    fields rather than silently swallowed.
    """
    global _clf_op, _clf_opd

    # Bug #11: wrap model loading with explicit error surfacing
    try:
        if _clf_op is None:
            _clf_op = hf_pipeline("text-classification",
                                   model=MODEL_OP, device=DEVICE_INT)
        if _clf_opd is None:
            _clf_opd = hf_pipeline("text-classification",
                                    model=MODEL_OPERAND, device=DEVICE_INT)
    except Exception as e:
        error_msg = f"[agent11] model load failed: {type(e).__name__}: {e}"
        print(f"ERROR {error_msg}", file=sys.stderr)
        return {
            "has_arithmetic":     False,
            "operation_type":     "LOAD_ERROR",
            "operand_type":       "LOAD_ERROR",
            "result_present":     False,
            "overflow_risk":      False,
            "unit_mismatch_flag": False,
            "confidence":         0.0,
            "error":              error_msg,
        }

    # Bug #11: wrap inference with explicit error surfacing
    try:
        r_op  = _clf_op(text[:200])[0]
        r_opd = _clf_opd(text[:200])[0]
    except Exception as e:
        error_msg = f"[agent11] inference failed: {type(e).__name__}: {e}"
        print(f"ERROR {error_msg}", file=sys.stderr)
        return {
            "has_arithmetic":     False,
            "operation_type":     "INFER_ERROR",
            "operand_type":       "INFER_ERROR",
            "result_present":     False,
            "overflow_risk":      False,
            "unit_mismatch_flag": False,
            "confidence":         0.0,
            "error":              error_msg,
        }

    flags = extractor.extract(text)

    return {
        "has_arithmetic":     flags["has_arithmetic"],
        "operation_type":     r_op["label"],
        "operand_type":       r_opd["label"],
        "result_present":     flags["result_present"],
        "overflow_risk":      flags["overflow_risk"],
        "unit_mismatch_flag": flags["unit_mismatch_flag"],
        "confidence":         round((r_op["score"] + r_opd["score"]) / 2, 4),
    }


# ── Inference test ────────────────────────────────────────────────────────────
TESTS = [
    ("What is 15 + 27?",                                 "addition",       "integer"),
    ("Divide £300 equally among 6 people.",              "division",       "currency"),
    ("Calculate (5 + 3) × 4 - 2.",                      "mixed",          "integer"),
    ("What is the capital of France?",                   "none",           "none"),
    ("Compute 10^6.",                                    "exponentiation", "integer"),
    ("A 15% discount on £120, then add £10 delivery.",  "mixed",          "mixed"),
]


def run_inference():
    print("\nInference test:")
    for text, expected_op, expected_opd in TESTS:
        result = analyse_arithmetic(text)
        if "error" in result:
            print(f"  ERROR: {result['error']}  [{text}]")
            continue
        op_mark  = "✓" if result["operation_type"] == expected_op  else "✗"
        opd_mark = "✓" if result["operand_type"]   == expected_opd else "✗"
        print(
            f"  {op_mark}{opd_mark} op=[{result['operation_type']}]"
            f" operand=[{result['operand_type']}]"
            f" arith={result['has_arithmetic']}"
            f" conf={result['confidence']:.2f}"
            f"  |  {text}"
        )
    print(f"\nArithmetic agent ready. Models: {DRIVE_ROOT}/models/arithmetic*/")


# ── Entrypoint ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    def _parse_args():
        p = argparse.ArgumentParser(description="HSI Agent 11 (Arithmetic) CLI")
        p.add_argument("--train", action="store_true", help="Train the models")
        p.add_argument("--infer", action="store_true", help="Run inference smoke tests")
        args = p.parse_args()
        if not args.train and not args.infer:
            args.infer = True
        return args

    _ARGS = _parse_args()
    if _ARGS.train:
        run_training()
    if _ARGS.infer:
        run_inference()
