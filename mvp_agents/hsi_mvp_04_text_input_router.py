#!/usr/bin/env python3
"""
HSI MVP — Agent 04: Text-Input Router
Layer 1, Text-Input Swarm — ROUTER
------------------------------------------------------------
FIXES APPLIED (v0.4-fix):
  1. Gradient clipping (max_grad_norm=1.0) — stops NaN propagation
  2. Xavier weight init on classifier head — stops exploding gradients
  3. MPS-aware device detection (Apple Silicon safe)
  4. DRIVE_ROOT reads from HSI_DRIVE_ROOT env var (no hardcoded paths)
  5. Removed subprocess pip install (use requirements.txt instead)
  6. pin_memory=False on non-CUDA (suppresses MPS warning)
  7. Train/infer separation — training only runs when __name__ == '__main__'
     so importing this file for inference never re-trains
"""

import os, sys, json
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
)
import evaluate

# ── Device detection (MPS-safe) ───────────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), 0
    elif torch.backends.mps.is_available():
        return torch.device("mps"), -1   # HF pipeline uses -1 for non-CUDA
    else:
        return torch.device("cpu"), -1

TORCH_DEVICE, HF_DEVICE = get_device()
USE_CUDA = torch.cuda.is_available()
print(f"Device: {TORCH_DEVICE}")

# ── Paths (env-var driven, no hardcoded personal paths) ───────────────────────
_DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp")
DRIVE_ROOT = os.environ.get("HSI_DRIVE_ROOT", _DEFAULT_ROOT)
MODEL_PATH = os.path.join(DRIVE_ROOT, "models", "text_input_router")
CKPT_PATH  = os.path.join(DRIVE_ROOT, "checkpoints", "text_input_router")

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Routing classes ───────────────────────────────────────────────────────────
ROUTING_CLASSES = [
    "text_normal",
    "text_multilingual",
    "text_degraded",
    "text_code",
    "text_structured",
]

label2id = {c: i for i, c in enumerate(ROUTING_CLASSES)}
id2label = {i: c for i, c in enumerate(ROUTING_CLASSES)}

print(f"Routing classes: {ROUTING_CLASSES}")


# ── Feature serialiser ────────────────────────────────────────────────────────
def make_feature_text(format_out: str, lang: str, is_english: bool,
                      quality: str, truncation_score: float) -> str:
    return (
        f"FORMAT:{format_out} "
        f"LANG:{lang} "
        f"ENGLISH:{str(is_english).upper()} "
        f"QUALITY:{quality} "
        f"TRUNC_SCORE:{truncation_score:.2f}"
    )


# ── Training data ─────────────────────────────────────────────────────────────
RAW_DATA = [
    # text_normal — clean English prose
    (make_feature_text("prose", "en", True,  "clean",     0.00), "text_normal"),
    (make_feature_text("prose", "en", True,  "clean",     0.05), "text_normal"),
    (make_feature_text("prose", "en", True,  "clean",     0.00), "text_normal"),
    (make_feature_text("prose", "en", True,  "clean",     0.10), "text_normal"),
    (make_feature_text("prose", "en", True,  "clean",     0.00), "text_normal"),
    (make_feature_text("prose", "en", True,  "degraded",  0.00), "text_normal"),
    (make_feature_text("prose", "en", True,  "clean",     0.15), "text_normal"),
    (make_feature_text("prose", "en", True,  "clean",     0.00), "text_normal"),
    (make_feature_text("prose", "en", True,  "clean",     0.05), "text_normal"),
    (make_feature_text("prose", "en", True,  "clean",     0.00), "text_normal"),
    (make_feature_text("markdown", "en", True, "clean",   0.00), "text_normal"),
    (make_feature_text("markdown", "en", True, "clean",   0.05), "text_normal"),
    (make_feature_text("prose", "en", True,  "clean",     0.20), "text_normal"),
    (make_feature_text("prose", "en", True,  "clean",     0.00), "text_normal"),
    (make_feature_text("prose", "en", True,  "clean",     0.08), "text_normal"),

    # text_multilingual — non-English content
    (make_feature_text("prose", "fr", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "de", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "es", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "zh", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "ja", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "ar", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "ru", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "ko", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "hi", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "pt", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "it", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "nl", False, "clean",     0.00), "text_multilingual"),
    (make_feature_text("prose", "other", False, "clean",  0.00), "text_multilingual"),
    (make_feature_text("markdown", "fr", False, "clean",  0.00), "text_multilingual"),
    (make_feature_text("prose", "de", False, "clean",     0.05), "text_multilingual"),

    # text_degraded — encoding/quality issues
    (make_feature_text("prose", "en", True,  "corrupted", 0.00), "text_degraded"),
    (make_feature_text("prose", "en", True,  "corrupted", 0.00), "text_degraded"),
    (make_feature_text("prose", "en", True,  "truncated", 0.80), "text_degraded"),
    (make_feature_text("prose", "en", True,  "truncated", 0.65), "text_degraded"),
    (make_feature_text("prose", "en", True,  "degraded",  0.30), "text_degraded"),
    (make_feature_text("prose", "en", True,  "degraded",  0.50), "text_degraded"),
    (make_feature_text("prose", "fr", False, "corrupted", 0.00), "text_degraded"),
    (make_feature_text("prose", "en", True,  "truncated", 0.90), "text_degraded"),
    (make_feature_text("prose", "en", True,  "corrupted", 0.00), "text_degraded"),
    (make_feature_text("prose", "de", False, "corrupted", 0.00), "text_degraded"),
    (make_feature_text("prose", "en", True,  "truncated", 0.70), "text_degraded"),
    (make_feature_text("prose", "en", True,  "degraded",  0.40), "text_degraded"),
    (make_feature_text("markdown", "en", True, "truncated", 0.80), "text_degraded"),
    (make_feature_text("prose", "en", True,  "corrupted", 0.00), "text_degraded"),
    (make_feature_text("prose", "en", True,  "degraded",  0.60), "text_degraded"),

    # text_code — source code
    (make_feature_text("code", "en", True,  "clean",     0.00), "text_code"),
    (make_feature_text("code", "en", True,  "clean",     0.00), "text_code"),
    (make_feature_text("code", "en", True,  "clean",     0.05), "text_code"),
    (make_feature_text("code", "en", True,  "clean",     0.00), "text_code"),
    (make_feature_text("code", "en", True,  "clean",     0.10), "text_code"),
    (make_feature_text("code", "en", True,  "degraded",  0.00), "text_code"),
    (make_feature_text("code", "en", True,  "clean",     0.00), "text_code"),
    (make_feature_text("code", "en", True,  "clean",     0.05), "text_code"),
    (make_feature_text("code", "other", False, "clean",  0.00), "text_code"),
    (make_feature_text("code", "de",  False, "clean",    0.00), "text_code"),
    (make_feature_text("code", "en", True,  "clean",     0.00), "text_code"),
    (make_feature_text("code", "en", True,  "truncated", 0.40), "text_code"),
    (make_feature_text("code", "en", True,  "clean",     0.00), "text_code"),
    (make_feature_text("code", "fr", False, "clean",     0.00), "text_code"),
    (make_feature_text("code", "en", True,  "clean",     0.00), "text_code"),

    # text_structured — JSON, tables, CSV
    (make_feature_text("json",  "en", True, "clean",  0.00), "text_structured"),
    (make_feature_text("json",  "en", True, "clean",  0.00), "text_structured"),
    (make_feature_text("table", "en", True, "clean",  0.00), "text_structured"),
    (make_feature_text("table", "en", True, "clean",  0.00), "text_structured"),
    (make_feature_text("json",  "en", True, "clean",  0.05), "text_structured"),
    (make_feature_text("table", "en", True, "clean",  0.10), "text_structured"),
    (make_feature_text("json",  "en", True, "degraded", 0.00), "text_structured"),
    (make_feature_text("json",  "en", True, "clean",  0.00), "text_structured"),
    (make_feature_text("table", "fr", False, "clean", 0.00), "text_structured"),
    (make_feature_text("json",  "de", False, "clean", 0.00), "text_structured"),
    (make_feature_text("table", "en", True, "clean",  0.00), "text_structured"),
    (make_feature_text("json",  "en", True, "clean",  0.00), "text_structured"),
    (make_feature_text("table", "en", True, "clean",  0.05), "text_structured"),
    (make_feature_text("json",  "en", True, "clean",  0.00), "text_structured"),
    (make_feature_text("table", "en", True, "truncated", 0.50), "text_structured"),
]

print(f"\nTotal training examples: {len(RAW_DATA)}")
for cls in ROUTING_CLASSES:
    count = sum(1 for _, c in RAW_DATA if c == cls)
    print(f"  {cls}: {count}")


# ── Training function (only called when run directly, never on import) ─────────
def train():
    # Ensure output directories exist at training time
    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(CKPT_PATH, exist_ok=True)
    from sklearn.model_selection import train_test_split
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_04.json")
    global RAW_DATA
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            RAW_DATA = json.load(f)
    texts  = [d[0] for d in RAW_DATA]
    labels = [label2id[d[1]] for d in RAW_DATA]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    train_dataset = Dataset.from_dict({"text": train_texts, "label": train_labels})
    val_dataset   = Dataset.from_dict({"text": val_texts,   "label": val_labels})
    print(f"\nTrain: {len(train_dataset)}  Val: {len(val_dataset)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=64, padding=False)

    train_tok = train_dataset.map(tokenize, batched=True).remove_columns(["text"])
    val_tok   = val_dataset.map(tokenize,   batched=True).remove_columns(["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(ROUTING_CLASSES),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # ── FIX 1: Initialise classifier head weights properly ────────────────────
    # Without this, randomly-initialised heads produce NaN gradients immediately.
    print("\nInitialising classifier head weights...")
    for name, param in model.classifier.named_parameters():
        if param.dim() > 1:
            torch.nn.init.xavier_uniform_(param.data)
        else:
            torch.nn.init.zeros_(param.data)


    accuracy_metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc   = accuracy_metric.compute(predictions=preds, references=labels)
        result = {"accuracy": acc["accuracy"]}
        from collections import defaultdict
        correct = defaultdict(int); total_c = defaultdict(int)
        for p, l in zip(preds, labels):
            total_c[l] += 1
            if p == l: correct[l] += 1
        for i, cls in enumerate(ROUTING_CLASSES):
            if total_c[i]: result[f"acc_{cls}"] = correct[i] / total_c[i]
        return result

    training_args = TrainingArguments(
        output_dir=CKPT_PATH,
        num_train_epochs=8,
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
        fp16=False,
        bf16=False,
        # ── FIX 2: Gradient clipping — prevents NaN propagation ──────────────
        max_grad_norm=1.0,
        # ── FIX 3: Disable pin_memory on non-CUDA (suppresses MPS warning) ───
        dataloader_pin_memory=USE_CUDA,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("\nStarting Text-Input Router training...")
    trainer.train()

    results = trainer.evaluate()
    print("\nFinal evaluation:")
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")

    trainer.save_model(MODEL_PATH)
    tokenizer.save_pretrained(MODEL_PATH)

    meta = {
        "agent":         "text_input_router",
        "layer":         "1_text_input_swarm_router",
        "thalamus_slot": "perception.text",
        "routing_classes": ROUTING_CLASSES,
        "label2id":      label2id,
        "id2label":      id2label,
        "input":         "Feature string serialised from agents 01, 02, 03 outputs",
        "feature_format":"FORMAT:{fmt} LANG:{lang} ENGLISH:{bool} QUALITY:{qual} TRUNC_SCORE:{float}",
    }
    with open(f"{MODEL_PATH}/agent_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nModel saved to: {MODEL_PATH}")
    return trainer


# ── Inference (safe to import — does NOT train) ───────────────────────────────
from transformers import pipeline as hf_pipeline

_router_clf = None

def route_text_input(
    format_output: Dict,
    language_output: Dict,
    quality_output: Dict,
    model_path: str = MODEL_PATH,
) -> Dict:
    global _router_clf
    if _router_clf is None:
        _router_clf = hf_pipeline(
            "text-classification",
            model=model_path,
            device=HF_DEVICE,
        )

    feature_text = make_feature_text(
        format_out      = format_output.get("format", "prose"),
        lang            = language_output.get("language", "en"),
        is_english      = language_output.get("is_english", True),
        quality         = quality_output.get("quality_class", "clean"),
        truncation_score= quality_output.get("truncation_score", 0.0),
    )

    result    = _router_clf(feature_text)[0]
    route     = result["label"]
    confidence= result["score"]

    flag_attention = (
        quality_output.get("quality_class") in ("corrupted", "truncated") or
        quality_output.get("flag_low_quality", False)
    )

    notes = []
    if not language_output.get("is_english", True):
        notes.append(f"non-English input ({language_output.get('language', '?')})")
    if quality_output.get("flag_low_quality", False):
        notes.append(f"quality flag: {quality_output.get('quality_class', '?')}")
    if format_output.get("format") in ("code", "json", "table"):
        notes.append(f"structured format: {format_output.get('format')}")

    return {
        "route":            route,
        "confidence":       round(confidence, 4),
        "format":           format_output.get("format", "prose"),
        "language":         language_output.get("language", "en"),
        "is_english":       language_output.get("is_english", True),
        "quality_class":    quality_output.get("quality_class", "clean"),
        "truncation_score": quality_output.get("truncation_score", 0.0),
        "flag_attention":   flag_attention,
        "processing_note":  "; ".join(notes) if notes else "standard",
    }


# ── Entry point — training only runs when executed directly ───────────────────
def run_train_cli():
    
        trainer = train()
    
        # Quick test after training

def run_infer():
        TEST_CASES = [
            {
                "format_output":   {"format": "prose",    "confidence": 0.97},
                "language_output": {"language": "en",     "is_english": True,  "confidence": 0.99},
                "quality_output":  {"quality_class": "clean", "flag_low_quality": False, "truncation_score": 0.0},
                "expected_route":  "text_normal",
            },
            {
                "format_output":   {"format": "prose",    "confidence": 0.95},
                "language_output": {"language": "fr",     "is_english": False, "confidence": 0.98},
                "quality_output":  {"quality_class": "clean", "flag_low_quality": False, "truncation_score": 0.0},
                "expected_route":  "text_multilingual",
            },
            {
                "format_output":   {"format": "prose",    "confidence": 0.91},
                "language_output": {"language": "en",     "is_english": True,  "confidence": 0.85},
                "quality_output":  {"quality_class": "truncated", "flag_low_quality": True, "truncation_score": 0.85},
                "expected_route":  "text_degraded",
            },
            {
                "format_output":   {"format": "code",     "confidence": 0.99},
                "language_output": {"language": "en",     "is_english": True,  "confidence": 0.95},
                "quality_output":  {"quality_class": "clean", "flag_low_quality": False, "truncation_score": 0.0},
                "expected_route":  "text_code",
            },
            {
                "format_output":   {"format": "json",     "confidence": 0.98},
                "language_output": {"language": "en",     "is_english": True,  "confidence": 0.99},
                "quality_output":  {"quality_class": "clean", "flag_low_quality": False, "truncation_score": 0.0},
                "expected_route":  "text_structured",
            },
        ]
    
        print("\nRouting test:")
        for tc in TEST_CASES:
            result = route_text_input(tc["format_output"], tc["language_output"], tc["quality_output"], MODEL_PATH)
            match  = "✓" if result["route"] == tc["expected_route"] else "✗"
            print(f"  {match} [{result['route']} {result['confidence']:.2f}] note: '{result['processing_note']}'")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 04 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        run_train_cli()
    if args.infer:
        run_infer()
