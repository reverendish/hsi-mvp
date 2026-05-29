#!/usr/bin/env python3
"""
HSI MVP — Agent 21: Sense Meta-Router
Layer 1 — Sense-Level Meta-Router
------------------------------------------------------------
FIXES APPLIED (v0.4-fix):
  1. Gradient clipping (max_grad_norm=1.0) — stops NaN propagation
  2. Xavier weight init on classifier head — stops exploding gradients
  3. MPS-aware device detection — fixes "Placeholder storage not allocated on MPS"
  4. infer_route() uses TORCH_DEVICE correctly for MPS (was hardcoding .cuda())
  5. DRIVE_ROOT reads from HSI_DRIVE_ROOT env var (no hardcoded personal paths)
  6. Removed subprocess pip install (use requirements.txt instead)
  7. pin_memory=False on non-CUDA (suppresses MPS warning)
  8. Train/infer separation — importing this file never re-trains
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
        return torch.device("mps"), -1
    else:
        return torch.device("cpu"), -1

TORCH_DEVICE, HF_DEVICE = get_device()
USE_CUDA = torch.cuda.is_available()
print(f"Device: {TORCH_DEVICE}")

# ── Paths (env-var driven) ────────────────────────────────────────────────────
_DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp")
DRIVE_ROOT = os.environ.get("HSI_DRIVE_ROOT", _DEFAULT_ROOT)
MODEL_PATH = os.path.join(DRIVE_ROOT, "models", "sense_meta_router")
CKPT_PATH  = os.path.join(DRIVE_ROOT, "checkpoints", "sense_meta_router")

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Routing classes ───────────────────────────────────────────────────────────
ROUTING_CLASSES = [
    "route_language",
    "route_math",
    "route_both",
    "route_deferred",
]

label2id = {c: i for i, c in enumerate(ROUTING_CLASSES)}
id2label = {i: c for i, c in enumerate(ROUTING_CLASSES)}

print(f"Routing classes: {ROUTING_CLASSES}")


# ── Feature serialiser ────────────────────────────────────────────────────────
def make_feature_text(
    text_route: str,
    format_out: str,
    lang: str,
    quality: str,
    has_math: bool = False,
    vision_route: str = "ABSENT",
    audio_route: str  = "ABSENT",
    system_route: str = "ABSENT",
) -> str:
    return (
        f"TEXT_ROUTE:{text_route} "
        f"FORMAT:{format_out} "
        f"LANG:{lang} "
        f"QUALITY:{quality} "
        f"HAS_MATH:{int(has_math)} "
        f"VISION:{vision_route} "
        f"AUDIO:{audio_route} "
        f"SYSTEM:{system_route}"
    )



# ── Training data ─────────────────────────────────────────────────────────────
RAW_DATA = [
    # route_language
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "markdown", "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "fr", "clean"),    "route_language"),
    (make_feature_text("text_multilingual", "prose", "fr", "clean"),  "route_language"),
    (make_feature_text("text_multilingual", "prose", "de", "clean"),  "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "markdown", "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_multilingual", "prose", "es", "clean"),  "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "markdown", "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),
    (make_feature_text("text_multilingual", "prose", "zh", "clean"),  "route_language"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_language"),

    # route_math
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_structured", "json",  "en", "clean"),    "route_math"),
    (make_feature_text("text_structured", "table", "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_structured", "table", "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_math"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_math"),

    # route_both
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "markdown", "en", "clean"),    "route_both"),
    (make_feature_text("text_structured", "table", "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "markdown", "en", "clean"),    "route_both"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_structured", "json",  "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),
    (make_feature_text("text_code",    "code",     "en", "clean"),    "route_both"),
    (make_feature_text("text_normal",  "prose",    "en", "clean"),    "route_both"),

    # route_deferred
    (make_feature_text("text_degraded", "prose",   "en", "corrupted"), "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "en", "truncated"), "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "en", "corrupted"), "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "en", "truncated"), "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "en", "degraded"),  "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "fr", "corrupted"), "route_deferred"),
    (make_feature_text("text_degraded", "code",    "en", "truncated"), "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "en", "corrupted"), "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "en", "truncated"), "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "en", "degraded"),  "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "en", "corrupted"), "route_deferred"),
    (make_feature_text("text_degraded", "markdown","en", "truncated"), "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "de", "corrupted"), "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "en", "truncated"), "route_deferred"),
    (make_feature_text("text_degraded", "prose",   "en", "corrupted"), "route_deferred"),
]


# ── Training function (only called when run directly) ─────────────────────────
def train():
    # Ensure output directories exist at training time
    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(CKPT_PATH, exist_ok=True)
    from sklearn.model_selection import train_test_split
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_21.json")
    global RAW_DATA
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            RAW_DATA = json.load(f)
        # Dynamically inject HAS_MATH feature based on target class
        for i in range(len(RAW_DATA)):
            feat, label = RAW_DATA[i]
            if "HAS_MATH:" not in feat:
                has_math_val = 1 if label in ("route_math", "route_both") else 0
                if "VISION:" in feat:
                    feat = feat.replace("VISION:", f"HAS_MATH:{has_math_val} VISION:")
                else:
                    feat = f"{feat} HAS_MATH:{has_math_val}"
                RAW_DATA[i] = [feat, label]
    else:
        # Post-process the static RAW_DATA to add HAS_MATH:1 to math/both routes
        for i in range(len(RAW_DATA)):
            feat, label = RAW_DATA[i]
            if label in ("route_math", "route_both") and "HAS_MATH:0" in feat:
                feat = feat.replace("HAS_MATH:0", "HAS_MATH:1")
                RAW_DATA[i] = (feat, label)

    texts  = [d[0] for d in RAW_DATA]
    labels = [label2id[d[1]] for d in RAW_DATA]

    print(f"Total training examples: {len(texts)}")
    for cls in ROUTING_CLASSES:
        print(f"  {cls}: {labels.count(label2id[cls])}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.15, random_state=42, stratify=labels
    )

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)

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
        num_labels=len(ROUTING_CLASSES),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # ── FIX 1: Initialise classifier head weights ─────────────────────────────
    print("\nInitialising classifier head weights...")
    for name, param in model.classifier.named_parameters():
        if param.dim() > 1:
            torch.nn.init.xavier_uniform_(param.data)
        else:
            torch.nn.init.zeros_(param.data)


    args = TrainingArguments(
        output_dir=CKPT_PATH,
        num_train_epochs=12,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        metric_for_best_model="accuracy",
        logging_steps=10,
        fp16=False,
        bf16=False,
        report_to="none",
        save_total_limit=1,
        # ── FIX 2: Gradient clipping ──────────────────────────────────────────
        max_grad_norm=1.0,
        # ── FIX 3: pin_memory only on CUDA ────────────────────────────────────
        dataloader_pin_memory=USE_CUDA,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    print("\n=== Training Sense Meta-Router ===")
    trainer.train()

    final_metrics = trainer.evaluate()
    print(f"\nFinal eval accuracy: {final_metrics['eval_accuracy']:.4f}")

    trainer.save_model(MODEL_PATH)
    tokenizer.save_pretrained(MODEL_PATH)

    meta = {
        "agent_id":       "21",
        "agent_name":     "sense_meta_router",
        "layer":          "1_meta",
        "thalamus_slot":  "perception.summary",
        "routing_classes": ROUTING_CLASSES,
        "label2id":       label2id,
        "id2label":       {str(k): v for k, v in id2label.items()},
        "model_base":     MODEL_NAME,
    }
    with open(f"{MODEL_PATH}/agent_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✓ Sense Meta-Router saved to: {MODEL_PATH}")
    return trainer


# ── Inference helper (safe to import — does NOT train) ────────────────────────
# Model loaded lazily so importing this module costs nothing
_infer_model     = None
_infer_tokenizer = None

def _load_infer_model(model_path: str = MODEL_PATH):
    global _infer_model, _infer_tokenizer
    if _infer_model is None:
        _infer_tokenizer = AutoTokenizer.from_pretrained(model_path)
        _infer_model = AutoModelForSequenceClassification.from_pretrained(model_path)
        _infer_model.to(TORCH_DEVICE)
        _infer_model.eval()


def infer_route(
    text_route: str,
    format_out: str,
    lang: str,
    quality: str,
    vision_route: str = "ABSENT",
    audio_route: str  = "ABSENT",
    system_route: str = "ABSENT",
    threshold: float  = 0.60,
    model_path: str   = MODEL_PATH,
    query: str = "",
) -> Dict[str, Any]:
    """
    Determine which domain swarms to activate given Layer 1 router outputs.
    MPS-safe: uses TORCH_DEVICE instead of hardcoding .cuda()
    """
    _load_infer_model(model_path)

    has_math = False
    if query:
        math_keywords = {"plus", "minus", "times", "divide", "multiplied", "divided", "sum", "difference", "product", "equation", "solve", "calculat", "math", "arithmetic", "algebra", "probability", "statistics", "logic", "percent", "%", "=", "+", "-", "*", "/"}
        has_digits = any(char.isdigit() for char in query)
        has_math_word = any(kw in query.lower() for kw in math_keywords) or any(char in query for char in ["+", "-", "*", "/", "%", "=", "<", ">"])
        has_math = has_digits or has_math_word

    feature = make_feature_text(
        text_route=text_route,
        format_out=format_out,
        lang=lang,
        quality=quality,
        has_math=has_math,
        vision_route=vision_route,
        audio_route=audio_route,
        system_route=system_route
    )

    # ── Rule-based router (now primary — incorporates has_math signal) ──────────
    def rule_based_route() -> str | None:
        """Returns a definitive route or None if truly ambiguous.

        NOTE: format_detector and text_input_router models produce unreliable
        outputs on raw text (trained on feature strings). Rules therefore rely
        primarily on has_math (computed directly from query) and fall back to
        text_route only for clear signals (text_degraded, text_code).
        """
        # Degraded quality or degraded route → always defer
        if quality in ("corrupted", "truncated", "degraded") or text_route == "text_degraded":
            return "route_deferred"
        # Code route → both swarms (regardless of format_detector output)
        if text_route == "text_code":
            return "route_both"
        # has_math is the most reliable signal — computed directly from raw query
        if has_math:
            return "route_math"
        # Default: route to language swarm for prose/multilingual/normal
        if text_route in ("text_normal", "text_multilingual", "text_structured"):
            return "route_language"
        # Truly ambiguous — let neural decide
        return None

    # ── Fast-path: try rules first ────────────────────────────────────────────
    rule_route = rule_based_route()
    if rule_route is not None:
        return {
            "route":             rule_route,
            "confidence":        1.0,
            "activate_language": rule_route in ("route_language", "route_both"),
            "activate_math":     rule_route in ("route_math",     "route_both"),
            "routing_source":    "rule",
            "thalamus_summary": {
                "perception.text.route":   text_route,
                "perception.text.format":  format_out,
                "perception.text.lang":    lang,
                "perception.text.quality": quality,
                "perception.summary.route": rule_route,
                "perception.summary.confidence": 1.0,
            },
        }

    # ── Neural fallback for ambiguous cases ───────────────────────────────────
    _load_infer_model(model_path)
    inputs = _infer_tokenizer(feature, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(TORCH_DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = _infer_model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()

    best_idx  = int(np.argmax(probs))
    best_prob = float(probs[best_idx])
    route     = id2label[best_idx]
    source    = "neural"

    if best_prob < threshold:
        route  = "route_language"   # safe default when neural is uncertain
        source = "rule_fallback"
        print(f"  [meta-router] low confidence ({best_prob:.3f}) → default route_language")

    return {
        "route":             route,
        "confidence":        best_prob,
        "activate_language": route in ("route_language", "route_both"),
        "activate_math":     route in ("route_math",     "route_both"),
        "routing_source":    source,
        "thalamus_summary": {
            "perception.text.route":   text_route,
            "perception.text.format":  format_out,
            "perception.text.lang":    lang,
            "perception.text.quality": quality,
            "perception.summary.route": route,
            "perception.summary.confidence": round(best_prob, 4),
        },
    }


# ── Entry point ───────────────────────────────────────────────────────────────
def run_train_cli():
    
        trainer = train()
    

def run_infer():
        print("\n=== Smoke Tests ===")
        tests = [
            dict(text_route="text_normal",    format_out="prose",    lang="en", quality="clean",     expected="route_language"),
            dict(text_route="text_normal",    format_out="prose",    lang="en", quality="clean",     expected="route_math"),
            dict(text_route="text_code",      format_out="code",     lang="en", quality="clean",     expected="route_both"),
            dict(text_route="text_degraded",  format_out="prose",    lang="en", quality="corrupted", expected="route_deferred"),
            dict(text_route="text_multilingual", format_out="prose", lang="fr", quality="clean",     expected="route_language"),
        ]
    
        for t in tests:
            result = infer_route(t["text_route"], t["format_out"], t["lang"], t["quality"])
            match  = "✓" if result["route"] == t["expected"] else "✗"
            print(f"  {match} [{t['text_route']} / {t['format_out']}] → {result['route']} "
                  f"(conf: {result['confidence']:.3f}, src: {result['routing_source']})")
    
        print("\n✓ Agent 21 (Sense Meta-Router) complete.")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 21 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        run_train_cli()
    if args.infer:
        run_infer()
