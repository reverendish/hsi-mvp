#!/usr/bin/env python3
"""
HSI MVP — Agent 09: Sentiment / Affect Classifier
Layer 2, Language Domain
------------------------------------------------------------
Detects the EMOTIONAL VALENCE and AFFECT STATE of text.
Output slot: language.sentiment

This is the fifth Language Domain subagent. Sentiment here is
broader than simple positive/negative: the system also captures
the arousal dimension (calm vs activated) and the target of
the affect (self, system, topic, other). This follows the
valence-arousal model from affective computing.

Outputs:
  valence:              str   — positive | negative | neutral | mixed
  valence_confidence:   float
  arousal:              str   — high | moderate | low
  arousal_confidence:   float
  affect_target:        str   — self | system | topic | other | none
  target_confidence:    float
  has_frustration:      bool  — frustration / irritation signals
  has_enthusiasm:       bool  — excitement / enthusiasm signals
  has_uncertainty:      bool  — doubt / hedging signals
  has_satisfaction:     bool  — satisfaction / approval signals
  intensity:            str   — strong | moderate | mild
  anomaly_flag:         bool  — sentiment is contradictory or cannot be determined

Valence:
  positive  — favourable, pleased, encouraged
  negative  — unfavourable, frustrated, disappointed, concerned
  neutral   — factual, no clear affect
  mixed     — contains both positive and negative signals

Arousal (activation level):
  high      — excited, urgent, alarmed, enthusiastic
  moderate  — engaged but calm
  low       — disengaged, bored, minimal affect

Affect target:
  self      — about the speaker's own state
  system    — about the AI / model / pipeline
  topic     — about the subject being discussed
  other     — about another person or entity
  none      — no identifiable target

Usage:
  Training:  python hsi_mvp_09_sentiment_affect.py --train
  Inference: import and call classify_sentiment(text)

  In Colab:
    1. Mount Drive: from google.colab import drive; drive.mount('/content/drive')
    2. Train:  %run hsi_mvp_09_sentiment_affect.py --train
    3. Infer:  from hsi_mvp_09_sentiment_affect import classify_sentiment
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
    pipeline as hf_pipeline,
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

DEVICE    = get_device()
# hf_pipeline wants int (-1=CPU, 0=first GPU) or a torch.device for MPS
HF_DEVICE = -1 if DEVICE.type == "cpu" else (0 if DEVICE.type == "cuda" else DEVICE)
USE_CUDA  = DEVICE.type == "cuda"

print(f"Device: {DEVICE}")

# ── Paths (Bug #5 fix: env var with fallback) ─────────────────────────────────
DRIVE_ROOT    = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_VALENCE = os.path.join(DRIVE_ROOT, "models", "sentiment_valence")
MODEL_AROUSAL = os.path.join(DRIVE_ROOT, "models", "sentiment_arousal")
MODEL_TARGET  = os.path.join(DRIVE_ROOT, "models", "sentiment_target")
CKPT_VALENCE  = os.path.join(DRIVE_ROOT, "checkpoints", "sentiment_valence")
CKPT_AROUSAL  = os.path.join(DRIVE_ROOT, "checkpoints", "sentiment_arousal")
CKPT_TARGET   = os.path.join(DRIVE_ROOT, "checkpoints", "sentiment_target")
META_PATH     = os.path.join(DRIVE_ROOT, "models", "sentiment_affect")

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Label schemas ─────────────────────────────────────────────────────────────
VALENCE_CLASSES = ["positive", "negative", "neutral", "mixed"]
AROUSAL_CLASSES = ["high", "moderate", "low"]
TARGET_CLASSES  = ["self", "system", "topic", "other", "none"]

valence_label2id = {c: i for i, c in enumerate(VALENCE_CLASSES)}
valence_id2label = {i: c for i, c in enumerate(VALENCE_CLASSES)}
arousal_label2id = {c: i for i, c in enumerate(AROUSAL_CLASSES)}
arousal_id2label = {i: c for i, c in enumerate(AROUSAL_CLASSES)}
target_label2id  = {c: i for i, c in enumerate(TARGET_CLASSES)}
target_id2label  = {i: c for i, c in enumerate(TARGET_CLASSES)}

print(f"Valence: {VALENCE_CLASSES}")
print(f"Arousal: {AROUSAL_CLASSES}")
print(f"Target:  {TARGET_CLASSES}")


# ── Rule-based feature extractor ─────────────────────────────────────────────
class AffectFeatureExtractor:
    """Detects boolean affect signals using lexical rules."""

    FRUSTRATION = re.compile(
        r'\b(frustrated|annoyed|broken|wrong|doesn\'t work|not working|failed|error|crash|'
        r'stuck|struggling|confused|can\'t|cannot|broken|useless|terrible|awful|hate|'
        r'why doesn\'t|why won\'t|keeps failing|doesn\'t make sense|problem|issue|bug)\b',
        re.IGNORECASE)

    ENTHUSIASM = re.compile(
        r'\b(amazing|excellent|fantastic|brilliant|love|great|awesome|incredible|perfect|'
        r'exactly what|works perfectly|nailed it|finally|breakthrough|so much better|'
        r'impressive|excited|thrilled|wonderful|outstanding|beautiful)\b',
        re.IGNORECASE)

    UNCERTAINTY = re.compile(
        r'\b(not sure|maybe|perhaps|might|could be|I think|I believe|I guess|possibly|'
        r'probably|unsure|unclear|uncertain|I wonder|I\'m not certain|don\'t know|'
        r'it depends|hard to say|difficult to tell)\b',
        re.IGNORECASE)

    SATISFACTION = re.compile(
        r'\b(works|working|correct|right|good|fine|solid|acceptable|satisfactory|'
        r'makes sense|understood|clear|helpful|useful|nice|thank|thanks|appreciate|'
        r'looks good|seems right|that helps)\b',
        re.IGNORECASE)

    INTENSITY_HIGH = re.compile(
        r'\b(extremely|absolutely|completely|totally|utterly|terrible|amazing|'
        r'critical|urgent|must|immediately|!!|so much)\b',
        re.IGNORECASE)

    INTENSITY_MILD = re.compile(
        r'\b(slightly|a bit|somewhat|kind of|sort of|fairly|rather|a little)\b',
        re.IGNORECASE)

    def extract(self, text: str) -> Dict[str, Any]:
        has_frustration  = bool(self.FRUSTRATION.search(text))
        has_enthusiasm   = bool(self.ENTHUSIASM.search(text))
        has_uncertainty  = bool(self.UNCERTAINTY.search(text))
        has_satisfaction = bool(self.SATISFACTION.search(text))

        if bool(self.INTENSITY_HIGH.search(text)):
            intensity = "strong"
        elif bool(self.INTENSITY_MILD.search(text)):
            intensity = "mild"
        else:
            intensity = "moderate"

        anomaly = (has_frustration and has_enthusiasm)  # contradictory signals

        return {
            "has_frustration":  has_frustration,
            "has_enthusiasm":   has_enthusiasm,
            "has_uncertainty":  has_uncertainty,
            "has_satisfaction": has_satisfaction,
            "intensity":        intensity,
            "anomaly_flag":     anomaly,
        }


extractor = AffectFeatureExtractor()


# ── Training data ─────────────────────────────────────────────────────────────
# Format: (text, valence, arousal, affect_target)

SENTIMENT_DATA = [
    # ── positive / high / system ──
    ("The model works perfectly — exactly what I needed!",          "positive", "high",     "system"),
    ("Amazing, the accuracy jumped to 97% after retraining!",      "positive", "high",     "system"),
    ("This is incredible — the format detector nailed every test.", "positive", "high",     "system"),
    ("Finally it works! The routing is correct for all cases.",     "positive", "high",     "system"),
    ("Outstanding results — all five agents trained successfully.", "positive", "high",     "system"),

    # ── positive / moderate / system ──
    ("The model seems to be working well on the test cases.",       "positive", "moderate", "system"),
    ("Results look good — accuracy is solid at 94%.",              "positive", "moderate", "system"),
    ("The training completed without errors, which is a good sign.","positive", "moderate", "system"),
    ("The inference output looks correct.",                         "positive", "moderate", "system"),
    ("The pipeline ran smoothly this time.",                        "positive", "moderate", "system"),
    ("The architecture makes sense now that I've read the spec.",   "positive", "moderate", "system"),
    ("Checkpoints saved successfully to Drive.",                    "positive", "moderate", "system"),
    ("The syntax parser is handling edge cases better than expected.", "positive", "moderate", "system"),

    # ── positive / low / topic ──
    ("Sparse coding is an elegant solution to the noise problem.",  "positive", "low",      "topic"),
    ("The hierarchical approach has clear advantages over MoE.",    "positive", "low",      "topic"),
    ("DeBERTa is a solid choice for classification tasks.",         "positive", "low",      "topic"),
    ("The thalamus concept translates well from neuroscience.",     "positive", "low",      "topic"),

    # ── positive / moderate / self ──
    ("I finally understand how the meta-router works.",             "positive", "moderate", "self"),
    ("I managed to get the training running in under 10 minutes.",  "positive", "moderate", "self"),
    ("I think I've got the data pipeline working correctly now.",   "positive", "moderate", "self"),

    # ── positive / high / other ──
    ("The research team did an excellent job on the architecture.", "positive", "high",     "other"),
    ("Hugging Face's documentation is really clear and helpful.",   "positive", "high",     "other"),

    # ── negative / high / system ──
    ("The model keeps failing — I don't understand why!",           "negative", "high",     "system"),
    ("This is completely broken. The validation loss is exploding.", "negative", "high",     "system"),
    ("The pipeline crashed again at the same step.",                "negative", "high",     "system"),
    ("The router is not working at all — every prediction is wrong.", "negative", "high",   "system"),
    ("Critical error: CUDA out of memory even with batch size 4.",  "negative", "high",     "system"),

    # ── negative / moderate / system ──
    ("The model isn't generalising as well as I hoped.",            "negative", "moderate", "system"),
    ("Validation accuracy dropped after epoch 4.",                  "negative", "moderate", "system"),
    ("The inference is slower than expected on the T4.",            "negative", "moderate", "system"),
    ("The checkpoint wasn't saved before the session disconnected.", "negative", "moderate", "system"),
    ("The format detector is misclassifying markdown as prose.",    "negative", "moderate", "system"),
    ("I'm not satisfied with the accuracy on the 'fragment' class.", "negative", "moderate", "system"),
    ("The training data seems too small for this task.",            "negative", "moderate", "system"),

    # ── negative / high / self ──
    ("I've been stuck on this for three days and I'm exhausted.",   "negative", "high",     "self"),
    ("I can't figure out why the loss isn't decreasing.",           "negative", "high",     "self"),
    ("This is so frustrating — nothing is working.",                "negative", "high",     "self"),

    # ── negative / moderate / self ──
    ("I'm struggling to understand the meta-router training data.", "negative", "moderate", "self"),
    ("I'm not sure this approach is going to work.",                "negative", "moderate", "self"),
    ("I'm having trouble getting the DeBERTa tokeniser to handle long inputs.", "negative", "moderate", "self"),

    # ── negative / low / topic ──
    ("The monolithic transformer approach has significant limitations.", "negative", "low",  "topic"),
    ("Colab free tier session limits are a real bottleneck.",        "negative", "low",      "topic"),
    ("The lack of modularity in standard LLMs is a design flaw.",   "negative", "low",      "topic"),

    # ── neutral / low / topic ──
    ("The model achieved 94% accuracy on the validation set.",      "neutral",  "low",      "topic"),
    ("The total parameter count is approximately 7.8 billion.",     "neutral",  "low",      "topic"),
    ("DeBERTa-v3-small has 44 million parameters.",                 "neutral",  "low",      "topic"),
    ("The training script saves checkpoints every 30 minutes.",     "neutral",  "low",      "topic"),
    ("The batch size is 16 and the learning rate is 2e-5.",         "neutral",  "low",      "topic"),
    ("Layer 2 receives compressed outputs from Layer 1.",           "neutral",  "low",      "topic"),
    ("The thalamus is a passive, engineered data structure.",       "neutral",  "low",      "topic"),
    ("The system uses fp16 mixed-precision on GPU.",                "neutral",  "low",      "topic"),
    ("The meta-router dispatches queries to domain swarms.",        "neutral",  "low",      "topic"),
    ("The architecture is described in the spec document v0.3.",    "neutral",  "low",      "topic"),
    ("Training proceeds bottom-up: Layer 1 first, then Layer 2.",  "neutral",  "low",      "topic"),
    ("The PFC model is Phi-4-mini with 3.8 billion parameters.",    "neutral",  "low",      "topic"),
    ("The language domain has eight subagents.",                    "neutral",  "low",      "topic"),
    ("The system state swarm monitors latency and error rates.",    "neutral",  "low",      "topic"),
    ("Python was created by Guido van Rossum.",                     "neutral",  "low",      "topic"),

    # ── neutral / moderate / none ──
    ("What is the capital of France?",                              "neutral",  "moderate", "none"),
    ("How many parameters does DeBERTa-v3-small have?",            "neutral",  "moderate", "none"),
    ("Can you explain how the meta-router works?",                  "neutral",  "moderate", "none"),
    ("Summarise the HSI architecture.",                             "neutral",  "moderate", "none"),
    ("What is the learning rate used in the training script?",      "neutral",  "moderate", "none"),

    # ── mixed / moderate / system ──
    ("The accuracy is good but the inference speed is terrible.",   "mixed",    "moderate", "system"),
    ("The format detector works well, but the router is broken.",   "mixed",    "moderate", "system"),
    ("I love the architecture but hate how long training takes.",   "mixed",    "moderate", "system"),
    ("Results are encouraging, yet the overfitting is concerning.", "mixed",    "moderate", "system"),
    ("Training succeeded but the model isn't generalising.",       "mixed",    "moderate", "system"),
    ("The approach is elegant but the training data is lacking.",   "mixed",    "moderate", "topic"),
    ("I'm happy with the accuracy but worried about latency.",      "mixed",    "moderate", "self"),

    # ── mixed / high / system ──
    ("The model is amazing on code but completely fails on tables!","mixed",    "high",     "system"),
    ("Incredible accuracy on English, but terrible on German!",     "mixed",    "high",     "system"),
]


# ── Helper: initialise new classifier head weights (Bug #1 fix) ───────────────
def _init_classifier_weights(model):
    """Xavier-initialise the new classification head to prevent NaN gradients."""
    for name, param in model.classifier.named_parameters():
        if param.dim() > 1:
            torch.nn.init.xavier_uniform_(param.data)
        else:
            torch.nn.init.zeros_(param.data)


# ── Helper: train one head ────────────────────────────────────────────────────
def train_head(texts, labels, label2id, id2label, label_names,
               model_path, ckpt_path, epochs=7):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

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
        MODEL_NAME,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # Bug #1 fix: initialise new head before training to prevent NaN gradients
    _init_classifier_weights(model_obj)

    acc_metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, lbls = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": acc_metric.compute(predictions=preds, references=lbls)["accuracy"]}

    for path in [model_path, ckpt_path]:
        os.makedirs(path, exist_ok=True)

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
        fp16=False,        # Bug #1 fix: disabled — unsafe on MPS/CPU
        bf16=False,        # Bug #1 fix: disabled — unsafe on MPS/CPU
        max_grad_norm=1.0, # Bug #1 fix: clip gradients to prevent NaN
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


# ── Training entry point (Bug #2 fix: only runs with --train flag) ────────────
def run_training():
    from sklearn.model_selection import train_test_split
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_09.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global SENTIMENT_DATA
            SENTIMENT_DATA = json.load(f)

    print(f"\nTotal training examples: {len(SENTIMENT_DATA)}")
    for cls in VALENCE_CLASSES:
        count = sum(1 for _, v, _, _ in SENTIMENT_DATA if v == cls)
        print(f"  valence/{cls}: {count}")
    for cls in AROUSAL_CLASSES:
        count = sum(1 for _, _, a, _ in SENTIMENT_DATA if a == cls)
        print(f"  arousal/{cls}: {count}")
    for cls in TARGET_CLASSES:
        count = sum(1 for _, _, _, t in SENTIMENT_DATA if t == cls)
        print(f"  target/{cls}: {count}")

    # Train valence head
    print("\n" + "="*60)
    print("TRAINING HEAD 1: valence classifier")
    print("="*60)
    valence_texts  = [d[0] for d in SENTIMENT_DATA]
    valence_labels = [valence_label2id[d[1]] for d in SENTIMENT_DATA]
    train_head(valence_texts, valence_labels, valence_label2id, valence_id2label,
               VALENCE_CLASSES, MODEL_VALENCE, CKPT_VALENCE)

    # Train arousal head
    print("\n" + "="*60)
    print("TRAINING HEAD 2: arousal classifier")
    print("="*60)
    arousal_texts  = [d[0] for d in SENTIMENT_DATA]
    arousal_labels = [arousal_label2id[d[2]] for d in SENTIMENT_DATA]
    train_head(arousal_texts, arousal_labels, arousal_label2id, arousal_id2label,
               AROUSAL_CLASSES, MODEL_AROUSAL, CKPT_AROUSAL)

    # Train affect target head
    print("\n" + "="*60)
    print("TRAINING HEAD 3: affect_target classifier")
    print("="*60)
    target_texts  = [d[0] for d in SENTIMENT_DATA]
    target_labels = [target_label2id[d[3]] for d in SENTIMENT_DATA]
    train_head(target_texts, target_labels, target_label2id, target_id2label,
               TARGET_CLASSES, MODEL_TARGET, CKPT_TARGET)

    # Save meta
    os.makedirs(META_PATH, exist_ok=True)
    meta = {
        "agent":           "sentiment_affect",
        "layer":           "2_language_domain",
        "thalamus_slot":   "language.sentiment",
        "model_valence":   MODEL_VALENCE,
        "model_arousal":   MODEL_AROUSAL,
        "model_target":    MODEL_TARGET,
        "valence_classes": VALENCE_CLASSES,
        "arousal_classes": AROUSAL_CLASSES,
        "target_classes":  TARGET_CLASSES,
        "boolean_flags":   "rule-based (AffectFeatureExtractor)",
        "output_schema": {
            "valence":             "str — positive | negative | neutral | mixed",
            "valence_confidence":  "float 0-1",
            "arousal":             "str — high | moderate | low",
            "arousal_confidence":  "float 0-1",
            "affect_target":       "str — self | system | topic | other | none",
            "target_confidence":   "float 0-1",
            "has_frustration":     "bool",
            "has_enthusiasm":      "bool",
            "has_uncertainty":     "bool",
            "has_satisfaction":    "bool",
            "intensity":           "str — strong | moderate | mild",
            "anomaly_flag":        "bool",
        }
    }
    with open(os.path.join(META_PATH, "agent_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nMeta saved to: {META_PATH}")


# ── Lazy-loaded classifier handles ───────────────────────────────────────────
_valence_clf = None
_arousal_clf = None
_target_clf  = None


# ── Inference function ────────────────────────────────────────────────────────
def classify_sentiment(text: str,
                        valence_model_path: str = MODEL_VALENCE,
                        arousal_model_path: str = MODEL_AROUSAL,
                        target_model_path:  str = MODEL_TARGET) -> dict:
    """
    Classify sentiment valence, arousal, and affect target.
    Returns the language.sentiment thalamus slot.

    On failure the slot is still returned with anomaly_flag=True and an
    'error' key so the thalamus receives a flagged value rather than
    a silent hardcoded default (Bug #11 fix).
    """
    global _valence_clf, _arousal_clf, _target_clf

    try:
        if _valence_clf is None:
            _valence_clf = hf_pipeline(
                "text-classification",
                model=valence_model_path,
                device=HF_DEVICE,
            )
        if _arousal_clf is None:
            _arousal_clf = hf_pipeline(
                "text-classification",
                model=arousal_model_path,
                device=HF_DEVICE,
            )
        if _target_clf is None:
            _target_clf = hf_pipeline(
                "text-classification",
                model=target_model_path,
                device=HF_DEVICE,
            )

        valence_result = _valence_clf(text[:128])[0]
        arousal_result = _arousal_clf(text[:128])[0]
        target_result  = _target_clf(text[:128])[0]
        features       = extractor.extract(text)

        return {
            "valence":            valence_result["label"],
            "valence_confidence": round(valence_result["score"], 4),
            "arousal":            arousal_result["label"],
            "arousal_confidence": round(arousal_result["score"], 4),
            "affect_target":      target_result["label"],
            "target_confidence":  round(target_result["score"], 4),
            "has_frustration":    features["has_frustration"],
            "has_enthusiasm":     features["has_enthusiasm"],
            "has_uncertainty":    features["has_uncertainty"],
            "has_satisfaction":   features["has_satisfaction"],
            "intensity":          features["intensity"],
            "anomaly_flag":       features["anomaly_flag"],
        }

    except Exception as exc:
        # Bug #11 fix: surface failures explicitly rather than returning silent defaults
        features = extractor.extract(text)
        return {
            "valence":            "neutral",
            "valence_confidence": 0.0,
            "arousal":            "moderate",
            "arousal_confidence": 0.0,
            "affect_target":      "none",
            "target_confidence":  0.0,
            "has_frustration":    features["has_frustration"],
            "has_enthusiasm":     features["has_enthusiasm"],
            "has_uncertainty":    features["has_uncertainty"],
            "has_satisfaction":   features["has_satisfaction"],
            "intensity":          features["intensity"],
            "anomaly_flag":       True,
            "error":              str(exc),
        }


# ── Quick inference test ──────────────────────────────────────────────────────
def run_inference_test():
    TEST_CASES = [
        ("The model works perfectly — exactly what I needed!",          "positive", "high",     "system"),
        ("The model keeps failing — I don't understand why!",           "negative", "high",     "system"),
        ("The total parameter count is approximately 7.8 billion.",     "neutral",  "low",      "topic"),
        ("The accuracy is good but the inference speed is terrible.",   "mixed",    "moderate", "system"),
        ("I'm struggling to understand the meta-router.",               "negative", "moderate", "self"),
        ("Amazing, accuracy jumped to 97% after retraining!",          "positive", "high",     "system"),
        ("The approach is elegant but the training data is lacking.",   "mixed",    "moderate", "topic"),
        ("I finally understand how the meta-router works.",             "positive", "moderate", "self"),
        ("What is the capital of France?",                              "neutral",  "moderate", "none"),
    ]

    print("\nSentiment / Affect inference test:")
    for text, exp_val, exp_ar, exp_tgt in TEST_CASES:
        result = classify_sentiment(text, MODEL_VALENCE, MODEL_AROUSAL, MODEL_TARGET)

        # Bug #11 fix: surface any inference errors prominently
        if "error" in result:
            print(f"  !! ERROR for '{text[:55]}': {result['error']}")
            continue

        vm = "✓" if result["valence"]       == exp_val  else "✗"
        am = "✓" if result["arousal"]       == exp_ar   else "✗"
        tm = "✓" if result["affect_target"] == exp_tgt  else "✗"
        print(f"  {vm}{am}{tm} val=[{result['valence']}] ar=[{result['arousal']}]"
              f" tgt=[{result['affect_target']}]  '{text[:50]}'")
        print(f"      frust={result['has_frustration']} enthus={result['has_enthusiasm']}"
              f" uncert={result['has_uncertainty']} satisf={result['has_satisfaction']}"
              f" intensity={result['intensity']}")


# ── CLI entry point (Bug #2 fix) ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HSI Agent 09 — Sentiment / Affect Classifier"
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Train all three heads and save models. Omit to run inference test only."
    )
    args = parser.parse_args()

    if args.train:
        run_training()
    else:
        run_inference_test()
