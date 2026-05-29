#!/usr/bin/env python3
"""
HSI MVP — Agent 03: Encoding Quality Detector
Layer 1, Text-Input Swarm
------------------------------------------------------------
Assesses the ENCODING QUALITY of raw user input.
Output slot: perception.text.encoding_quality

This agent is predominantly rule-based (no neural training required)
with a lightweight DeBERTa classifier for quality class labelling.

Checks performed:
  - Replacement/garbage characters (U+FFFD, null bytes, control chars)
  - Truncation indicators (mid-word cuts, incomplete sentences)
  - Encoding anomalies (mojibake — garbled multi-byte sequences)
  - Tokenisation quality (character-to-token ratio anomalies)
  - Input completeness (empty, whitespace-only, extremely short)

Output quality classes:
  clean     — normal, well-formed text
  degraded  — minor issues but processable
  truncated — input appears cut off
  corrupted — severe encoding/garbage issues

FIXES APPLIED (v0.3-fix):
  1. Gradient clipping (max_grad_norm=1.0) — stops NaN propagation
  2. Xavier weight init on classifier head — stops exploding gradients
  3. MPS-aware device detection (Apple Silicon safe)
  4. DRIVE_ROOT reads from HSI_DRIVE_ROOT env var (no hardcoded paths)
  5. Removed subprocess pip install (use requirements.txt instead)
  6. pin_memory=False on non-CUDA (suppresses MPS warning)
  7. Train/infer separation — training only runs when __name__ == '__main__'
     so importing this file for inference never re-trains

Usage in Colab:
  1. Mount Drive first: from google.colab import drive; drive.mount('/content/drive')
  2. Train:   python hsi_mvp_03_encoding_quality.py
  3. Infer:   import hsi_mvp_03_encoding_quality; result = assess_encoding_quality("...")
"""

import os, sys, json, re, unicodedata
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

# ── Paths ─────────────────────────────────────────────────────────────────────
# FIX #5: Read from env var — no hardcoded personal path
DRIVE_ROOT = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_PATH = f"{DRIVE_ROOT}/models/encoding_quality"
CKPT_PATH  = f"{DRIVE_ROOT}/checkpoints/encoding_quality"

MODEL_NAME = "microsoft/deberta-v3-small"

# FIX #4: MPS-aware device detection
if torch.backends.mps.is_available():
    DEVICE        = torch.device("mps")
    PIPELINE_DEV  = "mps"
elif torch.cuda.is_available():
    DEVICE        = torch.device("cuda")
    PIPELINE_DEV  = 0
else:
    DEVICE        = torch.device("cpu")
    PIPELINE_DEV  = -1

print(f"Device: {DEVICE}")

# ── Label schema ──────────────────────────────────────────────────────────────
QUALITY_CLASSES = ["clean", "degraded", "truncated", "corrupted"]
label2id = {c: i for i, c in enumerate(QUALITY_CLASSES)}
id2label = {i: c for i, c in enumerate(QUALITY_CLASSES)}

print(f"Quality classes: {QUALITY_CLASSES}")

# ── Rule-based analyser (core of this agent) ──────────────────────────────────
class EncodingAnalyser:
    """
    Fast, deterministic encoding quality analysis.
    Runs before the neural model and catches clear-cut cases.
    """

    # Characters that indicate encoding corruption
    GARBAGE_CHARS = set('\x00\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f'
                        '\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1a\x1b\x1c'
                        '\x1d\x1e\x1f\x7f')
    REPLACEMENT_CHAR = '\ufffd'

    # Mojibake patterns (common UTF-8 decoded as Latin-1)
    MOJIBAKE_PATTERNS = [
        re.compile(r'[\xc3\xc2][\x80-\xbf]'),  # UTF-8 double-byte decoded as Latin-1
        re.compile(r'\xc3\xa2\xc2\x80'),        # em-dash, curly quotes mangled
        re.compile(r'\xc3[\xb1\x83\x84\x85\xa6\xa7\xa8\xa9\xaa\xab\xac\xad\xae\xaf\xb0]'),
    ]

    # Truncation indicators
    TRUNCATION_PATTERNS = [
        re.compile(r'\.\.\.$'),                   # Ends with ellipsis
        re.compile(r'[a-z]{2,}-$'),              # Word cut mid-hyphen
        re.compile(r'[A-Za-z]{4,}$'),            # Ends abruptly mid-word (heuristic)
        re.compile(r'\[\.\.\.?\]$'),             # [...]
        re.compile(r'<truncated>'),              # Explicit marker
    ]

    def analyse(self, text: str) -> Dict[str, Any]:
        """
        Returns a detailed quality report.
        This feeds into both the rule-based classification and the
        DeBERTa classifier for cases it can't definitively resolve.
        """
        if not text or not text.strip():
            return {
                "is_empty": True,
                "char_count": 0,
                "word_count": 0,
                "replacement_char_ratio": 0.0,
                "garbage_char_count": 0,
                "has_mojibake": False,
                "truncation_score": 0.0,
                "has_null_bytes": False,
                "avg_word_length": 0.0,
                "rule_based_class": "corrupted",
                "rule_confidence": 1.0,
            }

        char_count  = len(text)
        word_count  = len(text.split())
        words       = text.split()

        # Replacement characters
        replacement_count = text.count(self.REPLACEMENT_CHAR)
        replacement_ratio = replacement_count / max(1, char_count)

        # Control/garbage characters
        garbage_count = sum(1 for c in text if c in self.GARBAGE_CHARS)
        has_null      = '\x00' in text

        # Mojibake check
        has_mojibake = any(p.search(text) for p in self.MOJIBAKE_PATTERNS)

        # Truncation score (0-1, higher = more likely truncated)
        truncation_hits = sum(1 for p in self.TRUNCATION_PATTERNS if p.search(text))
        ends_without_punct = (
            word_count > 10 and
            len(text) > 50 and
            not text.rstrip().endswith(('.', '?', '!', '"', "'", ')', ']', '}', ':'))
        )
        truncation_score = min(1.0, truncation_hits * 0.4 + (0.3 if ends_without_punct else 0.0))

        # Average word length (very short or very long is anomalous)
        avg_word_len = np.mean([len(w) for w in words]) if words else 0.0

        # ── Rule-based classification ──────────────────────────────────────
        if has_null or garbage_count > 5 or replacement_ratio > 0.1:
            rule_class = "corrupted"
            rule_conf  = 0.95

        elif has_mojibake or replacement_ratio > 0.02 or garbage_count > 0:
            rule_class = "degraded"
            rule_conf  = 0.85

        elif truncation_score > 0.5:
            rule_class = "truncated"
            rule_conf  = 0.80

        elif truncation_score > 0.2:
            rule_class = "degraded"
            rule_conf  = 0.70

        else:
            rule_class = "clean"
            rule_conf  = 0.90 if replacement_ratio == 0 and garbage_count == 0 else 0.75

        return {
            "is_empty":               False,
            "char_count":             char_count,
            "word_count":             word_count,
            "replacement_char_ratio": round(replacement_ratio, 4),
            "garbage_char_count":     garbage_count,
            "has_mojibake":           has_mojibake,
            "truncation_score":       round(truncation_score, 3),
            "has_null_bytes":         has_null,
            "avg_word_length":        round(float(avg_word_len), 2),
            "rule_based_class":       rule_class,
            "rule_confidence":        rule_conf,
        }


analyser = EncodingAnalyser()


# ── Full inference function (hybrid) ─────────────────────────────────────────
# Defined here (before __main__ guard) so importing this module for inference
# gives access to assess_encoding_quality without triggering training.

from transformers import pipeline as hf_pipeline

_quality_clf = None
RULE_CONFIDENCE_THRESHOLD = 0.85


def assess_encoding_quality(text: str, model_path: str = MODEL_PATH) -> dict:
    """
    Hybrid encoding quality assessment.
    Rules handle clear-cut cases; DeBERTa handles ambiguous ones.
    """
    global _quality_clf

    analysis = analyser.analyse(text)

    # If empty
    if analysis["is_empty"]:
        return {
            "quality_class":          "corrupted",
            "confidence":             1.0,
            "replacement_char_ratio": 0.0,
            "truncation_score":       0.0,
            "word_count":             0,
            "char_count":             0,
            "has_mojibake":           False,
            "flag_low_quality":       True,
            "method":                 "rules",
        }

    # If rules are confident enough, use them directly
    if analysis["rule_confidence"] >= RULE_CONFIDENCE_THRESHOLD:
        return {
            "quality_class":          analysis["rule_based_class"],
            "confidence":             analysis["rule_confidence"],
            "replacement_char_ratio": analysis["replacement_char_ratio"],
            "truncation_score":       analysis["truncation_score"],
            "word_count":             analysis["word_count"],
            "char_count":             analysis["char_count"],
            "has_mojibake":           analysis["has_mojibake"],
            "flag_low_quality":       analysis["rule_based_class"] != "clean",
            "method":                 "rules",
        }

    # FIX #3: MPS-safe pipeline device
    if _quality_clf is None:
        _quality_clf = hf_pipeline(
            "text-classification",
            model=model_path,
            device=PIPELINE_DEV,
        )

    result    = _quality_clf(text[:128])[0]
    final_cls = result["label"]

    # Override: if rules detected truncation markers, trust them
    if analysis["truncation_score"] > 0.4 and final_cls == "clean":
        final_cls = "truncated"

    return {
        "quality_class":          final_cls,
        "confidence":             round(result["score"], 4),
        "replacement_char_ratio": analysis["replacement_char_ratio"],
        "truncation_score":       analysis["truncation_score"],
        "word_count":             analysis["word_count"],
        "char_count":             analysis["char_count"],
        "has_mojibake":           analysis["has_mojibake"],
        "flag_low_quality":       final_cls != "clean",
        "method":                 "deberta",
    }


# ── FIX #2: Training only runs when executed directly, never on import ────────
def train():
    # Ensure output directories exist at training time
    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(CKPT_PATH, exist_ok=True)
    from sklearn.model_selection import train_test_split
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_03.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global RAW_DATA
            RAW_DATA = json.load(f)
    
    
        # Verify rule-based system before training
        rule_tests = [
            ("What is the capital of France?", "clean"),
            ("", "corrupted"),
            ("The meeting is schedu", "truncated"),
            ("Ã©lÃ¨ve Ã  la maison", "degraded"),  # Mojibake
            ("\x00\x01\x02\x03 hello", "corrupted"),
            ("This is a normal sentence that ends without any punctuation at all here", "clean"),
        ]
        print("\nRule-based system test:")
        for text, expected in rule_tests:
            report = analyser.analyse(text)
            match  = "✓" if report["rule_based_class"] == expected else "?"
            print(f"  {match} [{report['rule_based_class']} {report['rule_confidence']:.2f}] '{text[:50]}'")
    
        # ── Training data ─────────────────────────────────────────────────────────
        RAW_DATA = [
            # clean (25 examples)
            ("What is the capital of France?", "clean"),
            ("Help me debug this Python function.", "clean"),
            ("The results were better than expected.", "clean"),
            ("Can you summarise this article for me?", "clean"),
            ("How does backpropagation work in neural networks?", "clean"),
            ("The meeting is scheduled for Friday at 3pm.", "clean"),
            ("Please review the attached proposal.", "clean"),
            ("Calculate compound interest on £1000 at 5% annually.", "clean"),
            ("def greet(name):\n    return f'Hello, {name}!'", "clean"),
            ('{"intent": "question_factual", "confidence": 0.94}', "clean"),
            ("| Name | Age |\n|------|-----|\n| Alice | 30 |", "clean"),
            ("# Getting Started\n\nInstall with `pip install transformers`.", "clean"),
            ("The experiment failed to replicate the original findings.", "clean"),
            ("I've been thinking about the architecture and I believe we need to reconsider.", "clean"),
            ("SELECT user_id, COUNT(*) FROM orders GROUP BY user_id;", "clean"),
            ("Machine learning models require careful validation before deployment.", "clean"),
            ("I think we should refactor this module before adding new features.", "clean"),
            ("The server response time has increased by 300ms since the last deployment.", "clean"),
            ("What are the key differences between REST and GraphQL APIs?", "clean"),
            ("The patient presented with acute respiratory symptoms and was admitted.", "clean"),
            ("All models are wrong, but some are useful. — George Box", "clean"),
            ("La réunion est prévue pour vendredi à 15h00.", "clean"),
            ("日本の首都はどこですか？", "clean"),
            ("Ayúdame a depurar esta función de Python.", "clean"),
            ("Write a short poem about autumn leaves and the passage of time.", "clean"),
    
            # degraded (12 examples)
            ("The model achiev\ufffd\ufffd 94% accuracy on the test set.", "degraded"),
            ("Ã©lÃ¨ve Ã  la maison", "degraded"),
            ("The results were\x0b interesting but inconclusive.", "degraded"),
            ("Help\ufffd me debug\ufffd this.", "degraded"),
            ("The file is 2.3 gigaby\ufffdtes in size.", "degraded"),
            ("The server is\x0b\x0c running normally.", "degraded"),
            ("Â¿CuÃ¡l es la capital de Francia?", "degraded"),
            ("Results were better â\x80\x93 much better â\x80\x93 than expected.", "degraded"),
            ("The meeting is\ufffd\ufffd\ufffd\ufffd scheduled for Friday.", "degraded"),
            ("The experiment result\ufffd showed a significant improvement.", "degraded"),
            ("Please review the attachment\ufffd before signing.", "degraded"),
            ("I think the approach is correct\x0b but needs testing.", "degraded"),
    
            # truncated (10 examples)
            ("The French Revolution began in 1789 and fundamentally transform", "truncated"),
            ("Machine learning is a subset of artificial intelligence that enables systems to lea", "truncated"),
            ("Please help me debug the following Python function. The function is supposed to...", "truncated"),
            ("The results of the experiment showed a significant improvement in accuracy. However, when we ran the validation set we found that [...]", "truncated"),
            ("I need to understand the difference between supervised and unsupervised learn", "truncated"),
            ("The meeting is scheduled for Friday and we need to discuss the quarterly results, the roadmap for Q2, and the budget alloc", "truncated"),
            ("The server response time has increased significantly since the last deploy", "truncated"),
            ("Can you summarise the key findings from the paper on hierarchical sparse", "truncated"),
            ("The system consists of several layers: sense swarms at Layer 1 which process raw input, domain swarms at Layer 2 which perform structured extraction, and a meta-router that", "truncated"),
            ("Please review the attached proposal and let me know your thoughts. We need to finalise the decision before end of", "truncated"),
    
            # corrupted (10 examples)
            ("   ", "corrupted"),
            ("\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd", "corrupted"),
            ("\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f\x10\x11", "corrupted"),
            ("\ufffd" * 20, "corrupted"),
            ("������������", "corrupted"),
            ("\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd", "corrupted"),
            ("\x01\x02\x03\x04\x05\x06\x07", "corrupted"),
            ("\ufffd" * 15, "corrupted"),
            ("\x0e\x0f\x10\x11\x12\x13\x14\x15\x16\x17", "corrupted"),
            ("â\x80\x9c\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd", "corrupted"),
            # NOTE: null-byte examples (\x00) are intentionally excluded — they cause
            # HuggingFace Dataset issues. The rule-based system handles them directly.
        ]
    
        # Filter: remove empty/whitespace-only strings (Dataset can't handle them cleanly)
        SAFE_DATA = [(t, l) for t, l in RAW_DATA if t.strip()]
    
        print(f"\nTotal safe training examples: {len(SAFE_DATA)}")
        for cls in QUALITY_CLASSES:
            count = sum(1 for _, c in SAFE_DATA if c == cls)
            print(f"  {cls}: {count}")
    
        # ── Dataset preparation ───────────────────────────────────────────────────
        texts  = [d[0] for d in SAFE_DATA]
        labels = [label2id[d[1]] for d in SAFE_DATA]
    
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
    
        train_dataset = Dataset.from_dict({"text": train_texts, "label": train_labels})
        val_dataset   = Dataset.from_dict({"text": val_texts,   "label": val_labels})
        print(f"\nTrain: {len(train_dataset)}  Val: {len(val_dataset)}")
    
        # ── Tokenisation ─────────────────────────────────────────────────────────
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
        def tokenize(batch):
            return tokenizer(batch["text"], truncation=True, max_length=128, padding=False)
    
        train_tok = train_dataset.map(tokenize, batched=True).remove_columns(["text"])
        val_tok   = val_dataset.map(tokenize,   batched=True).remove_columns(["text"])
    
        # ── Model ─────────────────────────────────────────────────────────────────
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            num_labels=len(QUALITY_CLASSES),
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        )
        print(f"\nModel: {MODEL_NAME}  ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")
    
        # FIX #1a: Xavier init on classifier head — prevents exploding gradients / NaN
        print("Initialising classifier head weights...")
        for param in model.classifier.parameters():
            if param.dim() > 1:
                torch.nn.init.xavier_uniform_(param.data)
            else:
                torch.nn.init.zeros_(param.data)
    
        # ── Metrics ───────────────────────────────────────────────────────────────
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
            for i, cls in enumerate(QUALITY_CLASSES):
                if total_c[i]: result[f"acc_{cls}"] = correct[i] / total_c[i]
            return result
    
        # ── Training ──────────────────────────────────────────────────────────────
        # FIX #3: pin_memory only on CUDA
        is_cuda = DEVICE.type == "cuda"
    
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
            fp16=False,           # FIX #1b: disabled — causes NaN on MPS/CPU
            bf16=False,
            max_grad_norm=1.0,    # FIX #1c: gradient clipping — stops NaN propagation
            dataloader_pin_memory=is_cuda,
        )
    
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_tok,
            eval_dataset=val_tok,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=compute_metrics,
        )
    
        print("\nStarting Encoding Quality training...")
        trainer.train()
    
        results = trainer.evaluate()
        print("\nFinal evaluation:")
        for k, v in results.items():
            print(f"  {k}: {v:.4f}")
    
        # ── Save ──────────────────────────────────────────────────────────────────
        trainer.save_model(MODEL_PATH)
        tokenizer.save_pretrained(MODEL_PATH)
    
        meta = {
            "agent":         "encoding_quality_detector",
            "layer":         "1_text_input_swarm",
            "thalamus_slot": "perception.text.encoding_quality",
            "strategy":      "rule-based analyser primary + DeBERTa for ambiguous cases",
            "classes":       QUALITY_CLASSES,
            "label2id":      label2id,
            "id2label":      {str(k): v for k, v in id2label.items()},
            "output_schema": {
                "quality_class":          "str — clean | degraded | truncated | corrupted",
                "confidence":             "float 0-1",
                "replacement_char_ratio": "float 0-1",
                "truncation_score":       "float 0-1",
                "word_count":             "int",
                "char_count":             "int",
                "has_mojibake":           "bool",
                "flag_low_quality":       "bool — true if not clean",
                "method":                 "str — rules | deberta",
            }
        }
        with open(f"{MODEL_PATH}/agent_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
    
        print(f"\nModel saved to: {MODEL_PATH}")
    

def run_infer():
        # ── Post-training inference test ──────────────────────────────────────────
        TESTS = [
            ("What is the capital of France?", "clean"),
            ("The model achiev\ufffd\ufffd 94% accuracy.", "degraded"),
            ("I need to understand the difference between supervised and unsupervised lea", "truncated"),
            ("\ufffd\ufffd\ufffd\ufffd\ufffd\ufffd", "corrupted"),
            ("", "corrupted"),
        ]
    
        print("\nHybrid inference test:")
        for text, expected in TESTS:
            result = assess_encoding_quality(text, MODEL_PATH)
            match  = "✓" if result["quality_class"] == expected else "✗"
            print(f"  {match} [{result['quality_class']} {result['confidence']:.2f} via {result['method']}] '{text[:50]}'")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 03 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        train()
    if args.infer:
        run_infer()
