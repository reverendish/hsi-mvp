#!/usr/bin/env python3
"""
HSI MVP — Agent 07: Pragmatics / Intent Classifier
Layer 2, Language Domain
------------------------------------------------------------
Classifies the PRAGMATIC INTENT of text: what the user actually wants.
Output slot: language.intent

This is the third Layer 2 Language Domain subagent.
Intent classification goes deeper than syntax: a declarative sentence
("I'm not sure this works") may be a disguised request for debugging help.
This agent detects that pragmatic layer.

Outputs:
  intent_class:          str   — see INTENT_CLASSES below
  intent_confidence:     float
  directness:            str   — direct | indirect | ambiguous
  directness_confidence: float
  is_task_bearing:       bool  — does this require a concrete action?
  is_social:             bool  — phatic / greeting / acknowledgement
  has_constraint:        bool  — user specified a hard constraint
  urgency_flag:          bool  — time-sensitive language detected
  anomaly_flag:          bool  — intent cannot be reliably determined

Intent classes:
  question_factual     — asking for a fact or definition
  question_clarify     — asking for elaboration of something already said
  question_opinion     — asking for assessment or recommendation
  task_generate        — generate new content (write, create, build)
  task_transform       — modify existing content (translate, summarise, fix)
  task_analyse         — analyse or evaluate content (review, compare, explain)
  task_execute         — run or deploy something (run tests, deploy, train)
  inform_context       — user providing background or context
  inform_result        — user reporting an outcome or status
  social               — greeting, thanks, acknowledgement
  other                — none of the above

Directness classes:
  direct    — intent is explicit in the surface form
  indirect  — intent must be inferred (e.g. complaint = implicit fix request)
  ambiguous — cannot be determined without more context

Usage:
  Training:  python hsi_mvp_07_pragmatics_intent.py --train
  Inference: import and call classify_intent(text)

  In Colab:
    1. Mount Drive: from google.colab import drive; drive.mount('/content/drive')
    2. Train:  %run hsi_mvp_07_pragmatics_intent.py --train
    3. Infer:  from hsi_mvp_07_pragmatics_intent import classify_intent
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

DEVICE   = get_device()
# hf_pipeline wants int (-1=CPU, 0=first GPU) or a torch.device for MPS
HF_DEVICE = -1 if DEVICE.type == "cpu" else (0 if DEVICE.type == "cuda" else DEVICE)
USE_CUDA  = DEVICE.type == "cuda"

print(f"Device: {DEVICE}")

# ── Paths (Bug #5 fix: env var with fallback) ─────────────────────────────────
DRIVE_ROOT   = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_INTENT = os.path.join(DRIVE_ROOT, "models", "pragmatics_intent")
MODEL_DIRECT = os.path.join(DRIVE_ROOT, "models", "pragmatics_directness")
CKPT_INTENT  = os.path.join(DRIVE_ROOT, "checkpoints", "pragmatics_intent")
CKPT_DIRECT  = os.path.join(DRIVE_ROOT, "checkpoints", "pragmatics_directness")
META_PATH    = os.path.join(DRIVE_ROOT, "models", "pragmatics_intent_agent")

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Label schemas ─────────────────────────────────────────────────────────────
INTENT_CLASSES = [
    "question_factual", "question_clarify", "question_opinion",
    "task_generate", "task_transform", "task_analyse", "task_execute",
    "inform_context", "inform_result", "social", "other",
]
DIRECT_CLASSES = ["direct", "indirect", "ambiguous"]

intent_label2id = {c: i for i, c in enumerate(INTENT_CLASSES)}
intent_id2label = {i: c for i, c in enumerate(INTENT_CLASSES)}
direct_label2id = {c: i for i, c in enumerate(DIRECT_CLASSES)}
direct_id2label = {i: c for i, c in enumerate(DIRECT_CLASSES)}


# ── Rule-based feature extractor ─────────────────────────────────────────────
class PragmaticFeatureExtractor:
    """Extracts boolean pragmatic features using lightweight rules."""

    URGENCY_WORDS    = re.compile(
        r'\b(urgent|asap|immediately|right now|today|deadline|critical|emergency|quickly|hurry)\b',
        re.IGNORECASE)
    CONSTRAINT_WORDS = re.compile(
        r'\b(must|only|never|always|exactly|at most|at least|no more than|required|mandatory|'
        r'without|do not|don\'t|avoid|ensure|guarantee)\b',
        re.IGNORECASE)
    SOCIAL_PATTERNS  = re.compile(
        r'^(hi|hello|hey|thanks|thank you|cheers|great|good morning|good evening|bye|goodbye|'
        r'ok|okay|sure|got it|sounds good|perfect|awesome)',
        re.IGNORECASE)
    TASK_PATTERNS    = re.compile(
        r'\b(help|write|create|build|generate|fix|debug|summarise|summarize|translate|review|'
        r'analyse|analyze|compare|explain|show|list|calculate|deploy|run|train|convert|find)\b',
        re.IGNORECASE)

    def extract(self, text: str) -> Dict[str, Any]:
        text_stripped = text.strip()
        word_count    = len(text_stripped.split())

        is_social    = bool(self.SOCIAL_PATTERNS.match(text_stripped)) and word_count <= 6
        is_task      = bool(self.TASK_PATTERNS.search(text_stripped))

        is_task_bearing = is_task and not is_social

        anomaly = word_count < 1 or (word_count > 80 and not re.search(r'[.!?]', text_stripped))

        return {
            "is_task_bearing": is_task_bearing,
            "is_social":       is_social,
            "has_constraint":  bool(self.CONSTRAINT_WORDS.search(text_stripped)),
            "urgency_flag":    bool(self.URGENCY_WORDS.search(text_stripped)),
            "anomaly_flag":    anomaly,
        }


extractor = PragmaticFeatureExtractor()


# ── Training data ─────────────────────────────────────────────────────────────
# Format: (text, intent_class, directness)

INTENT_DATA = [
    # ── question_factual / direct ──
    ("What is the capital of France?",                          "question_factual", "direct"),
    ("Who invented the transformer architecture?",              "question_factual", "direct"),
    ("What does DNA stand for?",                                "question_factual", "direct"),
    ("How many planets are in the solar system?",               "question_factual", "direct"),
    ("What is the boiling point of water?",                     "question_factual", "direct"),
    ("What year was Python first released?",                    "question_factual", "direct"),
    ("What is the total parameter count in the HSI MVP?",       "question_factual", "direct"),
    ("How many layers does the HSI architecture have?",         "question_factual", "direct"),
    ("What is the learning rate used in the training script?",  "question_factual", "direct"),
    ("What model is used as the PFC in the MVP?",               "question_factual", "direct"),
    ("Where are the model checkpoints saved?",                  "question_factual", "direct"),
    ("What is DeBERTa-v3-small's parameter count?",            "question_factual", "direct"),
    ("What is backpropagation?",                                "question_factual", "direct"),
    ("How does gradient descent work?",                         "question_factual", "direct"),
    ("What is the difference between precision and recall?",    "question_factual", "direct"),

    # ── question_factual / indirect ──
    ("I'm wondering about the capital of France.",              "question_factual", "indirect"),
    ("Not sure how many planets there are.",                    "question_factual", "indirect"),
    ("I don't remember what DNA stands for.",                   "question_factual", "indirect"),

    # ── question_clarify / direct ──
    ("Can you explain what you meant by 'sparse coding'?",         "question_clarify", "direct"),
    ("What do you mean by 'anomaly_flag' in the output schema?",   "question_clarify", "direct"),
    ("Could you clarify the difference between Layer 1 and Layer 2?", "question_clarify", "direct"),
    ("What exactly is a thalamus slot?",                           "question_clarify", "direct"),
    ("Can you be more specific about what 'relation_type' captures?", "question_clarify", "direct"),
    ("What did you mean when you said the PFC never sees raw tokens?", "question_clarify", "direct"),
    ("I'm confused — what is the difference between a router and a swarm?", "question_clarify", "direct"),
    ("Could you elaborate on how the meta-router handles multi-domain queries?", "question_clarify", "direct"),

    # ── question_opinion / direct ──
    ("Which is better for this task: DeBERTa or BERT?",            "question_opinion", "direct"),
    ("Should I use LoRA or full fine-tuning for Phi-4-mini?",       "question_opinion", "direct"),
    ("Do you think 25 training examples per class is enough?",      "question_opinion", "direct"),
    ("Is it worth upgrading to Colab Pro for this training job?",   "question_opinion", "direct"),
    ("What approach would you recommend for the meta-router?",      "question_opinion", "direct"),
    ("Should I add more training data or tune hyperparameters first?", "question_opinion", "direct"),
    ("Which tokeniser should I use for multilingual inputs?",       "question_opinion", "direct"),
    ("Is PyTorch or JAX better for this project?",                  "question_opinion", "direct"),

    # ── task_generate / direct ──
    ("Write a Python function that computes the Fibonacci sequence.", "task_generate", "direct"),
    ("Generate 20 training examples for the 'code' label class.",    "task_generate", "direct"),
    ("Write a summary of the HSI architecture for a non-technical audience.", "task_generate", "direct"),
    ("Create a README for this project.",                            "task_generate", "direct"),
    ("Generate a test suite for the format detector agent.",         "task_generate", "direct"),
    ("Write a poem about neural networks.",                          "task_generate", "direct"),
    ("Build a simple inference script for the syntax parser.",       "task_generate", "direct"),
    ("Create a new thalamus schema for the vision swarm.",           "task_generate", "direct"),
    ("Generate a JSON config file for the training pipeline.",       "task_generate", "direct"),
    ("Write a blog post explaining sparse coding in plain English.",  "task_generate", "direct"),
    ("Write an email declining the job offer politely.",             "task_generate", "direct"),
    ("Generate 10 adversarial examples for the sentiment classifier.", "task_generate", "direct"),
    ("Build a Colab notebook that trains agents 01 through 05 in sequence.", "task_generate", "direct"),
    ("Create a confusion matrix plot for the format detector results.", "task_generate", "direct"),
    ("Write unit tests for the SyntaxFeatureExtractor class.",       "task_generate", "direct"),

    # ── task_generate / indirect ──
    ("I need something to test the format detector with.",           "task_generate", "indirect"),
    ("The README is missing.",                                       "task_generate", "indirect"),
    ("There are no training examples for the 'other' class yet.",    "task_generate", "indirect"),

    # ── task_transform / direct ──
    ("Translate this paragraph into French.",                        "task_transform", "direct"),
    ("Summarise this article in three bullet points.",               "task_transform", "direct"),
    ("Fix the bug in the detect_format function.",                   "task_transform", "direct"),
    ("Refactor this training loop to use a helper function.",        "task_transform", "direct"),
    ("Convert this JSON output to a Python dictionary.",             "task_transform", "direct"),
    ("Rewrite this explanation for a beginner audience.",            "task_transform", "direct"),
    ("Compress this thalamus schema to reduce token count.",         "task_transform", "direct"),
    ("Translate the following JSON into YAML format.",               "task_transform", "direct"),
    ("Simplify this function without changing its behaviour.",       "task_transform", "direct"),
    ("Update the training data to include 10 more examples per class.", "task_transform", "direct"),
    ("Rename all variables in this script to follow PEP 8.",        "task_transform", "direct"),
    ("Convert this training script from TensorFlow to PyTorch.",    "task_transform", "direct"),

    # ── task_transform / indirect ──
    ("This explanation is a bit too technical for my audience.",     "task_transform", "indirect"),
    ("The function is hard to read.",                                "task_transform", "indirect"),
    ("I think this JSON could be more compact.",                     "task_transform", "indirect"),

    # ── task_analyse / direct ──
    ("Review my code and tell me if the logic is correct.",          "task_analyse", "direct"),
    ("Compare the performance of DeBERTa and DistilBERT on this task.", "task_analyse", "direct"),
    ("Explain how the attention mechanism works in a transformer.",  "task_analyse", "direct"),
    ("Analyse the confusion matrix and identify weak label classes.", "task_analyse", "direct"),
    ("What are the trade-offs between batch norm and layer norm?",   "task_analyse", "direct"),
    ("Evaluate whether 7 epochs of training is sufficient.",        "task_analyse", "direct"),
    ("Look at the validation curve and tell me if the model is overfitting.", "task_analyse", "direct"),
    ("Explain why the loss increased after epoch 4.",               "task_analyse", "direct"),
    ("Is this architecture suitable for real-time inference?",      "task_analyse", "direct"),
    ("Review this schema and flag any missing fields.",             "task_analyse", "direct"),

    # ── task_execute / direct ──
    ("Run the evaluation script on the test set.",                   "task_execute", "direct"),
    ("Deploy the syntax parser model to the inference endpoint.",    "task_execute", "direct"),
    ("Train agent 06 now.",                                          "task_execute", "direct"),
    ("Run all tests in the test suite.",                             "task_execute", "direct"),
    ("Mount the Google Drive and start the training pipeline.",      "task_execute", "direct"),
    ("Save the current checkpoint to Drive.",                        "task_execute", "direct"),
    ("Clear the CUDA cache.",                                        "task_execute", "direct"),
    ("Download the DeBERTa-v3-small weights from Hugging Face.",    "task_execute", "direct"),

    # ── inform_context / direct ──
    ("I'm working on a hierarchical multi-agent AI system.",         "inform_context", "direct"),
    ("The training is running on a free Colab T4 GPU.",             "inform_context", "direct"),
    ("My dataset has 120 examples across five label classes.",       "inform_context", "direct"),
    ("I've already trained agents 01 through 05 successfully.",     "inform_context", "direct"),
    ("The Colab session keeps disconnecting after about 4 hours.",   "inform_context", "direct"),
    ("I'm targeting an RTX 3060 for local inference.",              "inform_context", "direct"),
    ("The model is based on DeBERTa-v3-small for all classifiers.", "inform_context", "direct"),
    ("I'm trying to keep the total MVP under 1.5B parameters.",     "inform_context", "direct"),
    ("The project uses PyTorch and the Hugging Face Transformers library.", "inform_context", "direct"),
    ("All checkpoints are saved to the models directory on Drive.", "inform_context", "direct"),

    # ── inform_result / direct ──
    ("The format detector achieved 96% accuracy on the test set.",   "inform_result", "direct"),
    ("Training completed in 45 minutes on the free tier.",           "inform_result", "direct"),
    ("The model is overfitting — validation loss went up after epoch 3.", "inform_result", "direct"),
    ("All five agents have been trained and saved to Drive.",        "inform_result", "direct"),
    ("The inference test passed for all 5 test cases.",             "inform_result", "direct"),
    ("The Colab session disconnected before the final checkpoint was saved.", "inform_result", "direct"),
    ("The syntax parser is working well on the test examples.",     "inform_result", "direct"),
    ("I ran the router test and all 4 routes were correct.",        "inform_result", "direct"),

    # ── social / direct ──
    ("Hi there!",                                                    "social", "direct"),
    ("Hello.",                                                       "social", "direct"),
    ("Thanks!",                                                      "social", "direct"),
    ("Thank you, that was really helpful.",                          "social", "direct"),
    ("Great, got it.",                                               "social", "direct"),
    ("Cheers.",                                                      "social", "direct"),
    ("Perfect, that's exactly what I needed.",                       "social", "direct"),
    ("OK.",                                                          "social", "direct"),
    ("Sounds good.",                                                 "social", "direct"),
    ("Awesome, thanks!",                                             "social", "direct"),

    # ── other / ambiguous ──
    ("...",                                                          "other", "ambiguous"),
    ("Hmm.",                                                         "other", "ambiguous"),
    ("Maybe.",                                                       "other", "ambiguous"),
    ("I don't know.",                                                "other", "ambiguous"),
    ("It depends.",                                                  "other", "ambiguous"),
    ("Not sure what I want yet.",                                    "other", "ambiguous"),
    ("Let me think about this.",                                     "other", "ambiguous"),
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
        fp16=False,           # Bug #1 fix: disabled — unsafe on MPS/CPU
        bf16=False,           # Bug #1 fix: disabled — unsafe on MPS/CPU
        max_grad_norm=1.0,    # Bug #1 fix: clip gradients to prevent NaN
    )

    for path in [model_path, ckpt_path]:
        os.makedirs(path, exist_ok=True)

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
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_07.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global INTENT_DATA
            INTENT_DATA = json.load(f)

    print(f"\nTotal training examples: {len(INTENT_DATA)}")
    for cls in INTENT_CLASSES:
        count = sum(1 for _, i, _ in INTENT_DATA if i == cls)
        print(f"  intent/{cls}: {count}")
    for cls in DIRECT_CLASSES:
        count = sum(1 for _, _, d in INTENT_DATA if d == cls)
        print(f"  direct/{cls}: {count}")

    # Train intent head
    print("\n" + "="*60)
    print("TRAINING HEAD 1: intent_class classifier")
    print("="*60)

    intent_texts  = [d[0] for d in INTENT_DATA]
    intent_labels = [intent_label2id[d[1]] for d in INTENT_DATA]

    train_head(intent_texts, intent_labels, intent_label2id, intent_id2label,
               INTENT_CLASSES, MODEL_INTENT, CKPT_INTENT, epochs=8)

    # Train directness head
    print("\n" + "="*60)
    print("TRAINING HEAD 2: directness classifier")
    print("="*60)

    direct_texts  = [d[0] for d in INTENT_DATA]
    direct_labels = [direct_label2id[d[2]] for d in INTENT_DATA]

    train_head(direct_texts, direct_labels, direct_label2id, direct_id2label,
               DIRECT_CLASSES, MODEL_DIRECT, CKPT_DIRECT, epochs=7)

    # Save meta
    os.makedirs(META_PATH, exist_ok=True)
    meta = {
        "agent":          "pragmatics_intent",
        "layer":          "2_language_domain",
        "thalamus_slot":  "language.intent",
        "model_intent":   MODEL_INTENT,
        "model_direct":   MODEL_DIRECT,
        "intent_classes": INTENT_CLASSES,
        "direct_classes": DIRECT_CLASSES,
        "boolean_flags":  "rule-based (PragmaticFeatureExtractor)",
        "output_schema": {
            "intent_class":            "str — see INTENT_CLASSES",
            "intent_confidence":       "float 0-1",
            "directness":              "str — direct | indirect | ambiguous",
            "directness_confidence":   "float 0-1",
            "is_task_bearing":         "bool",
            "is_social":               "bool",
            "has_constraint":          "bool",
            "urgency_flag":            "bool",
            "anomaly_flag":            "bool",
        }
    }
    with open(os.path.join(META_PATH, "agent_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nMeta saved to: {META_PATH}")


# ── Lazy-loaded classifier handles ───────────────────────────────────────────
_intent_clf = None
_direct_clf = None


# ── Inference function ────────────────────────────────────────────────────────
def classify_intent(text: str,
                    intent_model_path: str = MODEL_INTENT,
                    direct_model_path: str = MODEL_DIRECT) -> dict:
    """
    Classify pragmatic intent and directness.
    Returns the language.intent thalamus slot.

    On failure the slot is still returned with anomaly_flag=True and an
    'error' key so the thalamus receives a flagged value rather than
    a silent hardcoded default (Bug #11 fix).
    """
    global _intent_clf, _direct_clf

    try:
        if _intent_clf is None:
            _intent_clf = hf_pipeline(
                "text-classification",
                model=intent_model_path,
                device=HF_DEVICE,
            )
        if _direct_clf is None:
            _direct_clf = hf_pipeline(
                "text-classification",
                model=direct_model_path,
                device=HF_DEVICE,
            )

        intent_result = _intent_clf(text[:128])[0]
        direct_result = _direct_clf(text[:128])[0]
        features      = extractor.extract(text)

        return {
            "intent_class":          intent_result["label"],
            "intent_confidence":     round(intent_result["score"], 4),
            "directness":            direct_result["label"],
            "directness_confidence": round(direct_result["score"], 4),
            "is_task_bearing":       features["is_task_bearing"],
            "is_social":             features["is_social"],
            "has_constraint":        features["has_constraint"],
            "urgency_flag":          features["urgency_flag"],
            "anomaly_flag":          features["anomaly_flag"],
        }

    except Exception as exc:
        # Bug #11 fix: surface failures explicitly rather than returning silent defaults
        features = extractor.extract(text)
        return {
            "intent_class":          "other",
            "intent_confidence":     0.0,
            "directness":            "ambiguous",
            "directness_confidence": 0.0,
            "is_task_bearing":       features["is_task_bearing"],
            "is_social":             features["is_social"],
            "has_constraint":        features["has_constraint"],
            "urgency_flag":          features["urgency_flag"],
            "anomaly_flag":          True,
            "error":                 str(exc),
        }


# ── Quick inference test ──────────────────────────────────────────────────────
def run_inference_test():
    TEST_CASES = [
        ("What is the capital of France?",                  "question_factual",  "direct"),
        ("Write a Python function to sort a list.",         "task_generate",     "direct"),
        ("The training is running on a free Colab T4.",     "inform_context",    "direct"),
        ("The README is missing.",                          "task_generate",     "indirect"),
        ("Thanks!",                                         "social",            "direct"),
        ("Fix the bug in line 42.",                         "task_transform",    "direct"),
        ("Should I use LoRA or full fine-tuning?",          "question_opinion",  "direct"),
        ("Run the evaluation script.",                      "task_execute",      "direct"),
        ("The model achieved 96% accuracy.",                "inform_result",     "direct"),
        ("Can you explain what sparse coding means?",       "question_clarify",  "direct"),
    ]

    print("\nPragmatics / Intent inference test:")
    for text, exp_intent, exp_direct in TEST_CASES:
        result = classify_intent(text, MODEL_INTENT, MODEL_DIRECT)

        # Bug #11 fix: surface any inference errors prominently
        if "error" in result:
            print(f"  !! ERROR for '{text[:55]}': {result['error']}")
            continue

        im = "✓" if result["intent_class"] == exp_intent else "✗"
        dm = "✓" if result["directness"]   == exp_direct else "✗"
        print(f"  {im}{dm} intent=[{result['intent_class']}] direct=[{result['directness']}]"
              f"  '{text[:55]}'")
        print(f"      task={result['is_task_bearing']} social={result['is_social']}"
              f" constraint={result['has_constraint']} urgent={result['urgency_flag']}")


# ── CLI entry point (Bug #2 fix) ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HSI Agent 07 — Pragmatics / Intent Classifier")
    parser.add_argument("--train", action="store_true",
                        help="Train both heads and save models. Omit to run inference test only.")
    args = parser.parse_args()

    if args.train:
        run_training()
    else:
        run_inference_test()
