#!/usr/bin/env python3
"""
HSI MVP — Agent 06: Semantic Role Labeller
Layer 2, Language Domain
------------------------------------------------------------
Identifies SEMANTIC ROLES in text: who did what to whom.
Output slot: language.semantics

This is the second Layer 2 Language Domain subagent.
It receives structured context from Layer 1 but is trained on
raw text. Produces a structured predicate-argument frame.

Outputs:
  agent_present:      bool   — explicit agent (subject doing action) found
  patient_present:    bool   — explicit patient (object of action) found
  action_class:       str    — request | inform | query | create | transform | evaluate | none
  action_confidence:  float
  relation_type:      str    — causal | temporal | conditional | adversative | elaboration | none
  relation_confidence:float
  predicate_count:    int    — number of distinct predicates detected
  passive_voice:      bool   — passive construction detected
  anomaly_flag:       bool   — structural semantic anomaly

Architecture: Two neural heads (action_class, relation_type) + fast
rule-based extraction for booleans. Same multi-head pattern as Agent 05.

Usage:
  Training:  python hsi_mvp_06_semantic_role_labeller.py --train
  Inference: import and call label_semantic_roles(text)

  In Colab:
    1. Mount Drive: from google.colab import drive; drive.mount('/content/drive')
    2. Train:  %run hsi_mvp_06_semantic_role_labeller.py --train
    3. Infer:  from hsi_mvp_06_semantic_role_labeller import label_semantic_roles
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
# hf_pipeline wants int (-1=CPU, 0=first GPU) or a torch.device for MPS
HF_DEVICE = -1 if DEVICE.type == "cpu" else (0 if DEVICE.type == "cuda" else DEVICE)
USE_CUDA   = DEVICE.type == "cuda"

# ── Paths (Bug #5 fix: env var with fallback) ─────────────────────────────────
DRIVE_ROOT     = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_ACTION   = os.path.join(DRIVE_ROOT, "models", "semantic_rl_action")
MODEL_RELATION = os.path.join(DRIVE_ROOT, "models", "semantic_rl_relation")
CKPT_ACTION    = os.path.join(DRIVE_ROOT, "checkpoints", "semantic_rl_action")
CKPT_RELATION  = os.path.join(DRIVE_ROOT, "checkpoints", "semantic_rl_relation")
META_PATH      = os.path.join(DRIVE_ROOT, "models", "semantic_role_labeller")

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Label schemas ─────────────────────────────────────────────────────────────
ACTION_CLASSES   = ["request", "inform", "query", "create", "transform", "evaluate", "none"]
RELATION_TYPES   = ["causal", "temporal", "conditional", "adversative", "elaboration", "none"]

action_label2id   = {c: i for i, c in enumerate(ACTION_CLASSES)}
action_id2label   = {i: c for i, c in enumerate(ACTION_CLASSES)}
relation_label2id = {c: i for i, c in enumerate(RELATION_TYPES)}
relation_id2label = {i: c for i, c in enumerate(RELATION_TYPES)}


# ── Rule-based feature extractor ─────────────────────────────────────────────
class SemanticFeatureExtractor:
    """
    Extracts boolean semantic role features using lightweight rules.
    Complements the neural action / relation classifiers.
    """
    AGENT_MARKERS    = re.compile(
        r'\b(I|we|you|he|she|they|the user|the system|the model|the team|it)\b',
        re.IGNORECASE)
    PATIENT_MARKERS  = re.compile(
        r'\b(me|us|you|him|her|them|it|this|that|the file|the result|the output|the code)\b',
        re.IGNORECASE)
    PASSIVE_MARKERS  = re.compile(
        r'\b(is|are|was|were|be|been|being)\s+\w+ed\b', re.IGNORECASE)
    CAUSAL_MARKERS   = re.compile(
        r'\b(because|since|therefore|thus|hence|as a result|due to|caused by|so)\b',
        re.IGNORECASE)
    TEMPORAL_MARKERS = re.compile(
        r'\b(before|after|when|while|then|next|first|finally|previously|subsequently|during)\b',
        re.IGNORECASE)
    COND_MARKERS     = re.compile(
        r'\b(if|unless|provided|given that|as long as|in case|assuming|when)\b',
        re.IGNORECASE)
    ADVERSATIVE      = re.compile(
        r'\b(but|however|although|despite|yet|whereas|even though|on the other hand|nevertheless)\b',
        re.IGNORECASE)
    # Predicate heuristic: main verbs
    PREDICATE_VERBS  = re.compile(
        r'\b(is|are|was|were|has|have|had|do|does|did|will|would|could|should|can|may|might|'
        r'help|write|calculate|explain|summarise|debug|review|generate|train|run|save|load|'
        r'create|build|fix|find|show|list|define|compare|translate|convert|analyse|deploy)\b',
        re.IGNORECASE)

    def extract(self, text: str) -> Dict[str, Any]:
        pred_count = len(set(m.group().lower() for m in self.PREDICATE_VERBS.finditer(text)))

        # Anomaly: text has semantic content but no detectable predicate
        word_count = len(text.split())
        anomaly = (word_count > 4 and pred_count == 0) or word_count < 2

        return {
            "agent_present":   bool(self.AGENT_MARKERS.search(text)),
            "patient_present": bool(self.PATIENT_MARKERS.search(text)),
            "passive_voice":   bool(self.PASSIVE_MARKERS.search(text)),
            "predicate_count": min(pred_count, 8),   # cap to avoid outliers
            "anomaly_flag":    anomaly,
        }


extractor = SemanticFeatureExtractor()


# ── Training data ─────────────────────────────────────────────────────────────
# Format: (text, action_class, relation_type)

SRL_DATA = [
    # ── request / none ──
    ("Help me debug this Python function.", "request", "none"),
    ("Summarise the attached document.", "request", "none"),
    ("Write a poem about autumn.", "request", "none"),
    ("Please review my code.", "request", "none"),
    ("Generate a function to sort a list.", "request", "none"),
    ("Fix the bug in line 42.", "request", "none"),
    ("Translate this paragraph into French.", "request", "none"),
    ("Show me the training results.", "request", "none"),
    ("Calculate the compound interest over 10 years.", "request", "none"),
    ("List the main advantages of sparse coding.", "request", "none"),
    ("Explain the attention mechanism in transformers.", "request", "none"),
    ("Compare REST and GraphQL.", "request", "none"),
    ("Create a new model checkpoint.", "request", "none"),
    ("Define the term 'entropy' in information theory.", "request", "none"),
    ("Run the evaluation pipeline.", "request", "none"),
    ("Find the memory leak in this codebase.", "request", "none"),
    ("Convert this JSON to a Python dictionary.", "request", "none"),
    ("Plot the training loss over epochs.", "request", "none"),
    ("Deploy the model to the staging environment.", "request", "none"),
    ("Analyse the sentiment of these reviews.", "request", "none"),

    # ── request / conditional ──
    ("Summarise this article if it is longer than 500 words.", "request", "conditional"),
    ("Help me refactor this code only if it won't break existing tests.", "request", "conditional"),
    ("Generate a response assuming the user is a beginner.", "request", "conditional"),
    ("Translate this if the source language is French.", "request", "conditional"),
    ("Run the model unless the GPU is out of memory.", "request", "conditional"),
    ("Deploy only when all tests pass.", "request", "conditional"),

    # ── request / temporal ──
    ("First load the data, then preprocess it, and finally train the model.", "request", "temporal"),
    ("Mount Drive before running the training script.", "request", "temporal"),
    ("Save a checkpoint after each epoch.", "request", "temporal"),
    ("Initialise the tokeniser before passing inputs to the model.", "request", "temporal"),

    # ── inform / none ──
    ("The model achieved 94% accuracy on the validation set.", "inform", "none"),
    ("Machine learning is a subset of artificial intelligence.", "inform", "none"),
    ("Python was created by Guido van Rossum.", "inform", "none"),
    ("The server is located in Frankfurt.", "inform", "none"),
    ("The deadline is Friday.", "inform", "none"),
    ("The API returns structured JSON responses.", "inform", "none"),
    ("The total parameter count is approximately 7.8 billion.", "inform", "none"),
    ("DeBERTa-v3-small has 44 million parameters.", "inform", "none"),
    ("The thalamus is not a model — it is an engineered data structure.", "inform", "none"),
    ("Layer 1 subagents operate on raw input data.", "inform", "none"),
    ("The training took approximately two hours on a free Colab T4.", "inform", "none"),
    ("The PFC never sees raw tokens — only structured thalamus slots.", "inform", "none"),
    ("Gradient descent minimises the loss function iteratively.", "inform", "none"),
    ("The results are saved to Google Drive every 30 minutes.", "inform", "none"),
    ("The current version of the architecture is v0.3.", "inform", "none"),

    # ── inform / causal ──
    ("The model overfitted because the training dataset was too small.", "inform", "causal"),
    ("The server crashed due to a memory leak in the event handler.", "inform", "causal"),
    ("Accuracy dropped because the data distribution shifted after deployment.", "inform", "causal"),
    ("We added regularisation since the model was overfitting severely.", "inform", "causal"),
    ("The pipeline failed as a result of a schema change in the database.", "inform", "causal"),
    ("The response time increased because the cache was invalidated.", "inform", "causal"),
    ("The experiment was abandoned because the results could not be replicated.", "inform", "causal"),
    ("Training is faster on Colab because the T4 has tensor cores.", "inform", "causal"),

    # ── inform / adversative ──
    ("The model trained well, but it failed to generalise to new domains.", "inform", "adversative"),
    ("Results were promising, however the sample size was insufficient.", "inform", "adversative"),
    ("The architecture is modular, yet coordination between layers is complex.", "inform", "adversative"),
    ("The baseline performed adequately, but the HSI approach was significantly faster.", "inform", "adversative"),
    ("We expected linear scaling, whereas the results showed exponential growth.", "inform", "adversative"),
    ("The approach is novel, despite being inspired by known neuroscience.", "inform", "adversative"),

    # ── inform / temporal ──
    ("First, the sense swarms process raw input, then the domain swarms extract structure.", "inform", "temporal"),
    ("The thalamus organises outputs after all domain routers have written.", "inform", "temporal"),
    ("Layer 1 training must complete before Layer 2 training can begin.", "inform", "temporal"),
    ("The checkpoint was saved before the session disconnected.", "inform", "temporal"),
    ("After training, the model is evaluated on the held-out test set.", "inform", "temporal"),

    # ── query / none ──
    ("What is the capital of France?", "query", "none"),
    ("How does backpropagation work?", "query", "none"),
    ("Who invented the transformer architecture?", "query", "none"),
    ("What is the difference between precision and recall?", "query", "none"),
    ("How many layers does the HSI architecture have?", "query", "none"),
    ("What does the thalamus slot 'language.intent' contain?", "query", "none"),
    ("Which model is used as the PFC in the MVP?", "query", "none"),
    ("What is the total parameter count for the full v1.0 stack?", "query", "none"),
    ("How long does fine-tuning take on a Colab T4?", "query", "none"),
    ("What is the learning rate used in training?", "query", "none"),
    ("Can you show me the output schema?", "query", "none"),
    ("Is DeBERTa-v3-small available on Hugging Face?", "query", "none"),
    ("What activation function does DeBERTa use?", "query", "none"),
    ("Where are the model checkpoints saved?", "query", "none"),
    ("What is the batch size during training?", "query", "none"),

    # ── query / conditional ──
    ("What happens if the confidence score falls below 0.65?", "query", "conditional"),
    ("How does the router behave when it receives a multi-domain query?", "query", "conditional"),
    ("What should I do if the Colab session disconnects mid-training?", "query", "conditional"),
    ("What is the fallback behaviour when the neural router is uncertain?", "query", "conditional"),

    # ── create / none ──
    ("Writing the output to the models directory.", "create", "none"),
    ("Generating 25 training examples for each label class.", "create", "none"),
    ("Saving the model checkpoint to disk.", "create", "none"),
    ("Building the thalamus slot dictionary.", "create", "none"),
    ("Initialising a new DeBERTa model with 5 output classes.", "create", "none"),
    ("The system is constructing a new episodic memory entry.", "create", "none"),
    ("Tokenising the input batch for training.", "create", "none"),
    ("Producing a structured JSON output for the downstream router.", "create", "none"),

    # ── transform / none ──
    ("The encoder converts raw tokens into contextualised embeddings.", "transform", "none"),
    ("The router compresses domain outputs into structured thalamus slots.", "transform", "none"),
    ("The tokeniser splits the input string into subword units.", "transform", "none"),
    ("The syntax parser converts raw text into a parse type label.", "transform", "none"),
    ("The thalamus organises domain outputs into named typed slots.", "transform", "none"),
    ("Each subagent reduces raw input to a sparse structured representation.", "transform", "none"),
    ("The softmax layer converts logits to probability distributions.", "transform", "none"),
    ("The data collator pads sequences to uniform length in each batch.", "transform", "none"),

    # ── transform / causal ──
    ("Because the input is too long, the tokeniser truncates it to 256 tokens.", "transform", "causal"),
    ("The router redirects the query to the math swarm since arithmetic is detected.", "transform", "causal"),
    ("The relevance filter drops low-salience fields, thus reducing PFC token cost.", "transform", "causal"),

    # ── evaluate / none ──
    ("The classifier scored 0.923 accuracy on the validation set.", "evaluate", "none"),
    ("The F1 score was 0.911 across all five label classes.", "evaluate", "none"),
    ("Validation loss stabilised after three epochs of training.", "evaluate", "none"),
    ("The model outperformed the baseline by 8.4 percentage points.", "evaluate", "none"),
    ("Per-class accuracy: code 0.96, prose 0.94, table 0.98, json 0.99, markdown 0.93.", "evaluate", "none"),
    ("The router correctly classified 47 out of 50 test cases.", "evaluate", "none"),
    ("Mean inference latency is 23ms on a T4 GPU.", "evaluate", "none"),
    ("The confidence calibration error was below 0.05 on the held-out set.", "evaluate", "none"),

    # ── evaluate / adversative ──
    ("The model achieved high accuracy, but recall on the 'fragment' class was poor.", "evaluate", "adversative"),
    ("Training loss decreased steadily, yet validation loss plateaued at epoch 4.", "evaluate", "adversative"),
    ("The approach was faster, however it required more labelled training data.", "evaluate", "adversative"),

    # ── none / elaboration ──
    ("The architecture consists of five layers: sense swarms, domain swarms, meta-router, thalamus, and PFC.", "none", "elaboration"),
    ("The thalamus is a passive data structure — it holds no weights and performs no inference.", "none", "elaboration"),
    ("There are three types of memory in the system: working, episodic, and semantic.", "none", "elaboration"),
    ("DeBERTa uses a disentangled attention mechanism, meaning content and position are encoded separately.", "none", "elaboration"),
    ("The output schema contains the following fields: parse_type, confidence, clause_complexity.", "none", "elaboration"),
    ("Sparse coding means that at any moment, only 2–5% of neurons are active.", "none", "elaboration"),
]


# ── Helper: train one classification head ─────────────────────────────────────
def train_head(texts, labels, label2id, id2label, label_names,
               model_path, ckpt_path, epochs=7):
    """Train a single DeBERTa classification head. Called only from train()."""
    os.makedirs(model_path, exist_ok=True)
    os.makedirs(ckpt_path,  exist_ok=True)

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

    # ── Bug #1 fix: initialise classifier head to prevent NaN gradients ───────
    print("  Initialising classifier head weights...")
    for name, param in model_obj.classifier.named_parameters():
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
        fp16=False,
        bf16=False,
        # ── Bug #1 fix: gradient clipping prevents NaN propagation ────────────
        max_grad_norm=1.0,
        # ── Bug #4 fix: disable pin_memory on non-CUDA ────────────────────────
        dataloader_pin_memory=USE_CUDA,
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
def train():
    from sklearn.model_selection import train_test_split
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_06.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global SRL_DATA
            SRL_DATA = json.load(f)

    """Train both classification heads. Never called on import."""
    for path in [MODEL_ACTION, MODEL_RELATION, CKPT_ACTION, CKPT_RELATION, META_PATH]:
        os.makedirs(path, exist_ok=True)

    print(f"Device: {DEVICE}")
    print(f"Total training examples: {len(SRL_DATA)}")
    for cls in ACTION_CLASSES:
        count = sum(1 for _, a, _ in SRL_DATA if a == cls)
        print(f"  action/{cls}: {count}")
    for cls in RELATION_TYPES:
        count = sum(1 for _, _, r in SRL_DATA if r == cls)
        print(f"  relation/{cls}: {count}")

    action_texts  = [d[0] for d in SRL_DATA]
    action_labels = [action_label2id[d[1]] for d in SRL_DATA]

    print("\n" + "="*60)
    print("TRAINING HEAD 1: action_class classifier")
    print("="*60)
    train_head(action_texts, action_labels, action_label2id, action_id2label,
               ACTION_CLASSES, MODEL_ACTION, CKPT_ACTION)

    relation_texts  = [d[0] for d in SRL_DATA]
    relation_labels = [relation_label2id[d[2]] for d in SRL_DATA]

    print("\n" + "="*60)
    print("TRAINING HEAD 2: relation_type classifier")
    print("="*60)
    train_head(relation_texts, relation_labels, relation_label2id, relation_id2label,
               RELATION_TYPES, MODEL_RELATION, CKPT_RELATION)

    # ── Save agent meta ───────────────────────────────────────────────────────
    meta = {
        "agent":          "semantic_role_labeller",
        "layer":          "2_language_domain",
        "thalamus_slot":  "language.semantics",
        "model_action":   MODEL_ACTION,
        "model_relation": MODEL_RELATION,
        "action_classes": ACTION_CLASSES,
        "relation_types": RELATION_TYPES,
        "boolean_flags":  "rule-based (SemanticFeatureExtractor)",
        "output_schema": {
            "action_class":         "str — request | inform | query | create | transform | evaluate | none",
            "action_confidence":    "float 0-1",
            "relation_type":        "str — causal | temporal | conditional | adversative | elaboration | none",
            "relation_confidence":  "float 0-1",
            "agent_present":        "bool",
            "patient_present":      "bool",
            "passive_voice":        "bool",
            "predicate_count":      "int (capped at 8)",
            "anomaly_flag":         "bool",
        }
    }
    with open(os.path.join(META_PATH, "agent_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nMeta saved to: {META_PATH}")


# ── Inference (safe to import — does NOT train) ───────────────────────────────
from transformers import pipeline as hf_pipeline

_action_clf   = None
_relation_clf = None


def label_semantic_roles(
    text: str,
    action_model_path:   str = MODEL_ACTION,
    relation_model_path: str = MODEL_RELATION,
) -> dict:
    """
    Full semantic role labelling.
    Returns the language.semantics thalamus slot.
    Safe to call on import — models are lazy-loaded on first call.
    """
    global _action_clf, _relation_clf

    if _action_clf is None:
        _action_clf = hf_pipeline(
            "text-classification",
            model=action_model_path,
            device=HF_DEVICE,
        )
    if _relation_clf is None:
        _relation_clf = hf_pipeline(
            "text-classification",
            model=relation_model_path,
            device=HF_DEVICE,
        )

    action_result   = _action_clf(text[:128])[0]
    relation_result = _relation_clf(text[:128])[0]
    features        = extractor.extract(text)

    return {
        "action_class":        action_result["label"],
        "action_confidence":   round(action_result["score"], 4),
        "relation_type":       relation_result["label"],
        "relation_confidence": round(relation_result["score"], 4),
        "agent_present":       features["agent_present"],
        "patient_present":     features["patient_present"],
        "passive_voice":       features["passive_voice"],
        "predicate_count":     features["predicate_count"],
        "anomaly_flag":        features["anomaly_flag"],
    }


def run_inference_test():
    """Quick smoke-test after training — run via --test flag."""
    TEST_CASES = [
        ("Help me debug this Python function.",                    "request",   "none"),
        ("The model overfitted because the dataset was too small.", "inform",    "causal"),
        ("What is the capital of France?",                         "query",     "none"),
        ("The encoder converts tokens to embeddings.",             "transform", "none"),
        ("Results were good, but recall on fragments was poor.",   "evaluate",  "adversative"),
        ("Summarise only if the text exceeds 500 words.",          "request",   "conditional"),
        ("First load data, then train, then evaluate.",            "request",   "temporal"),
    ]

    print("\nSemantic Role Labeller inference test:")
    for text, exp_action, exp_rel in TEST_CASES:
        result = label_semantic_roles(text, MODEL_ACTION, MODEL_RELATION)
        am = "✓" if result["action_class"] == exp_action else "✗"
        rm = "✓" if result["relation_type"] == exp_rel    else "✗"
        print(f"  {am}{rm} action=[{result['action_class']}] rel=[{result['relation_type']}]"
              f"  '{text[:55]}'")
        print(f"      agent={result['agent_present']} patient={result['patient_present']}"
              f" passive={result['passive_voice']} preds={result['predicate_count']}")


# ── Entry point — training only runs when executed directly ───────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agent 06: Semantic Role Labeller")
    parser.add_argument("--train", action="store_true", help="Train both heads")
    parser.add_argument("--test",  action="store_true", help="Run inference test")
    args = parser.parse_args()

    if args.train:
        train()
        run_inference_test()
    elif args.test:
        run_inference_test()
    else:
        parser.print_help()
