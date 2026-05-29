#!/usr/bin/env python3
"""
HSI MVP — Agent 08: Entity + Relation Extractor
Layer 2, Language Domain
------------------------------------------------------------
Identifies NAMED ENTITIES and their RELATIONS in text.
Output slot: language.entities

This is the fourth Layer 2 Language Domain subagent.
Rather than returning raw spans (which require NER token labelling),
this agent produces a structured SUMMARY compatible with the sparse
thalamus schema: entity type counts, dominant entity class, and
relation class present. Full span extraction is a future v1.0 upgrade.

Outputs:
  dominant_entity_type:   str    — the most prominent entity type detected
  entity_type_confidence: float
  relation_class:         str    — the relationship type between entities
  relation_confidence:    float
  has_person:             bool   — PERSON entity detected
  has_organisation:       bool   — ORG entity detected
  has_location:           bool   — LOC / GPE detected
  has_technology:         bool   — software, model, library, tool detected
  has_numeric:            bool   — quantities, dates, percentages detected
  entity_density:         str    — low | medium | high (entities per sentence)
  anomaly_flag:           bool   — entity pattern does not match expected structure

Entity types (dominant):
  person       — named people, pronouns-as-subjects
  organisation — companies, teams, institutions
  location     — countries, cities, geographic features
  technology   — models, libraries, tools, languages, systems
  concept      — abstract ideas (e.g. 'sparse coding', 'entropy')
  quantity     — numbers, measurements, dates, percentages
  none         — no clear dominant entity

Relation classes:
  part_of      — A is part of B (the PFC is part of HSI)
  created_by   — A was created by B
  located_in   — A is located in B
  uses         — A uses B
  causes       — A causes B
  compares     — A is compared to B
  temporal     — A happened before / after B
  none         — no clear relation

Usage:
  Training:  python hsi_mvp_08_entity_relation_extractor.py --train
  Inference: import and call extract_entities(text)

  In Colab:
    1. Mount Drive: from google.colab import drive; drive.mount('/content/drive')
    2. Train:  %run hsi_mvp_08_entity_relation_extractor.py --train
    3. Infer:  from hsi_mvp_08_entity_relation_extractor import extract_entities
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
DRIVE_ROOT     = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_ENTITY   = os.path.join(DRIVE_ROOT, "models", "entity_type")
MODEL_RELATION = os.path.join(DRIVE_ROOT, "models", "entity_relation")
CKPT_ENTITY    = os.path.join(DRIVE_ROOT, "checkpoints", "entity_type")
CKPT_RELATION  = os.path.join(DRIVE_ROOT, "checkpoints", "entity_relation")
META_PATH      = os.path.join(DRIVE_ROOT, "models", "entity_relation_extractor")

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Label schemas ─────────────────────────────────────────────────────────────
ENTITY_TYPES     = ["person", "organisation", "location", "technology", "concept", "quantity", "none"]
RELATION_CLASSES = ["part_of", "created_by", "located_in", "uses", "causes", "compares", "temporal", "none"]

entity_label2id   = {c: i for i, c in enumerate(ENTITY_TYPES)}
entity_id2label   = {i: c for i, c in enumerate(ENTITY_TYPES)}
relation_label2id = {c: i for i, c in enumerate(RELATION_CLASSES)}
relation_id2label = {i: c for i, c in enumerate(RELATION_CLASSES)}

print(f"Entity types:     {ENTITY_TYPES}")
print(f"Relation classes: {RELATION_CLASSES}")


# ── Rule-based feature extractor ─────────────────────────────────────────────
class EntityFeatureExtractor:
    """
    Detects presence of major entity types using keyword/pattern rules.
    Fast and deterministic — complements the neural dominant-type classifier.
    """
    # Technology signals
    TECH_TERMS = re.compile(
        r'\b(python|pytorch|tensorflow|hugging face|transformers|deberta|bert|gpt|llm|'
        r'cuda|gpu|cpu|colab|docker|kubernetes|api|json|sql|bash|linux|git|github|'
        r'phi-4|phi4|llama|mistral|model|classifier|tokeniser|tokenizer|embeddings|'
        r'checkpoint|fine-tun|dataset|pipeline|inference|training|batch|epoch|'
        r'neural network|transformer|attention|softmax|relu|layer norm|dropout|'
        r'deberta-v3-small|hsi|thalamus|subagent|router|swarm|pfc)\b',
        re.IGNORECASE)

    # Organisation signals
    ORG_TERMS = re.compile(
        r'\b(anthropic|openai|google|microsoft|meta|deepmind|hugging face|nvidia|amazon|'
        r'team|company|organisation|organization|university|institute|lab|department|'
        r'colab|github|arxiv)\b',
        re.IGNORECASE)

    # Location signals
    LOC_TERMS = re.compile(
        r'\b(france|paris|germany|berlin|uk|london|us|usa|china|japan|europe|'
        r'server|frankfurt|cloud|drive|memory|disk|gpu|data center)\b',
        re.IGNORECASE)

    # Person signals (named + pronouns as subjects)
    PERSON_TERMS = re.compile(
        r'\b(alice|bob|guido|turing|einstein|yann|lecun|hinton|bengio|vaswani|'
        r'i am|i\'ve|i was|we are|the user|the researcher|the engineer)\b',
        re.IGNORECASE)

    # Numeric signals
    NUMERIC_TERMS = re.compile(
        r'\b(\d+[%MBKmb]?|\d+\.\d+|£\d+|\$\d+|€\d+|\d+ (million|billion|thousand|'
        r'percent|ms|seconds|minutes|hours|epochs|layers|parameters|examples))\b',
        re.IGNORECASE)

    # Concept signals (abstract domain terms)
    CONCEPT_TERMS = re.compile(
        r'\b(entropy|sparse coding|attention|hierarchy|modularity|abstraction|'
        r'backpropagation|gradient|loss|accuracy|precision|recall|f1|overfitting|'
        r'regularisation|regularization|generalisation|distillation|intelligence|'
        r'cognition|perception|memory|reasoning|learning|inference|latency)\b',
        re.IGNORECASE)

    def extract(self, text: str) -> Dict[str, Any]:
        has_tech   = bool(self.TECH_TERMS.search(text))
        has_org    = bool(self.ORG_TERMS.search(text))
        has_loc    = bool(self.LOC_TERMS.search(text))
        has_person = bool(self.PERSON_TERMS.search(text))
        has_num    = bool(self.NUMERIC_TERMS.search(text))

        # Entity density: count distinct entity signals per ~10 words
        signals    = sum([has_tech, has_org, has_loc, has_person, has_num])
        word_count = len(text.split())
        density_ratio = signals / max(1, word_count / 10)
        if density_ratio < 0.3:   density = "low"
        elif density_ratio < 0.8: density = "medium"
        else:                     density = "high"

        anomaly = word_count < 2

        return {
            "has_person":       has_person,
            "has_organisation": has_org,
            "has_location":     has_loc,
            "has_technology":   has_tech,
            "has_numeric":      has_num,
            "entity_density":   density,
            "anomaly_flag":     anomaly,
        }


extractor = EntityFeatureExtractor()


# ── Training data ─────────────────────────────────────────────────────────────
# Format: (text, dominant_entity_type, relation_class)

ENTITY_DATA = [
    # ── technology / part_of ──
    ("The PFC model is part of the HSI architecture.", "technology", "part_of"),
    ("DeBERTa-v3-small is one of the routers in the text-input swarm.", "technology", "part_of"),
    ("The syntax parser belongs to the Language Domain subagent set.", "technology", "part_of"),
    ("The thalamus is a component of the HSI system.", "technology", "part_of"),
    ("Phi-4-mini serves as the prefrontal cortex in this architecture.", "technology", "part_of"),
    ("The meta-router sits between Layer 2 and the thalamus.", "technology", "part_of"),
    ("The attention mechanism is part of the transformer encoder.", "technology", "part_of"),
    ("Dropout is a regularisation layer inside the neural network.", "technology", "part_of"),

    # ── technology / uses ──
    ("The training pipeline uses the Hugging Face Transformers library.", "technology", "uses"),
    ("HSI uses DeBERTa-v3-small for all classification heads.", "technology", "uses"),
    ("The format detector uses a fine-tuned DeBERTa model.", "technology", "uses"),
    ("The inference script uses PyTorch for tensor operations.", "technology", "uses"),
    ("Google Colab uses a T4 GPU on the free tier.", "technology", "uses"),
    ("The checkpoint saver uses the Hugging Face Trainer callback.", "technology", "uses"),
    ("The tokeniser uses SentencePiece under the hood.", "technology", "uses"),
    ("The router uses a softmax layer to compute routing probabilities.", "technology", "uses"),
    ("The pipeline uses JSON for all inter-agent communication.", "technology", "uses"),
    ("The language detector uses langdetect as its primary backend.", "technology", "uses"),
    ("Python 3.10 is used for all training scripts.", "technology", "uses"),

    # ── technology / compares ──
    ("DeBERTa outperforms BERT-base on most NLU benchmarks.", "technology", "compares"),
    ("PyTorch is compared to TensorFlow for this training task.", "technology", "compares"),
    ("Colab T4 is roughly 1.5 to 2 times faster than an RTX 3060.", "technology", "compares"),
    ("LoRA fine-tuning is more parameter-efficient than full fine-tuning.", "technology", "compares"),
    ("The HSI approach is contrasted with monolithic LLM architectures.", "technology", "compares"),
    ("Batch normalisation and layer normalisation are compared in the ablation.", "technology", "compares"),
    ("GPT-4 is contrasted with the HSI PFC model.", "technology", "compares"),

    # ── technology / causes ──
    ("The memory leak caused the server to crash.", "technology", "causes"),
    ("Overfitting caused the validation accuracy to drop after epoch 4.", "technology", "causes"),
    ("The schema change caused the pipeline to fail at step 3.", "technology", "causes"),
    ("Sparse coding reduces PFC token cost by filtering noise.", "technology", "causes"),
    ("Adding more training data caused the classifier to generalise better.", "technology", "causes"),
    ("Truncating inputs to 128 tokens caused information loss for long documents.", "technology", "causes"),

    # ── technology / none ──
    ("The model achieved 94% accuracy on the test set.", "technology", "none"),
    ("DeBERTa-v3-small has 44 million parameters.", "technology", "none"),
    ("The training script saves checkpoints to Google Drive.", "technology", "none"),
    ("The inference latency is 23 milliseconds on average.", "technology", "none"),
    ("Phi-4-mini is the largest model in the stack at 3.8 billion parameters.", "technology", "none"),
    ("The thalamus slot 'language.syntax' stores parse type and clause complexity.", "technology", "none"),
    ("The format detector classifies input as code, prose, table, JSON, or markdown.", "technology", "none"),
    ("The system uses fp16 mixed-precision training on GPU.", "technology", "none"),
    ("The batch size is 16 during training and 32 during evaluation.", "technology", "none"),
    ("The learning rate is 2e-5 with a warmup ratio of 0.1.", "technology", "none"),

    # ── concept / part_of ──
    ("Sparse coding is a core principle of the HSI architecture.", "concept", "part_of"),
    ("Cortical hierarchy is one of the three theoretical foundations of HSI.", "concept", "part_of"),
    ("Hierarchical knowledge distillation is the third pillar of the theoretical framework.", "concept", "part_of"),
    ("Attention is a fundamental mechanism in transformer-based models.", "concept", "part_of"),

    # ── concept / none ──
    ("Entropy measures the uncertainty in a probability distribution.", "concept", "none"),
    ("Overfitting occurs when a model memorises training data instead of generalising.", "concept", "none"),
    ("Backpropagation computes the gradient of the loss with respect to each weight.", "concept", "none"),
    ("The attention mechanism allows the model to focus on relevant parts of the input.", "concept", "none"),
    ("Regularisation prevents a model from fitting noise in the training data.", "concept", "none"),
    ("Sparse coding represents information using a small number of active units.", "concept", "none"),
    ("Generalisation is the ability of a trained model to perform well on unseen data.", "concept", "none"),
    ("Knowledge distillation transfers learned representations from a large to a small model.", "concept", "none"),
    ("Modularity allows individual components to be retrained without affecting others.", "concept", "none"),

    # ── person / created_by ──
    ("Python was created by Guido van Rossum.", "person", "created_by"),
    ("The transformer architecture was introduced by Vaswani et al.", "person", "created_by"),
    ("LeCun, Bengio, and Hinton received the Turing Award for deep learning.", "person", "created_by"),
    ("BERT was developed by a team at Google Research.", "person", "created_by"),
    ("This training script was written by the HSI development team.", "person", "created_by"),

    # ── person / none ──
    ("Alice reviewed the code and found three issues.", "person", "none"),
    ("The researcher presented the results at the conference.", "person", "none"),
    ("I've been working on this architecture for three months.", "person", "none"),
    ("The engineer deployed the model to the staging environment.", "person", "none"),
    ("Bob trained agent 06 on the free Colab tier.", "person", "none"),

    # ── organisation / part_of ──
    ("Hugging Face is part of the broader open-source ML ecosystem.", "organisation", "part_of"),
    ("The HSI team is part of the research organisation.", "organisation", "part_of"),
    ("Google Colab is part of Google's cloud computing services.", "organisation", "part_of"),

    # ── organisation / uses ──
    ("Anthropic uses constitutional AI to align Claude.", "organisation", "uses"),
    ("The HSI team uses Google Colab for all model training.", "organisation", "uses"),
    ("OpenAI trains GPT-4 on a large cluster of NVIDIA GPUs.", "organisation", "uses"),
    ("The research team uses Weights & Biases for experiment tracking.", "organisation", "uses"),

    # ── organisation / none ──
    ("Anthropic developed the Claude family of models.", "organisation", "none"),
    ("DeepMind published the AlphaFold 2 paper in 2021.", "organisation", "none"),
    ("Hugging Face hosts the model weights on their Hub.", "organisation", "none"),
    ("Microsoft Research introduced DeBERTa-v3.", "organisation", "none"),

    # ── location / located_in ──
    ("The server is located in Frankfurt, Germany.", "location", "located_in"),
    ("The Paris research office is located in the 9th arrondissement.", "location", "located_in"),
    ("The data centre is located in the United Kingdom.", "location", "located_in"),
    ("The model weights are stored in Google Drive.", "location", "located_in"),

    # ── location / none ──
    ("The capital of France is Paris.", "location", "none"),
    ("The Amazon River flows through Brazil.", "location", "none"),
    ("The training runs on a Colab server in the US.", "location", "none"),

    # ── quantity / temporal ──
    ("The model trained for 6 epochs, then was saved.", "quantity", "temporal"),
    ("After 45 minutes, the training job completed.", "quantity", "temporal"),
    ("We ran 5 experiments before finding the correct hyperparameters.", "quantity", "temporal"),
    ("The checkpoint at epoch 3 was better than the final one.", "quantity", "temporal"),

    # ── quantity / none ──
    ("The total parameter count is approximately 7.8 billion.", "quantity", "none"),
    ("The dataset contains 120 labelled examples.", "quantity", "none"),
    ("Validation accuracy reached 96.2% at epoch 5.", "quantity", "none"),
    ("The batch size is 16 and the learning rate is 2e-5.", "quantity", "none"),
    ("The Colab free tier provides 15 GB of VRAM.", "quantity", "none"),
    ("Training took approximately 40 minutes on a T4 GPU.", "quantity", "none"),

    # ── none / none ──
    ("OK.",                                "none", "none"),
    ("...",                                "none", "none"),
    ("Not sure.",                          "none", "none"),
    ("Let me think.",                      "none", "none"),
    ("It depends.",                        "none", "none"),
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
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_08.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global ENTITY_DATA
            ENTITY_DATA = json.load(f)

    print(f"\nTotal training examples: {len(ENTITY_DATA)}")
    for cls in ENTITY_TYPES:
        count = sum(1 for _, e, _ in ENTITY_DATA if e == cls)
        print(f"  entity/{cls}: {count}")
    for cls in RELATION_CLASSES:
        count = sum(1 for _, _, r in ENTITY_DATA if r == cls)
        print(f"  relation/{cls}: {count}")

    # Train entity type head
    print("\n" + "="*60)
    print("TRAINING HEAD 1: dominant_entity_type classifier")
    print("="*60)

    entity_texts  = [d[0] for d in ENTITY_DATA]
    entity_labels = [entity_label2id[d[1]] for d in ENTITY_DATA]

    train_head(entity_texts, entity_labels, entity_label2id, entity_id2label,
               ENTITY_TYPES, MODEL_ENTITY, CKPT_ENTITY)

    # Train relation class head
    print("\n" + "="*60)
    print("TRAINING HEAD 2: relation_class classifier")
    print("="*60)

    relation_texts  = [d[0] for d in ENTITY_DATA]
    relation_labels = [relation_label2id[d[2]] for d in ENTITY_DATA]

    train_head(relation_texts, relation_labels, relation_label2id, relation_id2label,
               RELATION_CLASSES, MODEL_RELATION, CKPT_RELATION)

    # Save meta
    os.makedirs(META_PATH, exist_ok=True)
    meta = {
        "agent":            "entity_relation_extractor",
        "layer":            "2_language_domain",
        "thalamus_slot":    "language.entities",
        "model_entity":     MODEL_ENTITY,
        "model_relation":   MODEL_RELATION,
        "entity_types":     ENTITY_TYPES,
        "relation_classes": RELATION_CLASSES,
        "boolean_flags":    "rule-based (EntityFeatureExtractor)",
        "output_schema": {
            "dominant_entity_type":   "str — person | organisation | location | technology | concept | quantity | none",
            "entity_type_confidence": "float 0-1",
            "relation_class":         "str — part_of | created_by | located_in | uses | causes | compares | temporal | none",
            "relation_confidence":    "float 0-1",
            "has_person":             "bool",
            "has_organisation":       "bool",
            "has_location":           "bool",
            "has_technology":         "bool",
            "has_numeric":            "bool",
            "entity_density":         "str — low | medium | high",
            "anomaly_flag":           "bool",
        }
    }
    with open(os.path.join(META_PATH, "agent_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nMeta saved to: {META_PATH}")


# ── Lazy-loaded classifier handles ───────────────────────────────────────────
_entity_clf   = None
_relation_clf = None


# ── Inference function ────────────────────────────────────────────────────────
def extract_entities(text: str,
                     entity_model_path:   str = MODEL_ENTITY,
                     relation_model_path: str = MODEL_RELATION) -> dict:
    """
    Extract dominant entity type and relation class.
    Returns the language.entities thalamus slot.

    On failure the slot is still returned with anomaly_flag=True and an
    'error' key so the thalamus receives a flagged value rather than
    a silent hardcoded default (Bug #11 fix).
    """
    global _entity_clf, _relation_clf

    try:
        if _entity_clf is None:
            _entity_clf = hf_pipeline(
                "text-classification",
                model=entity_model_path,
                device=HF_DEVICE,
            )
        if _relation_clf is None:
            _relation_clf = hf_pipeline(
                "text-classification",
                model=relation_model_path,
                device=HF_DEVICE,
            )

        entity_result   = _entity_clf(text[:128])[0]
        relation_result = _relation_clf(text[:128])[0]
        features        = extractor.extract(text)

        return {
            "dominant_entity_type":   entity_result["label"],
            "entity_type_confidence": round(entity_result["score"], 4),
            "relation_class":         relation_result["label"],
            "relation_confidence":    round(relation_result["score"], 4),
            "has_person":             features["has_person"],
            "has_organisation":       features["has_organisation"],
            "has_location":           features["has_location"],
            "has_technology":         features["has_technology"],
            "has_numeric":            features["has_numeric"],
            "entity_density":         features["entity_density"],
            "anomaly_flag":           features["anomaly_flag"],
        }

    except Exception as exc:
        # Bug #11 fix: surface failures explicitly rather than returning silent defaults
        features = extractor.extract(text)
        return {
            "dominant_entity_type":   "none",
            "entity_type_confidence": 0.0,
            "relation_class":         "none",
            "relation_confidence":    0.0,
            "has_person":             features["has_person"],
            "has_organisation":       features["has_organisation"],
            "has_location":           features["has_location"],
            "has_technology":         features["has_technology"],
            "has_numeric":            features["has_numeric"],
            "entity_density":         features["entity_density"],
            "anomaly_flag":           True,
            "error":                  str(exc),
        }


# ── Quick inference test ──────────────────────────────────────────────────────
def run_inference_test():
    TEST_CASES = [
        ("DeBERTa-v3-small is part of the HSI text-input swarm.",    "technology",   "part_of"),
        ("Python was created by Guido van Rossum.",                   "person",       "created_by"),
        ("The server is located in Frankfurt, Germany.",              "location",     "located_in"),
        ("The pipeline uses Hugging Face Transformers.",              "technology",   "uses"),
        ("Anthropic developed the Claude family of models.",          "organisation", "none"),
        ("The dataset contains 120 labelled examples.",               "quantity",     "none"),
        ("Sparse coding is a core principle of the architecture.",    "concept",      "part_of"),
        ("Overfitting caused the validation accuracy to drop.",       "technology",   "causes"),
        ("DeBERTa outperforms BERT-base on NLU benchmarks.",         "technology",   "compares"),
    ]

    print("\nEntity + Relation Extractor inference test:")
    for text, exp_entity, exp_rel in TEST_CASES:
        result = extract_entities(text, MODEL_ENTITY, MODEL_RELATION)

        # Bug #11 fix: surface any inference errors prominently
        if "error" in result:
            print(f"  !! ERROR for '{text[:55]}': {result['error']}")
            continue

        em = "✓" if result["dominant_entity_type"] == exp_entity else "✗"
        rm = "✓" if result["relation_class"]       == exp_rel    else "✗"
        print(f"  {em}{rm} entity=[{result['dominant_entity_type']}] rel=[{result['relation_class']}]"
              f"  '{text[:55]}'")
        print(f"      person={result['has_person']} org={result['has_organisation']}"
              f" loc={result['has_location']} tech={result['has_technology']}"
              f" num={result['has_numeric']} density={result['entity_density']}")


# ── CLI entry point (Bug #2 fix) ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HSI Agent 08 — Entity + Relation Extractor"
    )
    parser.add_argument(
        "--train", action="store_true",
        help="Train both heads and save models. Omit to run inference test only."
    )
    args = parser.parse_args()

    if args.train:
        run_training()
    else:
        run_inference_test()
