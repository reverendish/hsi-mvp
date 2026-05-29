#!/usr/bin/env python3
"""
HSI MVP — Agent 14: Logic (Propositional & Predicate)
Layer 2, Mathematics & Formal Reasoning Domain
------------------------------------------------------------
Detects and classifies LOGICAL REASONING content.
Output slot: math.logic

Handles propositional logic, predicate logic, deductive/inductive
reasoning, logical fallacies, and truth/validity questions.

Outputs (structured):
  has_logic:            bool  — logical reasoning content detected
  logic_type:           str   — propositional | predicate | deductive |
                                inductive | abductive | fallacy | none
  has_negation:         bool  — NOT / negation present
  has_quantifier:       bool  — all/some/none/∀/∃ present
  contradiction_flag:   bool  — explicit contradiction detected
  proof_required:       bool  — asked to prove or derive something
  truth_value_present:  bool  — true/false/valid/invalid stated
  confidence:           float

Architecture: DeBERTa-v3-small for logic_type + rule-based extractor
for structural boolean flags. Logic classification benefits strongly
from surface patterns (connectives, quantifiers, modals).

Training:
  python hsi_mvp_14_logic.py          # train and save model

Inference (import):
  from hsi_mvp_14_logic import analyse_logic
  result = analyse_logic("All humans are mortal. Socrates is human.")

Saves to: $HSI_DRIVE_ROOT/models/logic/
"""

import os
import json
import re
from typing import Dict, Any

import torch
import numpy as np

# ── Paths (env-var driven, no hardcoded personal paths) ───────────────────────
DRIVE_ROOT  = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_PATH  = os.path.join(DRIVE_ROOT, "models", "logic")
CKPT_PATH   = os.path.join(DRIVE_ROOT, "checkpoints", "logic")

# ── Device (MPS → CUDA → CPU) ─────────────────────────────────────────────────
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# pipeline() wants an int (-1 = cpu) or device string
PIPELINE_DEVICE: Any = -1
if torch.cuda.is_available():
    PIPELINE_DEVICE = 0
elif torch.backends.mps.is_available():
    PIPELINE_DEVICE = "mps"

print(f"Device: {DEVICE}")

# ── Label schema ──────────────────────────────────────────────────────────────
LOGIC_TYPES = [
    "propositional", "predicate", "deductive",
    "inductive", "abductive", "fallacy", "none",
]
label2id = {c: i for i, c in enumerate(LOGIC_TYPES)}
id2label  = {i: c for i, c in enumerate(LOGIC_TYPES)}

# ── Rule-based extractor ──────────────────────────────────────────────────────
class LogicFeatureExtractor:
    NEGATION   = re.compile(
        r'\b(not|no|neither|nor|never|false|isn\'t|aren\'t|doesn\'t|¬|~)\b', re.I)
    QUANTIFIER = re.compile(
        r'\b(all|every|each|any|some|there exists|for all|∀|∃|none|no one|nobody|'
        r'everyone|everything|something|anything)\b', re.I)
    CONTRADICT = re.compile(
        r'\b(contradiction|contradicts?|inconsistent|impossible|cannot both be|'
        r'mutually exclusive|paradox)\b', re.I)
    PROOF_KW   = re.compile(
        r'\b(prove?|proof|derive|show that|demonstrate|entails?|follows? from|'
        r'therefore|hence|thus|QED)\b', re.I)
    TRUTH_KW   = re.compile(
        r'\b(true|false|valid|invalid|sound|unsound|tautology|consistent|satisfiable)\b',
        re.I)
    HAS_LOGIC  = re.compile(
        r'\b(if.*then|iff|implies?|and|or|not|∧|∨|→|↔|∀|∃|'
        r'modus ponens|syllogism|premise|conclusion|argument|logical|'
        r'propositional|predicate|deductive|inductive|fallacy|inference)\b', re.I)

    def extract(self, text: str) -> Dict[str, bool]:
        return {
            "has_logic":           bool(self.HAS_LOGIC.search(text)),
            "has_negation":        bool(self.NEGATION.search(text)),
            "has_quantifier":      bool(self.QUANTIFIER.search(text)),
            "contradiction_flag":  bool(self.CONTRADICT.search(text)),
            "proof_required":      bool(self.PROOF_KW.search(text)),
            "truth_value_present": bool(self.TRUTH_KW.search(text)),
        }


_extractor = LogicFeatureExtractor()

# ── Lazy-loaded inference pipeline ───────────────────────────────────────────
_clf = None

def _get_clf():
    """Load the pipeline once and cache it."""
    global _clf
    if _clf is None:
        from transformers import pipeline as hf_pipeline
        _clf = hf_pipeline(
            "text-classification",
            model=MODEL_PATH,
            device=PIPELINE_DEVICE,
        )
    return _clf


def analyse_logic(text: str) -> Dict[str, Any]:
    """
    Returns structured thalamus-compatible math.logic output.
    Safe to call at inference time — does NOT trigger training.
    """
    try:
        clf   = _get_clf()
        r     = clf(text[:256])[0]
        label = r["label"]
        score = round(r["score"], 4)
    except Exception as exc:
        label = "none"
        score = 0.0
        print(f"[agent14] classifier error: {exc}")

    flags = _extractor.extract(text)
    return {
        "has_logic":           flags["has_logic"],
        "logic_type":          label,
        "has_negation":        flags["has_negation"],
        "has_quantifier":      flags["has_quantifier"],
        "contradiction_flag":  flags["contradiction_flag"],
        "proof_required":      flags["proof_required"],
        "truth_value_present": flags["truth_value_present"],
        "confidence":          score,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Training — only executed when this file is run directly
# ══════════════════════════════════════════════════════════════════════════════
def train():
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_14.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global RAW_DATA
            RAW_DATA = json.load(f)
    
        from datasets import Dataset
        from sklearn.model_selection import train_test_split
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
            TrainingArguments,
            Trainer,
            DataCollatorWithPadding,
        )
        import evaluate
    
        os.makedirs(MODEL_PATH, exist_ok=True)
        os.makedirs(CKPT_PATH,  exist_ok=True)
    
        MODEL_NAME = "microsoft/deberta-v3-small"
    
        # ── Training data ─────────────────────────────────────────────────────────
        RAW_DATA = [
            # ── propositional ──
            ("If P is true and Q is false, what is P AND Q?", "propositional"),
            ("Evaluate: (P ∨ Q) ∧ ¬P when P=false, Q=true.", "propositional"),
            ("Is P → Q equivalent to ¬Q → ¬P?", "propositional"),
            ("Construct a truth table for P ∧ (Q ∨ R).", "propositional"),
            ("Is (P ∧ ¬P) always false?", "propositional"),
            ("What is the negation of P → Q?", "propositional"),
            ("Show that P ∨ ¬P is a tautology.", "propositional"),
            ("Evaluate: ¬(P ∧ Q) ↔ (¬P ∨ ¬Q) — is this always true?", "propositional"),
            ("Is P ↔ Q equivalent to (P → Q) ∧ (Q → P)?", "propositional"),
            ("If A is true and B is false, what is A NAND B?", "propositional"),
            ("Apply De Morgan's law to ¬(P ∨ Q).", "propositional"),
            ("Is the formula (P → Q) → ((Q → R) → (P → R)) a tautology?", "propositional"),
            ("What does it mean for a propositional formula to be satisfiable?", "propositional"),
    
            # ── predicate ──
            ("Is ∀x P(x) the same as ∃x P(x)?", "predicate"),
            ("Translate: 'All dogs are mammals' into predicate logic.", "predicate"),
            ("If ∀x (Human(x) → Mortal(x)) and Human(Socrates), does Mortal(Socrates) follow?", "predicate"),
            ("Negate the statement: ∀x ∃y R(x, y).", "predicate"),
            ("What is the difference between ∀x P(x) and ∃x P(x)?", "predicate"),
            ("Translate: 'Some birds cannot fly' into first-order logic.", "predicate"),
            ("Is ∃x (P(x) ∧ Q(x)) equivalent to (∃x P(x)) ∧ (∃x Q(x))?", "predicate"),
            ("Write the predicate logic formula for 'No student failed every exam'.", "predicate"),
            ("Interpret ∀x ∀y (Loves(x, y) → Loves(y, x)).", "predicate"),
            ("Prove: if ∀x (P(x) → Q(x)) and ∀x P(x), then ∀x Q(x).", "predicate"),
    
            # ── deductive ──
            ("All humans are mortal. Socrates is human. Therefore, Socrates is mortal. Is this valid?", "deductive"),
            ("Identify the logical form: if P then Q; P; therefore Q.", "deductive"),
            ("Is modus tollens: 'P → Q; ¬Q; therefore ¬P' a valid argument form?", "deductive"),
            ("Given: All mammals breathe air. Whales are mammals. What follows?", "deductive"),
            ("Is this syllogism valid: All A are B; no B are C; therefore no A are C?", "deductive"),
            ("What is the conclusion of: 'If it rains, the ground gets wet. It is raining.'?", "deductive"),
            ("Evaluate the argument: P → Q; Q → R; P; therefore R.", "deductive"),
            ("Identify the inference: 'All cats are mammals; my pet is a cat; my pet is a mammal'.", "deductive"),
            ("Is hypothetical syllogism valid? If P then Q; if Q then R; therefore if P then R.", "deductive"),
            ("Apply disjunctive syllogism: P ∨ Q; ¬P; therefore Q.", "deductive"),
            ("Is this valid? No fish are mammals. Some aquatic animals are fish. Not all aquatic animals are mammals.", "deductive"),
    
            # ── inductive ──
            ("We observed the sun rise every day for 1000 years; therefore it will rise tomorrow.", "inductive"),
            ("The first 100 swans we saw were white; so all swans are white. What kind of reasoning is this?", "inductive"),
            ("From repeated experiments showing X causes Y, we generalise that X always causes Y.", "inductive"),
            ("Is this inductive or deductive: 'Three consecutive coin flips were heads; the coin is probably biased'?", "inductive"),
            ("What is enumerative induction?", "inductive"),
            ("The drug reduced symptoms in 90% of trials, so it will likely work for the next patient.", "inductive"),
            ("Every observed black raven confirms the hypothesis that all ravens are black.", "inductive"),
            ("We have seen n instances of pattern X; we conclude X holds generally. This is ___ reasoning.", "inductive"),
            ("Is inductive inference truth-preserving?", "inductive"),
            ("Use statistical induction: a random sample of 500 voters shows 60% favour the proposal.", "inductive"),
    
            # ── abductive ──
            ("The best explanation for the wet ground is that it rained.", "abductive"),
            ("Given the symptoms, the most likely diagnosis is flu. This is an example of what reasoning?", "abductive"),
            ("Inference to the best explanation: the lights are off, the most likely reason is a power cut.", "abductive"),
            ("The patient has spots, fever, and fatigue; the best explanation is measles.", "abductive"),
            ("What kind of inference chooses the simplest explanation consistent with the evidence?", "abductive"),
            ("The footprints in the snow suggest someone walked here recently — abductive or deductive?", "abductive"),
            ("Given the crash logs, the most plausible cause is a null pointer dereference.", "abductive"),
            ("Why do we prefer the simpler of two equally consistent explanations? (Occam's Razor)", "abductive"),
            ("Abductive reasoning moves from observations to the best available explanation.", "abductive"),
    
            # ── fallacy ──
            ("Is 'everyone is doing it, so it must be right' a logical fallacy?", "fallacy"),
            ("Identify the fallacy: 'You can't trust his opinion on economics — he's not an economist'.", "fallacy"),
            ("Name the fallacy: 'If we allow X then eventually Y will happen' without justification.", "fallacy"),
            ("Is 'This argument is wrong because you're wrong' an ad hominem fallacy?", "fallacy"),
            ("What fallacy is: 'Either you're with us or against us'?", "fallacy"),
            ("Identify: 'Studies show X correlates with Y, so X causes Y'.", "fallacy"),
            ("Name the fallacy: 'We've always done it this way, so it must be correct'.", "fallacy"),
            ("Is appeal to authority always a fallacy?", "fallacy"),
            ("What is the straw man fallacy?", "fallacy"),
            ("Identify: 'My opponent wants to reduce military spending — clearly he wants us to be defenceless'.", "fallacy"),
            ("What is circular reasoning (petitio principii)?", "fallacy"),
            ("Is 'absence of evidence is evidence of absence' always a fallacy?", "fallacy"),
    
            # ── none ──
            ("What is the capital of France?", "none"),
            ("Calculate the mean of 4, 7, 9.", "none"),
            ("Solve for x: 2x + 5 = 13", "none"),
            ("Write a poem about autumn.", "none"),
            ("Translate this to Spanish.", "none"),
            ("What is machine learning?", "none"),
            ("How do I mount Google Drive in Colab?", "none"),
            ("What is the boiling point of water?", "none"),
            ("Who invented the telephone?", "none"),
            ("Can you recommend a book about leadership?", "none"),
            ("What is the syntax for a Python list comprehension?", "none"),
            ("Summarise this article for me.", "none"),
        ]
    
        print(f"\nTotal training examples: {len(RAW_DATA)}")
        for cls in LOGIC_TYPES:
            c = sum(1 for _, t in RAW_DATA if t == cls)
            print(f"  {cls}: {c}")
    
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
            num_labels=len(LOGIC_TYPES),
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        )
        print(f"\nModel: {MODEL_NAME}  ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params)")
    
        # Bug #1 fix — initialise the new classifier head before training
        for param in model.classifier.parameters():
            if param.dim() > 1:
                torch.nn.init.xavier_uniform_(param.data)
            else:
                torch.nn.init.zeros_(param.data)
    
        accuracy_metric = evaluate.load("accuracy")
    
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return accuracy_metric.compute(predictions=preds, references=labels)
    
        args = TrainingArguments(
            output_dir=CKPT_PATH,
            num_train_epochs=7,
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
            # Bug #1 fix — gradient clipping + disable fp16/bf16 on MPS/CPU
            max_grad_norm=1.0,
            fp16=False,
            bf16=False,
        )
    
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_tok,
            eval_dataset=val_tok,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=compute_metrics,
        )
    
        print("\nStarting Logic training...")
        trainer.train()
        results = trainer.evaluate()
        print(f"\nFinal accuracy: {results.get('eval_accuracy', 0):.4f}")
    
        trainer.save_model(MODEL_PATH)
        tokenizer.save_pretrained(MODEL_PATH)
    
        meta = {
            "agent":         "logic",
            "layer":         "2_math_domain",
            "thalamus_slot": "math.logic",
            "model_base":    MODEL_NAME,
            "classes":       LOGIC_TYPES,
            "label2id":      label2id,
            "id2label":      id2label,
            "output_schema": {
                "has_logic":           "bool",
                "logic_type":          "str — propositional|predicate|deductive|inductive|abductive|fallacy|none",
                "has_negation":        "bool",
                "has_quantifier":      "bool",
                "contradiction_flag":  "bool",
                "proof_required":      "bool",
                "truth_value_present": "bool",
                "confidence":          "float 0-1",
            },
        }
        with open(os.path.join(MODEL_PATH, "agent_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"\nMetadata saved to: {MODEL_PATH}/agent_meta.json")
    

def run_infer():
        # ── Quick smoke test after training ──────────────────────────────────────
        TESTS = [
            "All humans are mortal. Socrates is human. Therefore, Socrates is mortal.",
            "Is P → Q equivalent to ¬Q → ¬P?",
            "Translate: 'All dogs are mammals' into predicate logic.",
            "Is 'everyone is doing it, so it must be right' a fallacy?",
            "The best explanation for the wet ground is that it rained.",
            "Calculate the mean of 4, 7, 9.",
            "What is the capital of France?",
        ]
    
        print("\nInference smoke test:")
        for t in TESTS:
            print(f"  {analyse_logic(t)}")
    
        print(f"\nLogic agent ready. Model saved to: {MODEL_PATH}")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 14 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        train()
    if args.infer:
        run_infer()
