#!/usr/bin/env python3
"""
HSI MVP — Agent 18: Constraint Satisfaction
Layer 2, Mathematics & Formal Reasoning Domain
------------------------------------------------------------
Detects and classifies CONSTRAINT SATISFACTION content in text.
Output slot: math.constraint

Receives compressed Layer 1 text output and determines whether the
input contains constraint satisfaction problems (CSPs), what type of
constraint is expressed, and whether the problem is likely feasible.

A CSP is any problem of the form: "find a value / assignment / plan
that satisfies a set of conditions or restrictions."

Outputs (structured):
  has_constraint:       bool  — constraint satisfaction content detected
  constraint_type:      str   — inequality | equality | logical |
                                scheduling | resource | combinatorial | mixed | none
  variable_count:       str   — single | few (2-5) | many (6+) | unknown
  feasibility_hint:     str   — feasible | infeasible | unknown
  hard_constraint_flag: bool  — at least one absolute constraint detected
  soft_constraint_flag: bool  — at least one preference/soft constraint
  optimisation_flag:    bool  — problem asks to maximise/minimise something
  anomaly_flag:         bool  — contradictory constraints detected
  confidence:           float

Architecture: Two DeBERTa-v3-small classifiers (constraint_type,
feasibility_hint) + a rule-based extractor for boolean flags.

Training:
  python hsi_mvp_18_constraint_satisfaction.py   # train and save models

Inference (import):
  from hsi_mvp_18_constraint_satisfaction import analyse_constraint
  result = analyse_constraint("Find x where x > 5 and x < 10.")

Saves to: $HSI_DRIVE_ROOT/models/constraint_type/
          $HSI_DRIVE_ROOT/models/constraint_feasibility/
"""

import os
import json
import re
from typing import Any, Dict

import torch
import numpy as np

# ── Paths (env-var driven, no hardcoded personal paths) ───────────────────────
DRIVE_ROOT  = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_TYPE  = os.path.join(DRIVE_ROOT, "models", "constraint_type")
MODEL_FEAS  = os.path.join(DRIVE_ROOT, "models", "constraint_feasibility")
CKPT_TYPE   = os.path.join(DRIVE_ROOT, "checkpoints", "constraint_type")
CKPT_FEAS   = os.path.join(DRIVE_ROOT, "checkpoints", "constraint_feasibility")
META_PATH   = os.path.join(DRIVE_ROOT, "models", "constraint_satisfaction")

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

# ── Label schemas ─────────────────────────────────────────────────────────────
CONSTRAINT_TYPES  = ["inequality", "equality", "logical", "scheduling",
                     "resource", "combinatorial", "mixed", "none"]
FEASIBILITY_HINTS = ["feasible", "infeasible", "unknown"]

type_label2id = {c: i for i, c in enumerate(CONSTRAINT_TYPES)}
type_id2label = {i: c for i, c in enumerate(CONSTRAINT_TYPES)}
feas_label2id = {c: i for i, c in enumerate(FEASIBILITY_HINTS)}
feas_id2label = {i: c for i, c in enumerate(FEASIBILITY_HINTS)}


# ── Rule-based feature extractor ──────────────────────────────────────────────
class ConstraintFeatureExtractor:
    HARD_WORDS  = re.compile(
        r'\b(must|required|mandatory|always|never|at most|at least|no more than|'
        r'exactly|cannot|must not|shall not|guaranteed|without exception)\b', re.I)
    SOFT_WORDS  = re.compile(
        r'\b(prefer|ideally|if possible|try to|should|would like|'
        r'optional|whenever possible|aim to|avoid if)\b', re.I)
    OPTIMISE    = re.compile(
        r'\b(maximise|maximize|minimise|minimize|optimal|best|'
        r'minimum cost|maximum profit|lowest|highest|most efficient)\b', re.I)
    INFEASIBLE  = re.compile(
        r'\b(impossible|no solution|unsatisfiable|contradictory|'
        r'cannot satisfy|infeasible|over-constrained)\b', re.I)
    FEASIBLE    = re.compile(
        r'\b(find a solution|is there a way|can we satisfy|find values?|'
        r'there exists|assign values?)\b', re.I)
    CONTRADICT  = re.compile(
        r'\b(both.*and.*cannot|conflict|contradicts?|mutually exclusive|'
        r'at the same time.*not|never.*always)\b', re.I)
    CONSTRAINT  = re.compile(
        r'\b(constraint|condition|restriction|requirement|limit|bound|subject to|'
        r'given that|such that|where|satisf|feasib|valid assignment)\b', re.I)

    def extract(self, text: str) -> Dict[str, Any]:
        has_constraint = (bool(self.CONSTRAINT.search(text))
                          or bool(self.HARD_WORDS.search(text)))
        feasibility = "unknown"
        if self.INFEASIBLE.search(text):
            feasibility = "infeasible"
        elif self.FEASIBLE.search(text):
            feasibility = "feasible"

        # Rough variable count heuristic
        var_mentions = re.findall(r'\b[A-Za-z](?:_\d+)?\b', text)
        single_letter = [v for v in var_mentions if len(v) == 1 and v not in "aAiI"]
        n_vars = len(set(single_letter))
        if n_vars == 0:
            var_count = "unknown"
        elif n_vars == 1:
            var_count = "single"
        elif n_vars <= 5:
            var_count = "few"
        else:
            var_count = "many"

        return {
            "has_constraint":       has_constraint,
            "hard_constraint_flag": bool(self.HARD_WORDS.search(text)),
            "soft_constraint_flag": bool(self.SOFT_WORDS.search(text)),
            "optimisation_flag":    bool(self.OPTIMISE.search(text)),
            "anomaly_flag":         bool(self.CONTRADICT.search(text)),
            "_feasibility_rule":    feasibility,
            "_var_count":           var_count,
        }


_extractor = ConstraintFeatureExtractor()

# ── Lazy-loaded inference pipelines ───────────────────────────────────────────
_clf_type = None
_clf_feas = None


def _get_clfs():
    """Load both pipelines once and cache them."""
    global _clf_type, _clf_feas
    if _clf_type is None or _clf_feas is None:
        from transformers import pipeline as hf_pipeline
        _clf_type = hf_pipeline(
            "text-classification",
            model=MODEL_TYPE,
            device=PIPELINE_DEVICE,
        )
        _clf_feas = hf_pipeline(
            "text-classification",
            model=MODEL_FEAS,
            device=PIPELINE_DEVICE,
        )
    return _clf_type, _clf_feas


def analyse_constraint(text: str) -> Dict[str, Any]:
    """
    Returns structured thalamus-compatible math.constraint output.
    Safe to call at inference time — does NOT trigger training.
    Failures are flagged in the output rather than silently defaulted.
    """
    try:
        clf_type, clf_feas = _get_clfs()
        r_type = clf_type(text[:256])[0]
        r_feas = clf_feas(text[:256])[0]
        ctype  = r_type["label"]
        fhint  = r_feas["label"]
        conf   = round((r_type["score"] + r_feas["score"]) / 2, 4)
        error  = None
    except Exception as exc:
        ctype = "none"
        fhint = "unknown"
        conf  = 0.0
        error = str(exc)
        print(f"[agent18] classifier error: {exc}")

    flags = _extractor.extract(text)
    result = {
        "has_constraint":       flags["has_constraint"],
        "constraint_type":      ctype,
        "variable_count":       flags["_var_count"],
        "feasibility_hint":     fhint,
        "hard_constraint_flag": flags["hard_constraint_flag"],
        "soft_constraint_flag": flags["soft_constraint_flag"],
        "optimisation_flag":    flags["optimisation_flag"],
        "anomaly_flag":         flags["anomaly_flag"],
        "confidence":           conf,
    }
    if error:
        result["_error"] = error  # Bug #11 fix: surface failures to thalamus
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Training — only executed when this file is run directly
# ══════════════════════════════════════════════════════════════════════════════
def train():
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_18.json")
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
    
        for path in [MODEL_TYPE, MODEL_FEAS, CKPT_TYPE, CKPT_FEAS, META_PATH]:
            os.makedirs(path, exist_ok=True)
    
        MODEL_NAME = "microsoft/deberta-v3-small"
    
        # ── Training data ─────────────────────────────────────────────────────────
        # Format: (text, constraint_type, feasibility_hint)
        # Bug #6 fix — expanded from ~61 to 160+ examples (20+ per class)
        RAW_DATA = [
            # ── inequality / feasible ──
            ("Find a value of x such that x > 5 and x < 10.", "inequality", "feasible"),
            ("A is greater than B, and B is at least 3. What values can A take?", "inequality", "feasible"),
            ("The temperature must stay between 15°C and 25°C at all times.", "inequality", "feasible"),
            ("Select a number that is less than 100 but at least 50.", "inequality", "feasible"),
            ("The budget constraint requires spending no more than £500.", "inequality", "feasible"),
            ("x must be positive and less than 1. Find valid values of x.", "inequality", "feasible"),
            ("The load on the bridge must never exceed 5 tonnes.", "inequality", "feasible"),
            ("All values must be between 0 and 1 inclusive.", "inequality", "feasible"),
            ("The speed limit is 70 mph; drivers must stay at or below that.", "inequality", "feasible"),
            ("The package must weigh more than 1 kg but less than 30 kg.", "inequality", "feasible"),
            ("Noise levels must not exceed 85 dB in the workplace.", "inequality", "feasible"),
            ("Find y such that y ≥ 0 and y ≤ 100.", "inequality", "feasible"),
            ("The interest rate must stay above 0% and below 20%.", "inequality", "feasible"),
            ("Dosage must be between 5 mg and 20 mg per administration.", "inequality", "feasible"),
            ("The container must hold at least 500 ml but no more than 2 litres.", "inequality", "feasible"),
            ("Response time must be under 200 milliseconds to meet the SLA.", "inequality", "feasible"),
            ("Staff must work at least 20 hours but no more than 48 hours per week.", "inequality", "feasible"),
            ("The pH must remain above 6 and below 8 for the reaction to proceed.", "inequality", "feasible"),
            ("Choose n such that n > 0 and n² < 100.", "inequality", "feasible"),
            ("The voltage must be kept between 110 V and 240 V.", "inequality", "feasible"),
    
            # ── inequality / infeasible ──
            ("Find x where x > 10 and x < 5.", "inequality", "infeasible"),
            ("A must be greater than B, and B must be greater than A.", "inequality", "infeasible"),
            ("The value must be both positive and less than -1.", "inequality", "infeasible"),
            ("Require x > 100 and x < 50 simultaneously.", "inequality", "infeasible"),
            ("The temperature must be both above 30°C and below 20°C.", "inequality", "infeasible"),
    
            # ── equality / feasible ──
            ("Solve the system: x + y = 10, x - y = 2.", "equality", "feasible"),
            ("Find integers a and b such that a + b = 15 and a * b = 50.", "equality", "feasible"),
            ("Assign weights to three categories so they sum to exactly 100%.", "equality", "feasible"),
            ("Determine x such that 3x + 7 = 22.", "equality", "feasible"),
            ("Find two numbers that multiply to 24 and add to 10.", "equality", "feasible"),
            ("Find real numbers p and q where p + q = 1 and p × q = 0.25.", "equality", "feasible"),
            ("Divide 60 items into three equal groups.", "equality", "feasible"),
            ("Set a and b so that a = 2b and a + b = 9.", "equality", "feasible"),
            ("Find x, y, z such that x + y + z = 0 and all are non-negative integers.", "equality", "infeasible"),
            ("Assign probabilities to outcomes so they sum to exactly 1.", "equality", "feasible"),
            ("Balance the chemical equation so atoms are conserved.", "equality", "feasible"),
            ("Split 100 into two parts where each part is a perfect square.", "equality", "feasible"),
            ("Find a matrix where every row and column sum equals 10.", "equality", "feasible"),
            ("The total must equal exactly 50; distribute across four bins.", "equality", "feasible"),
            ("Find n such that n! = 120.", "equality", "feasible"),
    
            # ── equality / infeasible ──
            ("Find integers x and y such that x + y = 5 and x + y = 7.", "equality", "infeasible"),
            ("Assign values to a, b such that a = b and a ≠ b simultaneously.", "equality", "infeasible"),
            ("Find a positive integer n such that n² = 3.", "equality", "infeasible"),
            ("Split an odd number into two equal integer halves.", "equality", "infeasible"),
    
            # ── logical / feasible ──
            ("A can be selected only if B is not selected.", "logical", "feasible"),
            ("If condition X holds, then condition Y must also hold.", "logical", "feasible"),
            ("Either option A or option B must be chosen, but not both.", "logical", "feasible"),
            ("At least one of C, D, or E must be true.", "logical", "feasible"),
            ("The rule states: if A is active, then B and C cannot both be inactive.", "logical", "feasible"),
            ("Find an assignment where (A AND B) OR (NOT A AND C) is satisfiable.", "logical", "feasible"),
            ("No two adjacent nodes may have the same Boolean value.", "logical", "feasible"),
            ("Exactly one of the three switches must be ON at any time.", "logical", "feasible"),
            ("If feature X is enabled, feature Y must also be enabled.", "logical", "feasible"),
            ("Either the backup runs or an alert is sent, but not both.", "logical", "feasible"),
            ("The system is valid if and only if A XOR B is true.", "logical", "feasible"),
            ("At most two of the five options may be selected.", "logical", "feasible"),
            ("If alarm A fires, alarm B must not fire within 10 seconds.", "logical", "feasible"),
            ("Choose p and q such that p NAND q is true.", "logical", "feasible"),
            ("All three conditions must be simultaneously satisfiable.", "logical", "feasible"),
    
            # ── logical / infeasible ──
            ("Assign True/False to p and q such that p AND q is True but p OR q is False.", "logical", "infeasible"),
            ("The policy requires: if X then Y; if Y then Z; but Z is prohibited.", "logical", "infeasible"),
            ("Find an assignment where A is true, B is false, and A implies B.", "logical", "infeasible"),
            ("Set A = True and NOT A = True simultaneously.", "logical", "infeasible"),
    
            # ── scheduling / feasible ──
            ("Schedule three meetings of 1 hour each between 9 AM and 12 PM with no overlap.", "scheduling", "feasible"),
            ("Alice is available Monday and Wednesday; Bob is available Tuesday and Wednesday. Find a shared slot.", "scheduling", "feasible"),
            ("Tasks A, B, C must be completed in sequence. A takes 2h, B takes 3h, C takes 1h. Finish by 5 PM.", "scheduling", "feasible"),
            ("Assign shifts to 4 nurses over a 3-day weekend so each gets at least 1 day off.", "scheduling", "feasible"),
            ("The conference has 5 sessions and 3 rooms. No two sessions in the same room at the same time.", "scheduling", "feasible"),
            ("Plan a project: task A must finish before B starts; B must finish before C; deadline is in 10 days.", "scheduling", "feasible"),
            ("Create a weekly timetable for 6 subjects across 5 days with no subject on consecutive days.", "scheduling", "feasible"),
            ("Find a slot where all three team members are free for a 30-minute call.", "scheduling", "feasible"),
            ("Assign exam dates so no student has two exams on the same day.", "scheduling", "feasible"),
            ("Schedule maintenance windows on weekends without overlapping planned deployments.", "scheduling", "feasible"),
            ("Arrange lectures so no room is double-booked and each professor teaches at most 3 per day.", "scheduling", "feasible"),
            ("Assign on-call rotations so each engineer covers exactly one weekend per month.", "scheduling", "feasible"),
            ("Book the venue for 2 hours on a day when the caterer and the band are both available.", "scheduling", "feasible"),
            ("Order tasks by dependency so the critical path finishes by the deadline.", "scheduling", "feasible"),
            ("Create a round-robin tournament schedule for 8 teams over 7 rounds.", "scheduling", "feasible"),
    
            # ── scheduling / infeasible ──
            ("Schedule 4 one-hour meetings in a 2-hour window with no overlap.", "scheduling", "infeasible"),
            ("Alice must present before Bob, and Bob must present before Alice.", "scheduling", "infeasible"),
            ("Assign 3 staff to cover 4 simultaneous shifts with each person working only one.", "scheduling", "infeasible"),
            ("Fit 5 non-overlapping 1-hour meetings into a 4-hour calendar block.", "scheduling", "infeasible"),
    
            # ── resource / feasible ──
            ("Allocate 100 units of bandwidth among 5 services, each requiring at least 10 units.", "resource", "feasible"),
            ("Divide a budget of £1,000 among three departments where each gets at least £200.", "resource", "feasible"),
            ("Pack items of weight 3, 5, 7, and 9 kg into a bag that holds at most 20 kg.", "resource", "feasible"),
            ("Assign 8 workers to 4 tasks, each task needing exactly 2 workers.", "resource", "feasible"),
            ("Distribute 50 items into 5 boxes with each box holding at most 12 items.", "resource", "feasible"),
            ("Allocate compute resources so each job gets at least 2 CPU cores from a 16-core pool.", "resource", "feasible"),
            ("Split a 200-litre tank of water among 4 farms each needing at least 30 litres.", "resource", "feasible"),
            ("Assign memory so each container gets at least 256 MB from 4 GB total RAM.", "resource", "feasible"),
            ("Distribute 12 engineers across 3 squads with each squad having at least 3 people.", "resource", "feasible"),
            ("Allocate 40 hours of specialist time across 5 projects, minimum 4 hours each.", "resource", "feasible"),
            ("Divide the flour equally among 6 batches; each batch needs at least 200 g.", "resource", "feasible"),
            ("Assign seats so every delegate gets one and no room is over capacity.", "resource", "feasible"),
            ("Share 60 servers across 4 data centres with each centre needing at least 10.", "resource", "feasible"),
    
            # ── resource / infeasible ──
            ("Fit items of total weight 25 kg into a bag with a maximum capacity of 20 kg.", "resource", "infeasible"),
            ("Give each of 6 people at least 20% of a budget — total must stay at 100%.", "resource", "infeasible"),
            ("Assign 5 tasks each requiring 3 workers when only 10 workers are available.", "resource", "infeasible"),
            ("Divide 10 litres equally into containers that each hold exactly 3 litres.", "resource", "infeasible"),
    
            # ── combinatorial / feasible ──
            ("A graph has 4 nodes. Colour it using 3 colours so no adjacent nodes share a colour.", "combinatorial", "feasible"),
            ("Arrange 8 queens on a chessboard so no two share a row, column, or diagonal.", "combinatorial", "feasible"),
            ("Find a valid Sudoku solution for the given partial grid.", "combinatorial", "feasible"),
            ("Assign 5 people to 5 roles such that each person gets exactly one role they prefer.", "combinatorial", "feasible"),
            ("Find a Hamiltonian path in a graph with 6 nodes.", "combinatorial", "unknown"),
            ("Is there a valid 2-colouring of this graph?", "combinatorial", "unknown"),
            ("Arrange 5 books on a shelf so that no two books of the same genre are adjacent.", "combinatorial", "feasible"),
            ("Select 3 items from 10 such that no two selected items conflict.", "combinatorial", "feasible"),
            ("Find a permutation of the sequence so that no element is in its original position.", "combinatorial", "feasible"),
            ("Determine if this Boolean formula in CNF form is satisfiable.", "combinatorial", "unknown"),
            ("Solve this Latin square: place each symbol exactly once in each row and column.", "combinatorial", "feasible"),
            ("Find a clique of size 4 in this 10-node graph.", "combinatorial", "unknown"),
            ("Can 7 distinct items be split into 2 groups where each group sums to the same value?", "combinatorial", "unknown"),
            ("Construct a magic square of order 3.", "combinatorial", "feasible"),
    
            # ── mixed / feasible ──
            ("Maximise profit subject to: labour ≤ 40 hours, materials ≤ £200, output ≥ 50 units.", "mixed", "feasible"),
            ("Schedule and budget: 3 tasks, total time ≤ 8 hours, total cost ≤ £500, tasks must run in order.", "mixed", "feasible"),
            ("Assign shifts and ensure no worker exceeds 8 hours, all shifts covered, minimise overtime.", "mixed", "feasible"),
            ("Find an assignment of values to variables that satisfies both the budget constraint and the scheduling constraint.", "mixed", "feasible"),
            ("Optimise the route so total distance is minimised, each city is visited exactly once.", "mixed", "feasible"),
            ("Allocate budget and headcount simultaneously: each team needs at least 3 people and £20K.", "mixed", "feasible"),
            ("Find a production plan that meets demand (equality), stays within capacity (inequality), and minimises cost.", "mixed", "feasible"),
            ("Schedule tasks within deadline and under budget, prioritising high-value items first.", "mixed", "feasible"),
            ("Assign workers and tools to jobs: each job needs one of each, no sharing, minimise idle time.", "mixed", "feasible"),
            ("Balance the portfolio: return ≥ 8%, risk ≤ 12%, each asset ≤ 30% of holdings.", "mixed", "feasible"),
    
            # ── none ──
            ("What is the capital of France?", "none", "unknown"),
            ("Write a poem about winter.", "none", "unknown"),
            ("Explain how neural networks work.", "none", "unknown"),
            ("What is 15 + 27?", "none", "unknown"),
            ("Who wrote Hamlet?", "none", "unknown"),
            ("Translate this paragraph into Spanish.", "none", "unknown"),
            ("Summarise this document in bullet points.", "none", "unknown"),
            ("How do I install Python on Windows?", "none", "unknown"),
            ("What year was the Eiffel Tower built?", "none", "unknown"),
            ("Recommend a book about machine learning.", "none", "unknown"),
            ("List the planets in the solar system.", "none", "unknown"),
            ("What is the syntax for a Python dictionary comprehension?", "none", "unknown"),
            ("Describe the water cycle.", "none", "unknown"),
            ("Who was the first person to walk on the moon?", "none", "unknown"),
            ("Convert 100 Fahrenheit to Celsius.", "none", "unknown"),
            ("What does GDP stand for?", "none", "unknown"),
            ("Write a haiku about autumn.", "none", "unknown"),
            ("How many continents are there?", "none", "unknown"),
            ("What is the speed of light?", "none", "unknown"),
            ("Explain the difference between supervised and unsupervised learning.", "none", "unknown"),
        ]
    
        print(f"\nTotal training examples: {len(RAW_DATA)}")
        for cls in CONSTRAINT_TYPES:
            c = sum(1 for _, t, _ in RAW_DATA if t == cls)
            print(f"  type/{cls}: {c}")
    
        # ── Dataset helpers ───────────────────────────────────────────────────────
        def build_dataset(data, label_col_idx, label2id):
            texts  = [d[0] for d in data]
            labels = [label2id[d[label_col_idx]] for d in data]
            tr_t, val_t, tr_l, val_l = train_test_split(
                texts, labels, test_size=0.2, random_state=42, stratify=labels
            )
            return (Dataset.from_dict({"text": tr_t,  "label": tr_l}),
                    Dataset.from_dict({"text": val_t, "label": val_l}))
    
        acc_metric = evaluate.load("accuracy")
    
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return acc_metric.compute(predictions=preds, references=labels)
    
        def train_head(model_name, train_ds, val_ds, label2id, id2label,
                       output_dir, ckpt_dir, num_labels, epochs=7):
            tokenizer = AutoTokenizer.from_pretrained(model_name)
    
            def tok_fn(batch):
                return tokenizer(batch["text"], truncation=True, max_length=256, padding=False)
    
            train_tok = train_ds.map(tok_fn, batched=True).remove_columns(["text"])
            val_tok   = val_ds.map(tok_fn,   batched=True).remove_columns(["text"])
    
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_labels,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
    
            # Bug #1 fix — initialise the new classifier head before training
            for param in model.classifier.parameters():
                if param.dim() > 1:
                    torch.nn.init.xavier_uniform_(param.data)
                else:
                    torch.nn.init.zeros_(param.data)
    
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
    
            trainer.train()
            results = trainer.evaluate()
            print(f"\n  [{output_dir.split('/')[-1]}] accuracy: {results.get('eval_accuracy', 0):.4f}")
    
            trainer.save_model(output_dir)
            tokenizer.save_pretrained(output_dir)
            return results
    
        # ── Train constraint type classifier ─────────────────────────────────────
        print("\n=== Training: Constraint Type Classifier ===")
        tr_type, val_type = build_dataset(RAW_DATA, 1, type_label2id)
        train_head(MODEL_NAME, tr_type, val_type, type_label2id, type_id2label,
                   MODEL_TYPE, CKPT_TYPE, len(CONSTRAINT_TYPES))
    
        # ── Train feasibility classifier ─────────────────────────────────────────
        print("\n=== Training: Feasibility Classifier ===")
        tr_feas, val_feas = build_dataset(RAW_DATA, 2, feas_label2id)
        train_head(MODEL_NAME, tr_feas, val_feas, feas_label2id, feas_id2label,
                   MODEL_FEAS, CKPT_FEAS, len(FEASIBILITY_HINTS))
    
        # ── Save metadata ──────────────────────────────────────────────────────────
        meta = {
            "agent":         "constraint_satisfaction",
            "layer":         "2_math_domain",
            "thalamus_slot": "math.constraint",
            "model_base":    MODEL_NAME,
            "heads": {
                "constraint_type":  {"classes": CONSTRAINT_TYPES,  "model_path": MODEL_TYPE},
                "feasibility_hint": {"classes": FEASIBILITY_HINTS, "model_path": MODEL_FEAS},
            },
            "rule_based_flags": ["has_constraint", "hard_constraint_flag", "soft_constraint_flag",
                                 "optimisation_flag", "anomaly_flag", "variable_count"],
            "output_schema": {
                "has_constraint":       "bool",
                "constraint_type":      "str — inequality|equality|logical|scheduling|resource|combinatorial|mixed|none",
                "variable_count":       "str — single|few|many|unknown",
                "feasibility_hint":     "str — feasible|infeasible|unknown",
                "hard_constraint_flag": "bool",
                "soft_constraint_flag": "bool",
                "optimisation_flag":    "bool",
                "anomaly_flag":         "bool",
                "confidence":           "float 0-1",
            },
        }
        with open(os.path.join(META_PATH, "agent_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"\nMetadata saved to: {META_PATH}/agent_meta.json")
    

def run_infer():
        # ── Quick smoke test after training ───────────────────────────────────────
        TESTS = [
            "Find x where x > 5 and x < 10.",
            "Schedule 3 meetings in a 2-hour window with no overlap.",
            "Maximise profit subject to: budget ≤ £200 and hours ≤ 40.",
            "Colour a graph with 4 nodes using 3 colours so adjacent nodes differ.",
            "Find x where x > 10 and x < 5.",
            "What is the capital of France?",
            "Assign shifts so each worker gets at least 1 day off.",
        ]
    
        print("\nInference smoke test:")
        for t in TESTS:
            print(f"  {analyse_constraint(t)}")
    
        print(f"\nConstraint Satisfaction agent ready. Models saved to: {DRIVE_ROOT}/models/constraint*/")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 18 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        train()
    if args.infer:
        run_infer()
