#!/usr/bin/env python3
"""
HSI MVP — Agent 15: Math Domain Router
Layer 2, Mathematics & Formal Reasoning Domain — ROUTER
------------------------------------------------------------
Aggregates outputs from all Math Domain subagents and routes the
compressed, structured result to the thalamus.
Output slot: math (top-level, writes all math.* sub-slots)

Feeds from:
  Agent 11  Arithmetic             → math.arithmetic
  Agent 12  Symbolic Algebra       → math.algebra
  Agent 13  Statistics/Probability → math.statistics
  Agent 14  Logic                  → math.logic

The router takes structured JSON outputs from agents 11–14,
serialises them as a compact string, and learns to:
  (a) assign a DOMAIN TYPE  (arithmetic|algebra|statistics|logic|multi_domain|none)
  (b) assign a COMPLEXITY   (low|medium|high)
  (c) flag PFC salience and dominant sub-signal

Training:
  python hsi_mvp_15_math_domain_router.py

Inference (import):
  from hsi_mvp_15_math_domain_router import route_math
  result = route_math(arith=..., alg=..., stat=..., logic=...)

Saves to: $HSI_DRIVE_ROOT/models/math_domain_router/
"""

import os
import json
import re
from typing import Dict, Any, Optional

import torch
import numpy as np

# ── Paths (env-var driven, no hardcoded personal paths) ───────────────────────
DRIVE_ROOT = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_DOM  = os.path.join(DRIVE_ROOT, "models", "math_router_domain")
MODEL_COMP = os.path.join(DRIVE_ROOT, "models", "math_router_complexity")
CKPT_DOM   = os.path.join(DRIVE_ROOT, "checkpoints", "math_router_domain")
CKPT_COMP  = os.path.join(DRIVE_ROOT, "checkpoints", "math_router_complexity")
META_PATH  = os.path.join(DRIVE_ROOT, "models", "math_domain_router")

# ── Device (MPS → CUDA → CPU) ─────────────────────────────────────────────────
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

PIPELINE_DEVICE: Any = -1
if torch.cuda.is_available():
    PIPELINE_DEVICE = 0
elif torch.backends.mps.is_available():
    PIPELINE_DEVICE = "mps"

print(f"Device: {DEVICE}")

# ── Label schemas ─────────────────────────────────────────────────────────────
DOMAIN_TYPES     = ["arithmetic", "algebra", "statistics", "logic", "multi_domain", "none"]
COMPLEXITY_TYPES = ["low", "medium", "high"]

dom_label2id  = {c: i for i, c in enumerate(DOMAIN_TYPES)}
dom_id2label  = {i: c for i, c in enumerate(DOMAIN_TYPES)}
comp_label2id = {c: i for i, c in enumerate(COMPLEXITY_TYPES)}
comp_id2label = {i: c for i, c in enumerate(COMPLEXITY_TYPES)}


# ── Structured output serialiser ──────────────────────────────────────────────
def serialise_subagent_outputs(
    arith: Optional[Dict] = None,
    alg:   Optional[Dict] = None,
    stat:  Optional[Dict] = None,
    logic: Optional[Dict] = None,
) -> str:
    """
    Serialises outputs from agents 11-14 into a compact, router-readable string.
    Mirrors what the router will receive in production.
    """
    parts = []
    if arith:
        parts.append(
            f"arith:[has={arith.get('has_arithmetic', False)} "
            f"op={arith.get('operation_type', 'none')} "
            f"operand={arith.get('operand_type', 'none')} "
            f"overflow={arith.get('overflow_risk', False)} "
            f"conf={arith.get('confidence', 0.0):.2f}]"
        )
    if alg:
        parts.append(
            f"alg:[has={alg.get('has_algebra', False)} "
            f"type={alg.get('algebra_type', 'none')} "
            f"vars={alg.get('variable_count', 'zero')} "
            f"quad={alg.get('is_quadratic', False)} "
            f"conf={alg.get('confidence', 0.0):.2f}]"
        )
    if stat:
        parts.append(
            f"stat:[has={stat.get('has_statistics', False)} "
            f"type={stat.get('stat_type', 'none')} "
            f"data={stat.get('data_present', False)} "
            f"uncertain={stat.get('uncertainty_present', False)} "
            f"conf={stat.get('confidence', 0.0):.2f}]"
        )
    if logic:
        parts.append(
            f"logic:[has={logic.get('has_logic', False)} "
            f"type={logic.get('logic_type', 'none')} "
            f"proof={logic.get('proof_required', False)} "
            f"contradiction={logic.get('contradiction_flag', False)} "
            f"conf={logic.get('confidence', 0.0):.2f}]"
        )
    return " | ".join(parts) if parts else "no_math_signal"


# ── Rule-based fallback ───────────────────────────────────────────────────────
class MathRouterFallback:
    """
    Deterministic fallback layer beneath the neural router.
    Fires when neural router confidence is below threshold or schema fails.
    """
    THRESHOLD = 0.55

    ARITH_RE = re.compile(r"arith:\[has=True", re.I)
    ALG_RE   = re.compile(r"alg:\[has=True", re.I)
    STAT_RE  = re.compile(r"stat:\[has=True", re.I)
    LOGIC_RE = re.compile(r"logic:\[has=True", re.I)

    def route(self, serialised: str, neural_label: str, neural_conf: float) -> Dict[str, Any]:
        if neural_conf >= self.THRESHOLD:
            return {"domain_type": neural_label, "source": "neural",
                    "domain_confidence": neural_conf}

        active = {
            "arithmetic": bool(self.ARITH_RE.search(serialised)),
            "algebra":    bool(self.ALG_RE.search(serialised)),
            "statistics": bool(self.STAT_RE.search(serialised)),
            "logic":      bool(self.LOGIC_RE.search(serialised)),
        }
        n_active = sum(active.values())

        if n_active == 0:
            domain = "none"
        elif n_active == 1:
            domain = next(k for k, v in active.items() if v)
        else:
            domain = "multi_domain"

        return {"domain_type": domain, "source": "fallback", "domain_confidence": 0.5}


_fallback = MathRouterFallback()

# ── Lazy-loaded inference pipelines ──────────────────────────────────────────
_clf_dom  = None
_clf_comp = None

def _get_clf_dom():
    global _clf_dom
    if _clf_dom is None:
        from transformers import pipeline as hf_pipeline
        _clf_dom = hf_pipeline("text-classification", model=MODEL_DOM,
                               device=PIPELINE_DEVICE)
    return _clf_dom

def _get_clf_comp():
    global _clf_comp
    if _clf_comp is None:
        from transformers import pipeline as hf_pipeline
        _clf_comp = hf_pipeline("text-classification", model=MODEL_COMP,
                                device=PIPELINE_DEVICE)
    return _clf_comp


def route_math(
    arith: Optional[Dict] = None,
    alg:   Optional[Dict] = None,
    stat:  Optional[Dict] = None,
    logic: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Full structured output for the thalamus math slot.
    Takes structured outputs from agents 11-14 as input.
    Safe to call at inference time — does NOT trigger training.
    """
    serialised = serialise_subagent_outputs(arith, alg, stat, logic)

    try:
        r_dom  = _get_clf_dom()(serialised[:512])[0]
        r_comp = _get_clf_comp()(serialised[:512])[0]
    except Exception as exc:
        print(f"[agent15] classifier error: {exc}")
        r_dom  = {"label": "none",  "score": 0.0}
        r_comp = {"label": "low",   "score": 0.0}

    route = _fallback.route(serialised, r_dom["label"], r_dom["score"])

    sigs = {
        "arithmetic": arith.get("confidence", 0.0) if arith and arith.get("has_arithmetic") else 0.0,
        "algebra":    alg.get("confidence", 0.0)   if alg   and alg.get("has_algebra")     else 0.0,
        "statistics": stat.get("confidence", 0.0)  if stat  and stat.get("has_statistics") else 0.0,
        "logic":      logic.get("confidence", 0.0) if logic and logic.get("has_logic")     else 0.0,
    }
    dominant = max(sigs, key=sigs.get) if any(v > 0 for v in sigs.values()) else "none"
    n_active = sum(1 for v in sigs.values() if v > 0.7)

    return {
        "domain_type":           route["domain_type"],
        "domain_confidence":     round(route["domain_confidence"], 4),
        "complexity":            r_comp["label"],
        "complexity_confidence": round(r_comp["score"], 4),
        "pfc_salience":          route["domain_type"] != "none",
        "dominant_signal":       dominant,
        "anomaly_flag":          n_active > 2,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Training — only executed when this file is run directly
# ══════════════════════════════════════════════════════════════════════════════
def train():
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_15.json")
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
    
        for path in [MODEL_DOM, MODEL_COMP, CKPT_DOM, CKPT_COMP, META_PATH]:
            os.makedirs(path, exist_ok=True)
    
        MODEL_NAME = "microsoft/deberta-v3-small"
    
        # ── Synthetic subagent output builders ───────────────────────────────────
        def _a(op, operand, conf=0.92):
            return {"has_arithmetic": True, "operation_type": op,
                    "operand_type": operand, "overflow_risk": False,
                    "unit_mismatch_flag": False, "result_present": False, "confidence": conf}
    
        def _a_none():
            return {"has_arithmetic": False, "operation_type": "none",
                    "operand_type": "none", "overflow_risk": False,
                    "unit_mismatch_flag": False, "result_present": False, "confidence": 0.95}
    
        def _alg(atype, vars_, quad=False, conf=0.91):
            return {"has_algebra": True, "algebra_type": atype,
                    "variable_count": vars_, "is_linear": not quad,
                    "is_quadratic": quad, "needs_simplification": False,
                    "has_solution": False, "confidence": conf}
    
        def _alg_none():
            return {"has_algebra": False, "algebra_type": "none",
                    "variable_count": "zero", "is_linear": False,
                    "is_quadratic": False, "needs_simplification": False,
                    "has_solution": False, "confidence": 0.93}
    
        def _s(stype, data=False, conf=0.90):
            return {"has_statistics": True, "stat_type": stype,
                    "data_present": data, "uncertainty_present": False,
                    "is_bayesian": False, "visualisation_needed": False, "confidence": conf}
    
        def _s_none():
            return {"has_statistics": False, "stat_type": "none",
                    "data_present": False, "uncertainty_present": False,
                    "is_bayesian": False, "visualisation_needed": False, "confidence": 0.94}
    
        def _l(ltype, proof=False, conf=0.91):
            # Valid logic types (must match agent 14's LOGIC_TYPES):
            # propositional | predicate | deductive | inductive | abductive | fallacy | none
            return {"has_logic": True, "logic_type": ltype,
                    "has_negation": False, "has_quantifier": False,
                    "contradiction_flag": False, "proof_required": proof,
                    "truth_value_present": False, "confidence": conf}
    
        def _l_none():
            return {"has_logic": False, "logic_type": "none",
                    "has_negation": False, "has_quantifier": False,
                    "contradiction_flag": False, "proof_required": False,
                    "truth_value_present": False, "confidence": 0.95}
    
        # ── Training data ─────────────────────────────────────────────────────────
        # Each tuple: (serialised_text, domain_type, complexity)
        RAW_DATA = []
    
        # arithmetic only
        _arith_cases = [
            (_a("addition",       "integer"),           "arithmetic", "low"),
            (_a("subtraction",    "integer"),           "arithmetic", "low"),
            (_a("multiplication", "integer"),           "arithmetic", "low"),
            (_a("division",       "integer"),           "arithmetic", "low"),
            (_a("exponentiation", "integer"),           "arithmetic", "medium"),
            (_a("mixed",          "integer"),           "arithmetic", "medium"),
            (_a("mixed",          "mixed"),             "arithmetic", "medium"),
            (_a("addition",       "currency"),          "arithmetic", "low"),
            (_a("multiplication", "currency"),          "arithmetic", "low"),
            (_a("division",       "percentage"),        "arithmetic", "low"),
            (_a("multiplication", "decimal"),           "arithmetic", "low"),
            (_a("mixed",          "currency"),          "arithmetic", "medium"),
            (_a("exponentiation", "decimal", 0.87),     "arithmetic", "medium"),
            (_a("addition",       "fraction"),          "arithmetic", "low"),
        ]
        for arith, dom, comp in _arith_cases:
            s = serialise_subagent_outputs(arith=arith, alg=_alg_none(),
                                           stat=_s_none(), logic=_l_none())
            RAW_DATA.append((s, dom, comp))
    
        # algebra only
        _alg_cases = [
            (_alg("equation",   "one"),              "algebra", "low"),
            (_alg("equation",   "one",  True),       "algebra", "medium"),
            (_alg("inequality", "one"),              "algebra", "low"),
            (_alg("expression", "one"),              "algebra", "low"),
            (_alg("system",     "multi"),            "algebra", "medium"),
            (_alg("polynomial", "one",  True),       "algebra", "medium"),
            (_alg("function",   "one"),              "algebra", "medium"),
            (_alg("function",   "multi"),            "algebra", "high"),
            (_alg("system",     "multi", False, 0.88), "algebra", "high"),
            (_alg("inequality", "one",  True),       "algebra", "medium"),
            (_alg("expression", "multi"),            "algebra", "medium"),
        ]
        for alg, dom, comp in _alg_cases:
            s = serialise_subagent_outputs(arith=_a_none(), alg=alg,
                                           stat=_s_none(), logic=_l_none())
            RAW_DATA.append((s, dom, comp))
    
        # statistics only
        _stat_cases = [
            (_s("descriptive",  True),        "statistics", "low"),
            (_s("descriptive",  False),       "statistics", "low"),
            (_s("probability",  False),       "statistics", "low"),
            (_s("probability",  False, 0.88), "statistics", "medium"),
            (_s("distribution", False),       "statistics", "medium"),
            (_s("inferential",  True),        "statistics", "medium"),
            (_s("regression",   True),        "statistics", "high"),
            (_s("hypothesis",   True),        "statistics", "medium"),
            (_s("hypothesis",   True, 0.87),  "statistics", "high"),
            (_s("regression",   True, 0.85),  "statistics", "high"),
            (_s("descriptive",  True, 0.93),  "statistics", "low"),
        ]
        for stat, dom, comp in _stat_cases:
            s = serialise_subagent_outputs(arith=_a_none(), alg=_alg_none(),
                                           stat=stat, logic=_l_none())
            RAW_DATA.append((s, dom, comp))
    
        # logic only
        _logic_cases = [
            (_l("propositional"),           "logic", "medium"),
            (_l("predicate",  True),        "logic", "high"),
            (_l("deductive"),               "logic", "low"),
            (_l("inductive"),               "logic", "low"),
            (_l("abductive"),               "logic", "low"),
            (_l("fallacy"),                 "logic", "low"),
            (_l("predicate",  False, 0.88), "logic", "high"),
            (_l("propositional", True),     "logic", "high"),
            (_l("deductive",  True),        "logic", "medium"),
            (_l("fallacy",    False, 0.87), "logic", "low"),
        ]
        for log, dom, comp in _logic_cases:
            s = serialise_subagent_outputs(arith=_a_none(), alg=_alg_none(),
                                           stat=_s_none(), logic=log)
            RAW_DATA.append((s, dom, comp))
    
        # multi-domain
        # Bug fix: replaced invalid _l("hypothesis") with _l("inductive") —
        # "hypothesis" is not in agent 14's LOGIC_TYPES
        _multi_cases = [
            (_a("multiplication", "percentage"), _alg_none(),              _s("descriptive"),        _l_none(),            "multi_domain", "medium"),
            (_a("division", "integer"),          _alg("equation", "one"),  _s_none(),                _l_none(),            "multi_domain", "medium"),
            (_a_none(),                          _alg("function", "one"),  _s("regression", True),   _l_none(),            "multi_domain", "high"),
            (_a_none(),                          _alg("equation", "one"),  _s_none(),                _l("deductive"),      "multi_domain", "high"),
            (_a("addition", "integer"),          _alg_none(),              _s("probability"),         _l_none(),            "multi_domain", "medium"),
            (_a_none(),                          _alg("polynomial","one",True), _s("regression",True), _l_none(),           "multi_domain", "high"),
            (_a("mixed", "mixed"),               _alg("equation", "multi"), _s_none(),               _l_none(),            "multi_domain", "high"),
            (_a_none(),                          _alg_none(),              _s("inferential", True),   _l("inductive"),      "multi_domain", "high"),  # was _l("hypothesis")
            (_a("exponentiation", "decimal"),    _alg_none(),              _s("distribution"),        _l_none(),            "multi_domain", "high"),
            (_a("division", "integer"),          _alg_none(),              _s("descriptive", True),   _l("deductive"),      "multi_domain", "high"),
        ]
        for arith, alg, stat, log, dom, comp in _multi_cases:
            s = serialise_subagent_outputs(arith=arith, alg=alg, stat=stat, logic=log)
            RAW_DATA.append((s, dom, comp))
    
        # none
        for _ in range(14):
            s = serialise_subagent_outputs(
                arith=_a_none(), alg=_alg_none(), stat=_s_none(), logic=_l_none()
            )
            RAW_DATA.append((s, "none", "low"))
    
        print(f"\nTotal training examples: {len(RAW_DATA)}")
        for cls in DOMAIN_TYPES:
            c = sum(1 for _, d, _ in RAW_DATA if d == cls)
            print(f"  {cls}: {c}")
    
        # ── Training helper ───────────────────────────────────────────────────────
        accuracy_metric = evaluate.load("accuracy")
    
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return accuracy_metric.compute(predictions=preds, references=labels)
    
        def train_head(data, label_col, label2id, id2label, model_path, ckpt_path, epochs=7):
            """Train one classification head and save to model_path."""
            texts  = [d[0] for d in data]
            labels = [label2id[d[label_col]] for d in data]
    
            tr_t, val_t, tr_l, val_l = train_test_split(
                texts, labels, test_size=0.2, random_state=42, stratify=labels
            )
    
            tr_ds  = Dataset.from_dict({"text": tr_t,  "label": tr_l})
            val_ds = Dataset.from_dict({"text": val_t, "label": val_l})
    
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
            def tok(batch):
                return tokenizer(batch["text"], truncation=True, max_length=256, padding=False)
    
            tr_tok  = tr_ds.map(tok,  batched=True).remove_columns(["text"])
            val_tok = val_ds.map(tok, batched=True).remove_columns(["text"])
    
            model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME,
                num_labels=len(label2id),
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
    
            # Bug #1 fix — initialise new classifier head before training
            for param in model.classifier.parameters():
                if param.dim() > 1:
                    torch.nn.init.xavier_uniform_(param.data)
                else:
                    torch.nn.init.zeros_(param.data)
    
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
                train_dataset=tr_tok,
                eval_dataset=val_tok,
                data_collator=DataCollatorWithPadding(tokenizer),
                compute_metrics=compute_metrics,
            )
    
            trainer.train()
            results = trainer.evaluate()
            print(f"\n  [{model_path.split('/')[-1]}] accuracy: "
                  f"{results.get('eval_accuracy', 0):.4f}")
            trainer.save_model(model_path)
            tokenizer.save_pretrained(model_path)
            return results
    
        # ── Train both heads ──────────────────────────────────────────────────────
        print("\n=== Training: Domain Type Head ===")
        train_head(RAW_DATA, 1, dom_label2id, dom_id2label, MODEL_DOM, CKPT_DOM)
    
        print("\n=== Training: Complexity Head ===")
        train_head(RAW_DATA, 2, comp_label2id, comp_id2label, MODEL_COMP, CKPT_COMP)
    
        # ── Save metadata ─────────────────────────────────────────────────────────
        meta = {
            "agent":         "math_domain_router",
            "layer":         "2_math_domain",
            "thalamus_slot": "math",
            "model_base":    MODEL_NAME,
            "feeds_from":    ["arithmetic (11)", "symbolic_algebra (12)",
                              "statistics_probability (13)", "logic (14)"],
            "heads": {
                "domain_type": {
                    "classes":    DOMAIN_TYPES,
                    "model_path": MODEL_DOM,
                },
                "complexity": {
                    "classes":    COMPLEXITY_TYPES,
                    "model_path": MODEL_COMP,
                },
            },
            "rule_based_fallback": {
                "threshold":   MathRouterFallback.THRESHOLD,
                "description": "fires when neural confidence < threshold",
            },
            "output_schema": {
                "domain_type":           "str — arithmetic|algebra|statistics|logic|multi_domain|none",
                "domain_confidence":     "float 0-1",
                "complexity":            "str — low|medium|high",
                "complexity_confidence": "float 0-1",
                "pfc_salience":          "bool — PFC should attend to this math slot",
                "dominant_signal":       "str — arithmetic|algebra|statistics|logic|none",
                "anomaly_flag":          "bool — conflicting signals across subagents",
            },
        }
        os.makedirs(META_PATH, exist_ok=True)
        with open(os.path.join(META_PATH, "agent_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"\nMetadata saved to: {META_PATH}/agent_meta.json")
    

def run_infer():
        # ── Smoke test ────────────────────────────────────────────────────────────
        print("\nInference smoke test (synthetic router inputs):")
    
        test_cases = [
            ("Pure arithmetic",
             _a("addition", "integer"), _alg_none(), _s_none(), _l_none()),
            ("Pure algebra (system)",
             _a_none(), _alg("system", "multi"), _s_none(), _l_none()),
            ("Pure statistics (regression)",
             _a_none(), _alg_none(), _s("regression", True), _l_none()),
            ("Pure logic (predicate, proof)",
             _a_none(), _alg_none(), _s_none(), _l("predicate", True)),
            ("Multi-domain (stats + algebra)",
             _a_none(), _alg("function", "one"), _s("regression", True), _l_none()),
            ("No math signal",
             _a_none(), _alg_none(), _s_none(), _l_none()),
        ]
    
        for label, a, al, s, lo in test_cases:
            result = route_math(arith=a, alg=al, stat=s, logic=lo)
            print(f"\n  [{label}]")
            print(f"    domain={result['domain_type']} ({result['domain_confidence']:.2f}), "
                  f"complexity={result['complexity']}, dominant={result['dominant_signal']}")
    
        print(f"\nMath Domain Router ready.")
        print(f"Models saved to:\n  {MODEL_DOM}\n  {MODEL_COMP}")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 15 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        train()
    if args.infer:
        run_infer()
