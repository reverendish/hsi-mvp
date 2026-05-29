#!/usr/bin/env python3
"""
HSI MVP — Agent 17: Causal Inference
Layer 2, Mathematics & Formal Reasoning Domain
------------------------------------------------------------
Detects and classifies CAUSAL REASONING content in text.
Output slot: math.causal

Receives compressed Layer 1 text output and determines whether the
input involves causal claims, what type of causal relationship is
expressed, and flags confounds, counterfactuals, or weak reasoning.

Outputs (structured):
  has_causal:           bool  — causal/counterfactual content detected
  relation_type:        str   — cause | effect | correlation |
                                counterfactual | prevention | mixed | none
  direction:            str   — forward (A→B) | backward (B←A) |
                                bidirectional | unknown
  confound_flag:        bool  — possible confounding variable mentioned
  counterfactual_flag:  bool  — "if X had / would have" phrasing
  evidence_type:        str   — experimental | observational | anecdotal |
                                theoretical | none
  weak_causal_flag:     bool  — correlation-only language masquerading
                                as causation
  anomaly_flag:         bool  — causal chain is circular or incoherent
  confidence:           float

Architecture: Two DeBERTa-v3-small classifiers (relation_type,
evidence_type) + a rule-based extractor for boolean flags.

Training:
  python hsi_mvp_17_causal_inference.py   # train and save models

Inference (import):
  from hsi_mvp_17_causal_inference import analyse_causal
  result = analyse_causal("Smoking causes lung cancer.")

Saves to: $HSI_DRIVE_ROOT/models/causal_relation_type/
          $HSI_DRIVE_ROOT/models/causal_evidence_type/
"""

import os
import json
import re
from typing import Any, Dict

import torch
import numpy as np

# ── Paths (env-var driven, no hardcoded personal paths) ───────────────────────
DRIVE_ROOT = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_REL  = os.path.join(DRIVE_ROOT, "models", "causal_relation_type")
MODEL_EV   = os.path.join(DRIVE_ROOT, "models", "causal_evidence_type")
CKPT_REL   = os.path.join(DRIVE_ROOT, "checkpoints", "causal_relation_type")
CKPT_EV    = os.path.join(DRIVE_ROOT, "checkpoints", "causal_evidence_type")
META_PATH  = os.path.join(DRIVE_ROOT, "models", "causal_inference")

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
RELATION_TYPES = ["cause", "effect", "correlation", "counterfactual",
                  "prevention", "mixed", "none"]
EVIDENCE_TYPES = ["experimental", "observational", "anecdotal", "theoretical", "none"]

rel_label2id = {c: i for i, c in enumerate(RELATION_TYPES)}
rel_id2label = {i: c for i, c in enumerate(RELATION_TYPES)}
ev_label2id  = {c: i for i, c in enumerate(EVIDENCE_TYPES)}
ev_id2label  = {i: c for i, c in enumerate(EVIDENCE_TYPES)}

# ── Rule-based feature extractor ──────────────────────────────────────────────
class CausalFeatureExtractor:
    CAUSE_WORDS       = re.compile(
        r'\b(causes?|caused by|leads? to|results? in|produces?|triggers?|induces?|'
        r'due to|because|since|therefore|thus|hence|so|as a result|'
        r'responsible for|attributable to|stems? from)\b', re.I)
    COUNTERFACT       = re.compile(
        r'\b(if.+had|would have|could have|might have|had.+been|'
        r'were.+to|hypothetically|suppose that|imagine if|what if)\b', re.I)
    CONFOUND_WORDS    = re.compile(
        r'\b(confound|confounding|lurking variable|third variable|'
        r'controlled for|holding.+constant|adjust(ed)? for|covariat)\b', re.I)
    CORRELATION_WORDS = re.compile(
        r'\b(correlat|associated with|linked to|related to|goes? together|'
        r'tend to|co-occur|co.occur|positively|negatively|inversely)\b', re.I)
    PREVENT_WORDS     = re.compile(
        r'\b(prevents?|stops?|blocks?|inhibits?|reduces? risk|protects? against|'
        r'mitigates?|avoids?|precludes?)\b', re.I)
    CIRCULAR          = re.compile(
        r'\b(A causes B.*B causes A|circular|tautolog|self.referential)\b', re.I)

    def extract(self, text: str) -> Dict[str, Any]:
        has_cause       = bool(self.CAUSE_WORDS.search(text))
        has_corr        = bool(self.CORRELATION_WORDS.search(text))
        has_counterfact = bool(self.COUNTERFACT.search(text))
        weak_causal     = has_corr and not has_cause and not has_counterfact

        return {
            "has_causal":          has_cause or has_counterfact or bool(self.PREVENT_WORDS.search(text)),
            "counterfactual_flag": has_counterfact,
            "confound_flag":       bool(self.CONFOUND_WORDS.search(text)),
            "weak_causal_flag":    weak_causal,
            "anomaly_flag":        bool(self.CIRCULAR.search(text)),
        }


_extractor = CausalFeatureExtractor()

# ── Direction rule ─────────────────────────────────────────────────────────────
def infer_direction(text: str) -> str:
    """Forward = A causes B; Backward = B is caused by A (passive)."""
    if re.search(r'\bcaused by\b|\bdue to\b|\bstem(s|med)? from\b|\bbecause of\b', text, re.I):
        return "backward"
    if re.search(r'\bcauses?\b|\bleads? to\b|\bresults? in\b|\btherefore\b|\bthus\b', text, re.I):
        return "forward"
    if re.search(r'\bmutually\b|\beach other\b|\bbidirectional\b', text, re.I):
        return "bidirectional"
    return "unknown"

# ── Lazy-loaded inference pipelines ───────────────────────────────────────────
_clf_rel = None
_clf_ev  = None

def _get_clfs():
    """Load both pipelines once and cache them."""
    global _clf_rel, _clf_ev
    if _clf_rel is None or _clf_ev is None:
        from transformers import pipeline as hf_pipeline
        _clf_rel = hf_pipeline(
            "text-classification",
            model=MODEL_REL,
            device=PIPELINE_DEVICE,
        )
        _clf_ev = hf_pipeline(
            "text-classification",
            model=MODEL_EV,
            device=PIPELINE_DEVICE,
        )
    return _clf_rel, _clf_ev


def analyse_causal(text: str) -> Dict[str, Any]:
    """
    Returns structured thalamus-compatible math.causal output.
    Safe to call at inference time — does NOT trigger training.
    """
    try:
        clf_rel, clf_ev = _get_clfs()
        r_rel = clf_rel(text[:256])[0]
        r_ev  = clf_ev(text[:256])[0]
        rel   = r_rel["label"]
        ev    = r_ev["label"]
        conf  = round((r_rel["score"] + r_ev["score"]) / 2, 4)
    except Exception as exc:
        rel  = "none"
        ev   = "none"
        conf = 0.0
        print(f"[agent17] classifier error: {exc}")

    flags = _extractor.extract(text)
    return {
        "has_causal":          flags["has_causal"],
        "relation_type":       rel,
        "direction":           infer_direction(text),
        "confound_flag":       flags["confound_flag"],
        "counterfactual_flag": flags["counterfactual_flag"],
        "evidence_type":       ev,
        "weak_causal_flag":    flags["weak_causal_flag"],
        "anomaly_flag":        flags["anomaly_flag"],
        "confidence":          conf,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Training — only executed when this file is run directly
# ══════════════════════════════════════════════════════════════════════════════
def train():
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_17.json")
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
    
        for path in [MODEL_REL, MODEL_EV, CKPT_REL, CKPT_EV, META_PATH]:
            os.makedirs(path, exist_ok=True)
    
        MODEL_NAME = "microsoft/deberta-v3-small"
    
        # ── Training data ─────────────────────────────────────────────────────────
        # Format: (text, relation_type, evidence_type)
        RAW_DATA = [
            # ── cause / experimental ──
            ("Smoking causes lung cancer, as demonstrated in decades of controlled trials.", "cause", "experimental"),
            ("The randomised study showed that the drug directly caused a reduction in tumour size.", "cause", "experimental"),
            ("Exercise causes an increase in endorphin levels, confirmed by lab experiments.", "cause", "experimental"),
            ("The experiment proved that lack of sleep causes impaired decision-making.", "cause", "experimental"),
            ("Researchers found that increased CO2 causes ocean acidification.", "cause", "experimental"),
    
            # ── cause / observational ──
            ("Poverty causes poorer educational outcomes according to the longitudinal dataset.", "cause", "observational"),
            ("Deforestation leads to soil erosion, as observed in multiple regional surveys.", "cause", "observational"),
            ("The cohort study showed that sedentary behaviour causes cardiovascular disease.", "cause", "observational"),
            ("High salt intake causes elevated blood pressure, seen in population-level data.", "cause", "observational"),
            ("Air pollution leads to respiratory illness, based on 20 years of observational data.", "cause", "observational"),
    
            # ── cause / theoretical ──
            ("Gravity causes objects to accelerate toward each other, per Newton's second law.", "cause", "theoretical"),
            ("Inflation causes purchasing power to decline, according to economic theory.", "cause", "theoretical"),
            ("Mutations in tumour suppressor genes cause uncontrolled cell growth.", "cause", "theoretical"),
            ("The absence of oxygen causes combustion to stop.", "cause", "theoretical"),
            ("Increased entropy causes thermodynamic systems to evolve toward equilibrium.", "cause", "theoretical"),
    
            # ── cause / anecdotal ──
            ("My friend started exercising and says it caused him to sleep better.", "cause", "anecdotal"),
            ("I personally believe eating less sugar caused me to lose weight.", "cause", "anecdotal"),
            ("Anecdotally, people report that caffeine causes anxiety for them.", "cause", "anecdotal"),
    
            # ── effect / experimental ──
            ("The effect of the vaccine was a 90% reduction in infection rates.", "effect", "experimental"),
            ("A side effect of the treatment was elevated liver enzymes in 12% of participants.", "effect", "experimental"),
            ("The intervention produced a measurable effect on student performance.", "effect", "experimental"),
            ("What are the downstream effects of blocking this metabolic pathway?", "effect", "experimental"),
    
            # ── effect / observational ──
            ("The effect of urbanisation is visible in declining biodiversity in the region.", "effect", "observational"),
            ("One effect of the new policy has been a reduction in traffic accidents.", "effect", "observational"),
            ("The long-term effect of screen time on attention spans is being studied.", "effect", "observational"),
            ("Rising temperatures have had an effect on glacier retreat rates.", "effect", "observational"),
    
            # ── effect / theoretical ──
            ("What is the effect on market price when supply decreases and demand stays constant?", "effect", "theoretical"),
            ("The butterfly effect describes how small initial changes produce large downstream effects.", "effect", "theoretical"),
            ("The Doppler effect explains the shift in observed frequency of a moving source.", "effect", "theoretical"),
    
            # ── correlation / observational ──
            ("Ice cream sales are correlated with drowning rates — but ice cream doesn't cause drowning.", "correlation", "observational"),
            ("Countries with higher chocolate consumption tend to have more Nobel laureates.", "correlation", "observational"),
            ("There is a positive correlation between shoe size and reading ability in children.", "correlation", "observational"),
            ("Screen time and obesity are correlated in the dataset, though causality is unclear.", "correlation", "observational"),
            ("Income is positively associated with life expectancy in this population survey.", "correlation", "observational"),
            ("Social media use and depression are linked, but the direction is debated.", "correlation", "observational"),
            ("The data shows that regions with more hospitals have higher death rates.", "correlation", "observational"),
    
            # ── counterfactual / theoretical ──
            ("If the treatment had been applied earlier, the patient might have recovered.", "counterfactual", "theoretical"),
            ("Had the policy been implemented in 2010, unemployment would have been lower.", "counterfactual", "theoretical"),
            ("If CO2 emissions had peaked in 2000, global temperatures would be 0.3°C lower today.", "counterfactual", "theoretical"),
            ("Would the war have started if the assassination had not occurred?", "counterfactual", "theoretical"),
            ("What would have happened to the company if the merger had gone through?", "counterfactual", "theoretical"),
            ("If we had used a larger training set, the model would have generalised better.", "counterfactual", "theoretical"),
            ("Had the circuit breaker been installed, the fire would not have spread.", "counterfactual", "theoretical"),
            ("If antibiotics had not been discovered, life expectancy today would be far lower.", "counterfactual", "theoretical"),
    
            # ── counterfactual / anecdotal ──
            ("If I had taken that job, my life would look completely different now.", "counterfactual", "anecdotal"),
            ("I think if I'd studied harder, I could have passed the exam.", "counterfactual", "anecdotal"),
    
            # ── prevention / experimental ──
            ("Wearing seatbelts prevents fatal injuries in car crashes, confirmed in crash tests.", "prevention", "experimental"),
            ("The vaccine prevents hospitalisation in 85% of cases, per the trial data.", "prevention", "experimental"),
            ("Sunscreen protects against UV-induced DNA damage, as shown in clinical studies.", "prevention", "experimental"),
    
            # ── prevention / theoretical ──
            ("Encryption prevents unauthorised parties from reading transmitted data.", "prevention", "theoretical"),
            ("Rate limiting mitigates brute-force attacks by blocking repeated login attempts.", "prevention", "theoretical"),
            ("Antiviral drugs inhibit viral replication by blocking key enzymes.", "prevention", "theoretical"),
            ("Firebreaks stop wildfires from spreading by removing fuel continuity.", "prevention", "theoretical"),
    
            # ── mixed ──
            ("Exercise prevents obesity (prevention) and obesity causes diabetes (cause), so exercise reduces diabetes risk.", "mixed", "theoretical"),
            ("The drug both prevents infection and causes mild nausea as a side effect.", "mixed", "experimental"),
            ("Poverty correlates with crime, but the causal pathway runs through education and opportunity.", "mixed", "observational"),
    
            # ── none ──
            ("What is the capital of France?", "none", "none"),
            ("Write a Python function that sorts a list.", "none", "none"),
            ("What is 15 + 27?", "none", "none"),
            ("The area of a circle with radius 5 is approximately 78.5.", "none", "none"),
            ("Translate this sentence into German.", "none", "none"),
            ("Who won the 1966 World Cup?", "none", "none"),
            ("Summarise this document in three bullet points.", "none", "none"),
            ("How does a transformer model work?", "none", "none"),
            ("What is the syntax for a Python dictionary comprehension?", "none", "none"),
            ("List the planets of the solar system.", "none", "none"),
        ]
    
        print(f"\nTotal training examples: {len(RAW_DATA)}")
        for cls in RELATION_TYPES:
            c = sum(1 for _, r, _ in RAW_DATA if r == cls)
            print(f"  relation/{cls}: {c}")
    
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
    
        # ── Train relation type classifier ────────────────────────────────────────
        print("\n=== Training: Causal Relation Type Classifier ===")
        tr_rel, val_rel = build_dataset(RAW_DATA, 1, rel_label2id)
        train_head(MODEL_NAME, tr_rel, val_rel, rel_label2id, rel_id2label,
                   MODEL_REL, CKPT_REL, len(RELATION_TYPES))
    
        # ── Train evidence type classifier ────────────────────────────────────────
        print("\n=== Training: Evidence Type Classifier ===")
        tr_ev, val_ev = build_dataset(RAW_DATA, 2, ev_label2id)
        train_head(MODEL_NAME, tr_ev, val_ev, ev_label2id, ev_id2label,
                   MODEL_EV, CKPT_EV, len(EVIDENCE_TYPES))
    
        # ── Save metadata ──────────────────────────────────────────────────────────
        meta = {
            "agent":         "causal_inference",
            "layer":         "2_math_domain",
            "thalamus_slot": "math.causal",
            "model_base":    MODEL_NAME,
            "heads": {
                "relation_type": {"classes": RELATION_TYPES, "model_path": MODEL_REL},
                "evidence_type": {"classes": EVIDENCE_TYPES, "model_path": MODEL_EV},
            },
            "rule_based_flags": ["has_causal", "counterfactual_flag", "confound_flag",
                                 "weak_causal_flag", "anomaly_flag"],
            "output_schema": {
                "has_causal":          "bool",
                "relation_type":       "str — cause|effect|correlation|counterfactual|prevention|mixed|none",
                "direction":           "str — forward|backward|bidirectional|unknown",
                "confound_flag":       "bool",
                "counterfactual_flag": "bool",
                "evidence_type":       "str — experimental|observational|anecdotal|theoretical|none",
                "weak_causal_flag":    "bool",
                "anomaly_flag":        "bool",
                "confidence":          "float 0-1",
            },
        }
        with open(os.path.join(META_PATH, "agent_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"\nMetadata saved to: {META_PATH}/agent_meta.json")
    

def run_infer():
        # ── Quick smoke test after training ───────────────────────────────────────
        TESTS = [
            "Smoking causes lung cancer.",
            "Ice cream sales are correlated with drowning rates.",
            "If the treatment had been applied earlier, the patient might have recovered.",
            "Wearing seatbelts prevents fatal injuries.",
            "What is the capital of France?",
            "Exercise prevents obesity and obesity causes diabetes.",
        ]
    
        print("\nInference smoke test:")
        for t in TESTS:
            print(f"  {analyse_causal(t)}")
    
        print(f"\nCausal Inference agent ready. Models saved to: {DRIVE_ROOT}/models/causal_*/")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 17 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        train()
    if args.infer:
        run_infer()
