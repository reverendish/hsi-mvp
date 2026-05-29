#!/usr/bin/env python3
"""
HSI MVP — Agent 16: Geometry / Spatial Reasoner
Layer 2, Mathematics & Formal Reasoning Domain
------------------------------------------------------------
Detects and classifies GEOMETRIC and SPATIAL content in text.
Output slot: math.geometry

Receives compressed Layer 1 text output and determines whether the
input involves geometric or spatial reasoning, what shape family is
referenced, what kind of spatial operation is requested, and flags
relevant properties for the PFC.

Outputs (structured):
  has_geometry:         bool  — geometric or spatial content detected
  shape_family:         str   — polygon | circle | solid | line |
                                coordinate | vector | mixed | none
  operation_type:       str   — area | perimeter | volume | distance |
                                angle | transform | classify | none
  coordinate_system:    str   — cartesian | polar | 3d | none
  unit_present:         bool  — measurement unit detected
  diagram_referenced:   bool  — text refers to a figure or diagram
  anomaly_flag:         bool  — ambiguous or malformed spatial expression
  confidence:           float

Architecture: Two DeBERTa-v3-small classifiers (shape_family,
operation_type) + a rule-based extractor for boolean flags.

Training:
  python hsi_mvp_16_geometry_spatial.py   # train and save models

Inference (import):
  from hsi_mvp_16_geometry_spatial import analyse_geometry
  result = analyse_geometry("What is the area of a circle with radius 5?")

Saves to: $HSI_DRIVE_ROOT/models/geometry_shape_family/
          $HSI_DRIVE_ROOT/models/geometry_op_type/
"""

import os
import json
import re
from typing import Any, Dict

import torch
import numpy as np

# ── Paths (env-var driven, no hardcoded personal paths) ───────────────────────
DRIVE_ROOT  = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_SHAPE = os.path.join(DRIVE_ROOT, "models", "geometry_shape_family")
MODEL_OP    = os.path.join(DRIVE_ROOT, "models", "geometry_op_type")
CKPT_SHAPE  = os.path.join(DRIVE_ROOT, "checkpoints", "geometry_shape_family")
CKPT_OP     = os.path.join(DRIVE_ROOT, "checkpoints", "geometry_op_type")
META_PATH   = os.path.join(DRIVE_ROOT, "models", "geometry_spatial")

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
SHAPE_FAMILIES  = ["polygon", "circle", "solid", "line", "coordinate", "vector", "mixed", "none"]
OPERATION_TYPES = ["area", "perimeter", "volume", "distance", "angle", "transform", "classify", "none"]

shape_label2id = {c: i for i, c in enumerate(SHAPE_FAMILIES)}
shape_id2label = {i: c for i, c in enumerate(SHAPE_FAMILIES)}
op_label2id    = {c: i for i, c in enumerate(OPERATION_TYPES)}
op_id2label    = {i: c for i, c in enumerate(OPERATION_TYPES)}

# ── Rule-based feature extractor ──────────────────────────────────────────────
class GeometryFeatureExtractor:
    DIAGRAM_REF  = re.compile(
        r'\b(figure|diagram|graph|plot|image|shown|illustrated|depicted|see fig)\b', re.I)
    UNIT_PATTERN = re.compile(
        r'\b(cm|mm|m|km|in|ft|yd|miles?|sq\.?|cubic|units?|°|degrees?|radians?)\b', re.I)
    COORD_3D     = re.compile(
        r'\b(3d|three.dimension|xyz|z.axis|z.coord|depth|height|elevation)\b', re.I)
    COORD_POLAR  = re.compile(
        r'\b(polar|radial|theta|angle from|bearing)\b', re.I)
    SHAPE_WORDS  = re.compile(
        r'\b(triangle|square|rectangle|pentagon|hexagon|polygon|quadrilateral|'
        r'rhombus|trapezoid|parallelogram|circle|ellipse|oval|sphere|cube|'
        r'cylinder|cone|pyramid|prism|line|segment|ray|vector|point|vertex|edge)\b', re.I)
    ANOMALY      = re.compile(
        r'\b(undefined|impossible|degenerate|infinite|NaN)\b', re.I)

    def extract(self, text: str) -> Dict[str, Any]:
        has_shape    = bool(self.SHAPE_WORDS.search(text))
        coord_system = "none"
        if self.COORD_3D.search(text):
            coord_system = "3d"
        elif self.COORD_POLAR.search(text):
            coord_system = "polar"
        elif re.search(r'\b(x.axis|y.axis|coordinate|cartesian|origin|plot)\b', text, re.I):
            coord_system = "cartesian"

        return {
            "has_geometry":       has_shape or coord_system != "none",
            "unit_present":       bool(self.UNIT_PATTERN.search(text)),
            "diagram_referenced": bool(self.DIAGRAM_REF.search(text)),
            "coordinate_system":  coord_system,
            "anomaly_flag":       bool(self.ANOMALY.search(text)),
        }


_extractor = GeometryFeatureExtractor()

# ── Lazy-loaded inference pipelines ───────────────────────────────────────────
_clf_shape = None
_clf_op    = None

def _get_clfs():
    """Load both pipelines once and cache them."""
    global _clf_shape, _clf_op
    if _clf_shape is None or _clf_op is None:
        from transformers import pipeline as hf_pipeline
        _clf_shape = hf_pipeline(
            "text-classification",
            model=MODEL_SHAPE,
            device=PIPELINE_DEVICE,
        )
        _clf_op = hf_pipeline(
            "text-classification",
            model=MODEL_OP,
            device=PIPELINE_DEVICE,
        )
    return _clf_shape, _clf_op


def analyse_geometry(text: str) -> Dict[str, Any]:
    """
    Returns structured thalamus-compatible math.geometry output.
    Safe to call at inference time — does NOT trigger training.
    """
    try:
        clf_shape, clf_op = _get_clfs()
        r_shape = clf_shape(text[:200])[0]
        r_op    = clf_op(text[:200])[0]
        shape   = r_shape["label"]
        op      = r_op["label"]
        conf    = round((r_shape["score"] + r_op["score"]) / 2, 4)
    except Exception as exc:
        shape = "none"
        op    = "none"
        conf  = 0.0
        print(f"[agent16] classifier error: {exc}")

    flags = _extractor.extract(text)
    return {
        "has_geometry":       flags["has_geometry"],
        "shape_family":       shape,
        "operation_type":     op,
        "coordinate_system":  flags["coordinate_system"],
        "unit_present":       flags["unit_present"],
        "diagram_referenced": flags["diagram_referenced"],
        "anomaly_flag":       flags["anomaly_flag"],
        "confidence":         conf,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Training — only executed when this file is run directly
# ══════════════════════════════════════════════════════════════════════════════
def train():
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_16.json")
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
    
        for path in [MODEL_SHAPE, MODEL_OP, CKPT_SHAPE, CKPT_OP, META_PATH]:
            os.makedirs(path, exist_ok=True)
    
        MODEL_NAME = "microsoft/deberta-v3-small"
    
        # ── Training data ─────────────────────────────────────────────────────────
        # Format: (text, shape_family, operation_type)
        RAW_DATA = [
            # ── polygon / area ──
            ("What is the area of a triangle with base 8 cm and height 5 cm?", "polygon", "area"),
            ("Find the area of a rectangle that is 12 m long and 7 m wide.", "polygon", "area"),
            ("Calculate the area of a regular hexagon with side length 6.", "polygon", "area"),
            ("A square has side 9 cm. What is its area?", "polygon", "area"),
            ("What is the area of a trapezoid with parallel sides 5 and 9 and height 4?", "polygon", "area"),
            ("Find the surface area of a rhombus with diagonals 10 and 14.", "polygon", "area"),
            ("The parallelogram has base 15 and height 8. Area?", "polygon", "area"),
    
            # ── polygon / perimeter ──
            ("What is the perimeter of a square with side 7 cm?", "polygon", "perimeter"),
            ("Find the perimeter of a triangle with sides 3, 4, and 5.", "polygon", "perimeter"),
            ("A rectangle is 10 m by 6 m. What is the perimeter?", "polygon", "perimeter"),
            ("Calculate the perimeter of a regular pentagon with side 4.", "polygon", "perimeter"),
            ("What is the total fence length needed for a rectangular field 50 m × 30 m?", "polygon", "perimeter"),
    
            # ── polygon / classify ──
            ("Is a shape with four equal sides and four right angles a square or a rhombus?", "polygon", "classify"),
            ("What type of triangle has all angles equal?", "polygon", "classify"),
            ("A quadrilateral with one pair of parallel sides is called what?", "polygon", "classify"),
            ("Classify a polygon with 8 sides.", "polygon", "classify"),
            ("Is a rectangle always a parallelogram?", "polygon", "classify"),
    
            # ── polygon / angle ──
            ("What is the sum of interior angles of a hexagon?", "polygon", "angle"),
            ("Find each interior angle of a regular octagon.", "polygon", "angle"),
            ("A triangle has angles 40° and 75°. Find the third angle.", "polygon", "angle"),
            ("What is the exterior angle of a regular pentagon?", "polygon", "angle"),
            ("Two angles of a quadrilateral are 90° and 110°. The other two are equal. Find them.", "polygon", "angle"),
    
            # ── circle / area ──
            ("What is the area of a circle with radius 5?", "circle", "area"),
            ("Find the area of a circle with diameter 14 cm.", "circle", "area"),
            ("A circular garden has radius 8 m. What is its area?", "circle", "area"),
            ("Calculate the area of an ellipse with semi-axes 6 and 4.", "circle", "area"),
    
            # ── circle / perimeter ──
            ("What is the circumference of a circle with radius 7?", "circle", "perimeter"),
            ("Find the perimeter of a semicircle with diameter 10 cm.", "circle", "perimeter"),
            ("A wheel has radius 0.5 m. How far does it travel in one rotation?", "circle", "perimeter"),
    
            # ── circle / angle ──
            ("An arc subtends 60° at the centre. The radius is 12 cm. Find the arc length.", "circle", "angle"),
            ("What is the angle subtended by a diameter at any point on the circle?", "circle", "angle"),
            ("Two tangents from an external point make an angle of 40°. Find the arc angle.", "circle", "angle"),
    
            # ── solid / volume ──
            ("What is the volume of a cube with side 4 cm?", "solid", "volume"),
            ("Find the volume of a cylinder with radius 3 and height 10.", "solid", "volume"),
            ("What is the volume of a sphere with radius 6?", "solid", "volume"),
            ("Calculate the volume of a cone with radius 5 and height 12.", "solid", "volume"),
            ("A rectangular prism is 8 × 5 × 3. What is its volume?", "solid", "volume"),
            ("Find the volume of a pyramid with square base 6 and height 9.", "solid", "volume"),
    
            # ── solid / area ──
            ("What is the surface area of a cube with side 5?", "solid", "area"),
            ("Find the total surface area of a cylinder with radius 4 and height 8.", "solid", "area"),
            ("Calculate the surface area of a sphere with radius 7.", "solid", "area"),
            ("What is the lateral surface area of a cone with radius 3 and slant height 5?", "solid", "area"),
    
            # ── line / distance ──
            ("What is the distance between points (1, 2) and (4, 6)?", "line", "distance"),
            ("Find the length of a line segment from A(0,0) to B(3,4).", "line", "distance"),
            ("Calculate the midpoint of the segment joining (2, 5) and (8, 1).", "line", "distance"),
            ("What is the distance from point (3, 4) to the origin?", "line", "distance"),
            ("Find the distance between (-1, 2) and (3, -1).", "line", "distance"),
    
            # ── line / classify ──
            ("Are the lines y = 2x + 1 and y = -x/2 + 3 perpendicular?", "line", "classify"),
            ("What is the slope of the line passing through (1, 3) and (4, 9)?", "line", "classify"),
            ("Are these two lines parallel: y = 3x - 2 and y = 3x + 5?", "line", "classify"),
            ("Find the equation of the line through (2, 4) with slope 3.", "line", "classify"),
    
            # ── coordinate / transform ──
            ("Reflect the point (3, 4) across the x-axis.", "coordinate", "transform"),
            ("Rotate point (1, 0) by 90° about the origin.", "coordinate", "transform"),
            ("Translate the point (2, 3) by vector (4, -1).", "coordinate", "transform"),
            ("Scale the triangle with vertices (1,1), (2,1), (1,2) by a factor of 3.", "coordinate", "transform"),
            ("Find the image of (5, 2) after a reflection in y = x.", "coordinate", "transform"),
            ("What are the new coordinates after rotating (0, 4) by 180° about the origin?", "coordinate", "transform"),
    
            # ── coordinate / distance ──
            ("Find the distance from point (2, 3) to the line y = x + 1.", "coordinate", "distance"),
            ("What is the shortest distance between two parallel lines y=2x+1 and y=2x-5?", "coordinate", "distance"),
            ("Calculate the distance from (0,0,0) to (1,2,2) in 3D space.", "coordinate", "distance"),
    
            # ── vector / transform ──
            ("Find the dot product of vectors (1, 2, 3) and (4, 5, 6).", "vector", "transform"),
            ("What is the cross product of (1,0,0) and (0,1,0)?", "vector", "transform"),
            ("Normalise the vector (3, 4).", "vector", "transform"),
            ("What is the magnitude of vector (5, 12)?", "vector", "distance"),
            ("Add vectors (1, 2) and (3, -1).", "vector", "transform"),
            ("Find the projection of vector a=(2,1) onto b=(4,0).", "vector", "transform"),
    
            # ── mixed ──
            ("A triangle sits on a circle. Find its area and the circumference of the circle.", "mixed", "area"),
            ("The rectangle is inscribed in a circle of radius 5. Find the rectangle's perimeter.", "mixed", "perimeter"),
            ("A cylinder has the same radius as a sphere of volume 36π. Find the cylinder's volume if its height is 4.", "mixed", "volume"),
            ("Find the angle between vectors (1,1) and (1,0), then rotate the first by that angle.", "mixed", "angle"),
    
            # ── none ──
            ("What is the capital of France?", "none", "none"),
            ("Summarise this article for me.", "none", "none"),
            ("What is 15 + 27?", "none", "none"),
            ("Translate this text to Spanish.", "none", "none"),
            ("Who wrote Hamlet?", "none", "none"),
            ("Debug this Python function.", "none", "none"),
            ("Explain how neural networks work.", "none", "none"),
            ("What is the boiling point of water?", "none", "none"),
            ("Write a poem about autumn.", "none", "none"),
            ("What are the main causes of the French Revolution?", "none", "none"),
            ("Can you recommend a good book?", "none", "none"),
            ("How do I install Python on Windows?", "none", "none"),
        ]
    
        print(f"\nTotal training examples: {len(RAW_DATA)}")
        for cls in SHAPE_FAMILIES:
            c = sum(1 for _, s, _ in RAW_DATA if s == cls)
            print(f"  shape/{cls}: {c}")
    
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
                return tokenizer(batch["text"], truncation=True, max_length=200, padding=False)
    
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
    
        # ── Train shape family classifier ─────────────────────────────────────────
        print("\n=== Training: Shape Family Classifier ===")
        tr_shape, val_shape = build_dataset(RAW_DATA, 1, shape_label2id)
        train_head(MODEL_NAME, tr_shape, val_shape, shape_label2id, shape_id2label,
                   MODEL_SHAPE, CKPT_SHAPE, len(SHAPE_FAMILIES))
    
        # ── Train operation type classifier ───────────────────────────────────────
        print("\n=== Training: Operation Type Classifier ===")
        tr_op, val_op = build_dataset(RAW_DATA, 2, op_label2id)
        train_head(MODEL_NAME, tr_op, val_op, op_label2id, op_id2label,
                   MODEL_OP, CKPT_OP, len(OPERATION_TYPES))
    
        # ── Save metadata ──────────────────────────────────────────────────────────
        meta = {
            "agent":         "geometry_spatial",
            "layer":         "2_math_domain",
            "thalamus_slot": "math.geometry",
            "model_base":    MODEL_NAME,
            "heads": {
                "shape_family":   {"classes": SHAPE_FAMILIES,   "model_path": MODEL_SHAPE},
                "operation_type": {"classes": OPERATION_TYPES,  "model_path": MODEL_OP},
            },
            "rule_based_flags": ["has_geometry", "unit_present", "diagram_referenced",
                                 "coordinate_system", "anomaly_flag"],
            "output_schema": {
                "has_geometry":       "bool",
                "shape_family":       "str — polygon|circle|solid|line|coordinate|vector|mixed|none",
                "operation_type":     "str — area|perimeter|volume|distance|angle|transform|classify|none",
                "coordinate_system":  "str — cartesian|polar|3d|none",
                "unit_present":       "bool",
                "diagram_referenced": "bool",
                "anomaly_flag":       "bool",
                "confidence":         "float 0-1",
            },
        }
        with open(os.path.join(META_PATH, "agent_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"\nMetadata saved to: {META_PATH}/agent_meta.json")
    

def run_infer():
        # ── Quick smoke test after training ───────────────────────────────────────
        TESTS = [
            "What is the area of a circle with radius 5?",
            "Find the perimeter of a triangle with sides 3, 4, 5.",
            "Rotate point (1, 0) by 90° about the origin.",
            "What is the volume of a sphere with radius 6?",
            "Calculate the dot product of (1, 2, 3) and (4, 5, 6).",
            "What is the capital of France?",
            "Find the distance between points (1, 2) and (4, 6).",
        ]
    
        print("\nInference smoke test:")
        for t in TESTS:
            print(f"  {analyse_geometry(t)}")
    
        print(f"\nGeometry/Spatial agent ready. Models saved to: {DRIVE_ROOT}/models/geometry*/")
    

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='HSI Agent 16 CLI')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--infer', '--test', dest='infer', action='store_true', help='Run inference tests')
    args = parser.parse_args()
    if not args.train and not args.infer:
        args.infer = True

    if args.train:
        train()
    if args.infer:
        run_infer()
