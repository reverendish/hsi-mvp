#!/usr/bin/env python3
"""
HSI MVP — Agent 13: Statistics & Probability
Layer 2, Mathematics & Formal Reasoning Domain
------------------------------------------------------------
Detects and classifies STATISTICAL and PROBABILISTIC content.
Output slot: math.statistics

Outputs (structured):
  has_statistics:       bool  — statistical/probabilistic content detected
  stat_type:            str   — descriptive | inferential | probability |
                                distribution | regression | hypothesis | none
  data_present:         bool  — raw data or dataset mentioned
  uncertainty_present:  bool  — confidence intervals, p-values, margins of error
  is_bayesian:          bool  — Bayesian reasoning / prior / posterior
  visualisation_needed: bool  — histogram, scatter plot, or chart mentioned
  confidence:           float

Architecture: Single DeBERTa-v3-small for stat_type + rule-based
extractor for boolean flags.

Usage:
  Train:   python hsi_mvp_13_statistics_probability.py --train
  Infer:   python hsi_mvp_13_statistics_probability.py --infer
  Both:    python hsi_mvp_13_statistics_probability.py --train --infer
  (default with no flags: --infer only, expects saved model)
"""

# ── No subprocess pip install — use requirements.txt instead ──────────────────
# Bug #8 fix: removed subprocess.run pip install block.

import argparse
import os
import sys
import json
import re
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
    pipeline as hf_pipeline,
)
import evaluate

# ── Bug #2 fix: parse flags up front so training never runs at import time ────
def _parse_args():
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--train", action="store_true")
    p.add_argument("--infer", action="store_true")
    args, _ = p.parse_known_args()
    if not args.train and not args.infer:
        args.infer = True
    return args

_ARGS = _parse_args()

# ── Bug #5 fix: drive root from env var, no hardcoded personal path ───────────
DRIVE_ROOT = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
MODEL_PATH = f"{DRIVE_ROOT}/models/statistics_probability"
CKPT_PATH  = f"{DRIVE_ROOT}/checkpoints/statistics_probability"

MODEL_NAME = "microsoft/deberta-v3-small"

# ── Bug #4 fix: proper MPS / CUDA / CPU device selection ─────────────────────
if torch.backends.mps.is_available():
    DEVICE     = torch.device("mps")
    DEVICE_INT = -1          # HF pipeline uses -1 for non-CUDA devices
elif torch.cuda.is_available():
    DEVICE     = torch.device("cuda")
    DEVICE_INT = 0
else:
    DEVICE     = torch.device("cpu")
    DEVICE_INT = -1

print(f"Device: {DEVICE}")

# ── Label schema ──────────────────────────────────────────────────────────────
STAT_TYPES = ["descriptive", "inferential", "probability",
              "distribution", "regression", "hypothesis", "none"]
label2id = {c: i for i, c in enumerate(STAT_TYPES)}
id2label = {i: c for i, c in enumerate(STAT_TYPES)}
print(f"Stat types: {STAT_TYPES}")


# ── Rule-based extractor ──────────────────────────────────────────────────────
class StatFeatureExtractor:
    DATA_KW    = re.compile(
        r'\b(dataset|sample|data|observations?|values?|readings?|survey|census|records?)\b', re.I)
    UNCERTAIN  = re.compile(
        r'\b(confidence interval|p-value|margin of error|standard error|'
        r'significance|alpha|beta|power|CI|p\s*[<>=]\s*0\.\d)\b', re.I)
    BAYESIAN   = re.compile(
        r'\b(bayes|bayesian|prior|posterior|likelihood|P\(A\|B\)|conditional probability)\b', re.I)
    VIZ_KW     = re.compile(
        r'\b(histogram|scatter|box plot|bar chart|pie chart|plot|graph|visualise|chart)\b', re.I)
    HAS_STAT   = re.compile(
        r'\b(mean|median|mode|variance|standard deviation|std|average|probability|'
        r'distribution|regression|correlation|sample|population|hypothesis|t-test|'
        r'ANOVA|chi-square|z-score|percentile|quartile|outlier|normal distribution|'
        r'binomial|Poisson|expected value|random variable)\b', re.I)

    def extract(self, text: str) -> Dict[str, Any]:
        return {
            "has_statistics":      bool(self.HAS_STAT.search(text)),
            "data_present":        bool(self.DATA_KW.search(text)),
            "uncertainty_present": bool(self.UNCERTAIN.search(text)),
            "is_bayesian":         bool(self.BAYESIAN.search(text)),
            "visualisation_needed":bool(self.VIZ_KW.search(text)),
        }


extractor = StatFeatureExtractor()


# ── Training data ─────────────────────────────────────────────────────────────
# Bug #6 fix: expanded to 100+ examples (~15+ per class) for reliable fine-tuning
RAW_DATA = [
    # ── descriptive ──
    ("What is the mean of 4, 7, 13, 2, and 9?", "descriptive"),
    ("Calculate the median of the dataset: 3, 5, 7, 9, 11.", "descriptive"),
    ("What is the mode of 2, 4, 4, 6, 8, 4, 9?", "descriptive"),
    ("Find the variance of 2, 4, 6, 8, 10.", "descriptive"),
    ("Calculate the standard deviation of this sample.", "descriptive"),
    ("What is the range of the values 15, 22, 8, 31, 19?", "descriptive"),
    ("Compute the interquartile range (IQR) for the data.", "descriptive"),
    ("What percentage of the data falls within one standard deviation of the mean?", "descriptive"),
    ("Find the 75th percentile of the distribution.", "descriptive"),
    ("Calculate the mean absolute deviation.", "descriptive"),
    ("What is the weighted average of these scores?", "descriptive"),
    ("Summarise the dataset: min, max, mean, and std.", "descriptive"),
    ("Identify any outliers in this dataset using z-scores.", "descriptive"),
    ("Compute the coefficient of variation.", "descriptive"),
    ("What is the geometric mean of 2, 8, and 32?", "descriptive"),
    ("Find the harmonic mean of 4 and 6.", "descriptive"),
    ("Describe the distribution shape using skewness and kurtosis.", "descriptive"),

    # ── inferential ──
    ("Conduct a t-test to compare the two sample means.", "inferential"),
    ("Is there a significant difference between the two groups?", "inferential"),
    ("Perform an ANOVA on these three group means.", "inferential"),
    ("What is the 95% confidence interval for the population mean?", "inferential"),
    ("Run a chi-square test on the observed and expected frequencies.", "inferential"),
    ("Is this sample representative of the population?", "inferential"),
    ("Compute the standard error of the mean.", "inferential"),
    ("Can we reject the null hypothesis at α = 0.05?", "inferential"),
    ("What is the margin of error at 99% confidence?", "inferential"),
    ("Run a two-sample z-test on these proportions.", "inferential"),
    ("Perform a Mann-Whitney U test on the non-parametric data.", "inferential"),
    ("What sample size do we need to achieve 80% power?", "inferential"),
    ("Use a paired t-test to compare before and after measurements.", "inferential"),
    ("Is the correlation statistically significant?", "inferential"),
    ("Compute the pooled standard deviation for these two samples.", "inferential"),
    ("Perform a Wilcoxon signed-rank test on this data.", "inferential"),

    # ── probability ──
    ("What is the probability of rolling a 6 on a fair die?", "probability"),
    ("A bag has 3 red and 5 blue balls. What is P(red)?", "probability"),
    ("What is the probability that two independent events both occur?", "probability"),
    ("Calculate P(A ∪ B) given P(A) = 0.4 and P(B) = 0.3 and they are mutually exclusive.", "probability"),
    ("What is the probability of drawing an ace from a standard deck?", "probability"),
    ("If I flip a fair coin 3 times, what is P(exactly 2 heads)?", "probability"),
    ("What is the conditional probability P(B|A) if P(A and B) = 0.12 and P(A) = 0.4?", "probability"),
    ("Two dice are rolled. What is the probability the sum is 7?", "probability"),
    ("What is the probability of getting at least one head in 4 flips?", "probability"),
    ("A test is 90% accurate. What is the probability of a false positive?", "probability"),
    ("Calculate the expected value of a lottery ticket.", "probability"),
    ("What is the probability that a randomly chosen person has a birthday in March?", "probability"),
    ("If P(A) = 0.3 and P(B) = 0.5 and they are independent, find P(A and B).", "probability"),
    ("What is the probability of choosing 2 red cards from a shuffled deck?", "probability"),
    ("Calculate P(not A) given P(A) = 0.7.", "probability"),
    ("Two events have P(A) = 0.6 and P(B|A) = 0.4. Find P(A and B).", "probability"),

    # ── distribution ──
    ("Does this data follow a normal distribution?", "distribution"),
    ("Model the number of arrivals per hour with a Poisson distribution.", "distribution"),
    ("What is the probability density function for this continuous variable?", "distribution"),
    ("Is the binomial distribution appropriate here?", "distribution"),
    ("The data is right-skewed — which distribution fits best?", "distribution"),
    ("Use the normal distribution to find P(X < 70) given μ=65, σ=5.", "distribution"),
    ("What is the cumulative distribution function for an exponential variable?", "distribution"),
    ("Fit a log-normal distribution to the income data.", "distribution"),
    ("Check if the residuals are normally distributed.", "distribution"),
    ("Use the central limit theorem: the sample means will be approximately normal.", "distribution"),
    ("Plot the binomial distribution for n=20, p=0.3.", "distribution"),
    ("What is the z-score corresponding to the 97.5th percentile of the standard normal?", "distribution"),
    ("Model failure times with a Weibull distribution.", "distribution"),
    ("Is a uniform distribution appropriate for this variable?", "distribution"),
    ("Find P(X > 3) for an exponential distribution with rate λ = 0.5.", "distribution"),
    ("Check normality using a Q-Q plot.", "distribution"),

    # ── regression ──
    ("Fit a linear regression to predict house price from square footage.", "regression"),
    ("What is the correlation coefficient between X and Y?", "regression"),
    ("Compute the R² for this regression model.", "regression"),
    ("Perform a logistic regression to classify the binary outcome.", "regression"),
    ("What is the slope and intercept of the least squares line?", "regression"),
    ("Is there a significant linear relationship between the variables?", "regression"),
    ("Run a multiple regression with three predictor variables.", "regression"),
    ("How much does the residual decrease when we add a quadratic term?", "regression"),
    ("Calculate the predicted y-value when x = 12 using the regression line.", "regression"),
    ("Use ridge regression to handle multicollinearity.", "regression"),
    ("Check the assumptions of linear regression: linearity, homoscedasticity, normality.", "regression"),
    ("What is the adjusted R² when adding a third predictor?", "regression"),
    ("Perform a polynomial regression of degree 2 on this data.", "regression"),
    ("Use LASSO regression to select the most important features.", "regression"),
    ("What is the mean squared error of this regression model?", "regression"),

    # ── hypothesis ──
    ("State the null and alternative hypothesis for this study.", "hypothesis"),
    ("What is the critical value for a one-tailed test at α = 0.01?", "hypothesis"),
    ("Is the p-value significant? p = 0.032 at the 5% significance level.", "hypothesis"),
    ("We fail to reject the null hypothesis because p > 0.05.", "hypothesis"),
    ("Formulate H₀ and H₁ for a test of means.", "hypothesis"),
    ("Conduct a two-tailed hypothesis test for the population proportion.", "hypothesis"),
    ("What is a Type I error in the context of this hypothesis test?", "hypothesis"),
    ("The t-statistic is 2.45 with 19 degrees of freedom — is it significant?", "hypothesis"),
    ("Define the rejection region for this hypothesis test.", "hypothesis"),
    ("If we increase α, what happens to the probability of a Type II error?", "hypothesis"),
    ("Set up H₀: μ = 50 and test at the 1% significance level.", "hypothesis"),
    ("What does it mean to reject the null hypothesis?", "hypothesis"),
    ("Calculate the test statistic for a proportion test.", "hypothesis"),
    ("Is the z-score of 1.96 in the rejection region for a two-tailed test?", "hypothesis"),
    ("Explain Type II error and statistical power.", "hypothesis"),

    # ── none ──
    ("What is the capital of France?", "none"),
    ("Translate this text into German.", "none"),
    ("Write a poem about the ocean.", "none"),
    ("Solve for x: 2x + 5 = 13", "none"),
    ("What is 15 × 8?", "none"),
    ("How does backpropagation work?", "none"),
    ("Summarise the key points of this document.", "none"),
    ("What is the syntax for a Python for-loop?", "none"),
    ("Explain the French Revolution.", "none"),
    ("What are the best practices for REST API design?", "none"),
    ("Who wrote Hamlet?", "none"),
    ("List the top five programming languages.", "none"),
    ("How do I make pasta carbonara?", "none"),
    ("What year did World War II end?", "none"),
    ("Define the term 'photosynthesis'.", "none"),
    ("What is the speed of light?", "none"),
]

print(f"\nTotal training examples: {len(RAW_DATA)}")
for cls in STAT_TYPES:
    c = sum(1 for _, t in RAW_DATA if t == cls)
    print(f"  {cls}: {c}")


# ── Training ──────────────────────────────────────────────────────────────────
def train():
    from sklearn.model_selection import train_test_split
    # import os, json (removed to prevent UnboundLocalError)
    scaled_path = os.path.join(DRIVE_ROOT, "data", "scaled_agent_13.json")
    if os.path.exists(scaled_path):
        print(f"Loading scaled dataset from {scaled_path}")
        with open(scaled_path) as f:
            global RAW_DATA
            RAW_DATA = json.load(f)

    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(CKPT_PATH,  exist_ok=True)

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
        num_labels=len(STAT_TYPES),
        id2label=id2label, label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # Bug #1 fix: initialise the new classification head to prevent NaN gradients
    for param in model.classifier.parameters():
        if param.dim() > 1:
            torch.nn.init.xavier_uniform_(param.data)
        else:
            torch.nn.init.zeros_(param.data)

    print(f"\nModel: {MODEL_NAME}  ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")

    accuracy_metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return accuracy_metric.compute(predictions=preds, references=labels)

    # Bug #1 fix: gradient clipping + fp16/bf16 disabled for MPS/CPU stability
    args = TrainingArguments(
        output_dir=CKPT_PATH,
        num_train_epochs=6,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_ratio=0.1,
        max_grad_norm=1.0,       # Bug #1 fix: clip gradients
        fp16=False,              # Bug #1 fix: disabled — unsupported on MPS/CPU
        bf16=False,
        eval_strategy="epoch",
        save_strategy="no",
        load_best_model_at_end=False,
        metric_for_best_model="accuracy",
        logging_steps=10,
        report_to="none",
        save_total_limit=1,
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_tok, eval_dataset=val_tok,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("\nStarting Statistics & Probability training...")
    trainer.train()
    results = trainer.evaluate()
    print(f"\nFinal accuracy: {results.get('eval_accuracy', 0):.4f}")

    trainer.save_model(MODEL_PATH)
    tokenizer.save_pretrained(MODEL_PATH)

    meta = {
        "agent":         "statistics_probability",
        "layer":         "2_math_domain",
        "thalamus_slot": "math.statistics",
        "model_base":    MODEL_NAME,
        "classes":       STAT_TYPES,
        "label2id":      label2id,
        "id2label":      id2label,
        "output_schema": {
            "has_statistics":      "bool",
            "stat_type":           "str — descriptive|inferential|probability|distribution|regression|hypothesis|none",
            "data_present":        "bool",
            "uncertainty_present": "bool",
            "is_bayesian":         "bool",
            "visualisation_needed":"bool",
            "confidence":          "float 0-1",
        }
    }
    with open(f"{MODEL_PATH}/agent_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nMetadata saved to: {MODEL_PATH}/agent_meta.json")
    print(f"\nStatistics & Probability training complete. Model saved to: {MODEL_PATH}")


# ── Inference ─────────────────────────────────────────────────────────────────

# Bug #12 fix: lazy-load classifier once, not at module level, avoid global state issues
_clf_cache = None

def _get_clf():
    global _clf_cache
    if _clf_cache is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"No saved model at {MODEL_PATH}. Run with --train first."
            )
        _clf_cache = hf_pipeline(
            "text-classification",
            model=MODEL_PATH,
            device=DEVICE_INT,
        )
    return _clf_cache


def analyse_statistics(text: str) -> Dict[str, Any]:
    """Returns structured thalamus-compatible math.statistics output.

    Bug #11 fix: failures are flagged explicitly rather than silently
    returning a default value.
    """
    try:
        clf   = _get_clf()
        r     = clf(text[:256])[0]
        flags = extractor.extract(text)
        return {
            "has_statistics":      flags["has_statistics"],
            "stat_type":           r["label"],
            "data_present":        flags["data_present"],
            "uncertainty_present": flags["uncertainty_present"],
            "is_bayesian":         flags["is_bayesian"],
            "visualisation_needed":flags["visualisation_needed"],
            "confidence":          round(r["score"], 4),
            "error":               None,
        }
    except Exception as exc:
        # Bug #11 fix: surface the error in the thalamus slot so PFC can see it
        return {
            "has_statistics":      False,
            "stat_type":           "none",
            "data_present":        False,
            "uncertainty_present": False,
            "is_bayesian":         False,
            "visualisation_needed":False,
            "confidence":          0.0,
            "error":               f"agent_13_error: {exc}",
        }


def run_tests():
    TESTS = [
        "What is the mean of 4, 7, 13, 2, and 9?",
        "Is the p-value significant? p = 0.032 at the 5% significance level.",
        "Fit a linear regression to predict house price.",
        "What is the probability of rolling a 6?",
        "Does this data follow a normal distribution?",
        "Solve for x: 2x + 5 = 13",
        "What is the capital of France?",
    ]
    print("\nInference test:")
    for t in TESTS:
        print(f"  Input:  {t}")
        print(f"  Output: {analyse_statistics(t)}\n")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if _ARGS.train:
        train()
    if _ARGS.infer:
        run_tests()
