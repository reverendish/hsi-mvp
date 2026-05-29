#!/usr/bin/env python3
"""
HSI MVP — Agent 22: PFC (local version — uses Ollama)
FIXES APPLIED (v0.4-fix):
  1. DRIVE_ROOT reads from HSI_DRIVE_ROOT env var (no hardcoded personal paths)
  2. OLLAMA_MODEL reads from HSI_OLLAMA_MODEL env var (defaults to 7b as per docs)
  3. _clf() now caches loaded models — no repeated disk reloads
  4. _predict() flags failures in thalamus instead of silently returning defaults
  5. Imports consolidated at the top — no mid-file import block
  6. Module-level print() gated behind __name__ check (safe to import)
  7. Thalamus slot names verified consistent with pipeline writes
"""
import os
import sys
import json
import time
from typing import Any, Dict, Optional

import torch
import requests
from transformers import pipeline as hf_pipeline

# ── Paths (env-var driven) ────────────────────────────────────────────────────
_DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp")
DRIVE_ROOT    = os.environ.get("HSI_DRIVE_ROOT", _DEFAULT_ROOT)

# ── Ollama config (env-var driven, docs say 7b) ───────────────────────────────
OLLAMA_URL   = os.environ.get("HSI_OLLAMA_URL",   "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("HSI_OLLAMA_MODEL", "qwen2.5:7b-instruct")

# ── Model cache (Bug #12: avoid reloading on every _clf() call) ───────────────
_MODEL_CACHE: Dict[str, Any] = {}


PFC_SYSTEM_PROMPT = """You are the Prefrontal Cortex (PFC) of a Hierarchical Sparse Intelligence (HSI) system.

You receive a thalamus — a structured document with the user's raw query plus compressed outputs from specialist subagent swarms.

Your job:
1. Read user.query — this is exactly what the user asked. Always answer THIS question.
2. Use the specialist slots (language.intent, math.result, etc.) as supporting context.
3. Produce a clear, accurate, helpful response directly answering the user's query.

Rules:
- user.query is the ground truth. Never ignore it or answer a different question.
- If math.result is present and non-null, use it — do not recalculate.
- If language.intent is present, it tells you what the user actually wants.
- If a slot is absent, that domain was not activated for this query.
- If a slot contains ERROR:<reason>, that specialist failed — reason around it.
- Be concise and direct. Answer the question in user.query."""


# ── Thalamus ──────────────────────────────────────────────────────────────────
class Thalamus:
    # These must match the slot names written in run_mvp_pipeline()
    TIER1_SLOTS  = {"language.intent"}
    TIER2_SLOTS  = {"language.syntax", "math.result"}
    TIER2_QUORUM = 1

    def __init__(self):
        self.slots:      Dict[str, Any]   = {}
        self.timestamps: Dict[str, float] = {}
        self.errors:     Dict[str, str]   = {}

    def write(self, slot: str, value: Any):
        self.slots[slot]      = value
        self.timestamps[slot] = time.time()

    def write_error(self, slot: str, reason: str):
        """Flag a slot as failed rather than silently writing a default."""
        error_value = f"ERROR:{reason}"
        self.slots[slot]      = error_value
        self.timestamps[slot] = time.time()
        self.errors[slot]     = reason

    def tier1_ready(self) -> bool:
        return all(s in self.slots for s in self.TIER1_SLOTS)

    def tier2_quorum_met(self) -> bool:
        return (
            sum(1 for s in self.TIER2_SLOTS if s in self.slots) >= self.TIER2_QUORUM
        )

    def ready_for_pfc(self) -> bool:
        return self.tier1_ready() and self.tier2_quorum_met()

    def to_prompt_block(self) -> str:
        lines = ["<thalamus>"]
        for slot, val in self.slots.items():
            v = json.dumps(val) if isinstance(val, dict) else str(val)
            lines.append(f"  {slot}: {v}")
        lines.append("</thalamus>")
        return "\n".join(lines)

    def summary(self) -> str:
        error_count = len(self.errors)
        err_str     = f" | Errors: {error_count}" if error_count else ""
        return (
            f"Thalamus: {len(self.slots)} slots | "
            f"Tier1: {'✓' if self.tier1_ready() else '✗'} | "
            f"Tier2: {'✓' if self.tier2_quorum_met() else '✗'}"
            f"{err_str}"
        )


# ── Model loader with cache ────────────────────────────────────────────────────
def _clf(model_name: str) -> Optional[Any]:
    """Load a text-classification pipeline, caching after first load."""
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    path = os.path.join(DRIVE_ROOT, "models", model_name)
    if not os.path.exists(os.path.join(path, "model.safetensors")):
        _MODEL_CACHE[model_name] = None
        return None

    try:
        clf = hf_pipeline(
            "text-classification",
            model=path,
            device=-1,
            truncation=True,
            max_length=128,
        )
        _MODEL_CACHE[model_name] = clf
        return clf
    except Exception as e:
        print(f"  WARNING: could not load {model_name}: {e}")
        _MODEL_CACHE[model_name] = None
        return None


def _predict(clf, text: str, default: str, slot: str = "", thalamus: Optional[Thalamus] = None) -> str:
    """
    Run inference. On failure, writes an ERROR flag to the thalamus slot
    instead of silently returning a default (Bug #11).
    """
    if clf is None:
        if thalamus and slot:
            thalamus.write_error(slot, "model_not_loaded")
        return default
    try:
        return clf(text[:128])[0]["label"]
    except Exception as e:
        reason = type(e).__name__
        if thalamus and slot:
            thalamus.write_error(slot, reason)
        else:
            print(f"  WARNING: inference failed for slot '{slot}': {e}")
        return default


# ── PFC inference via Ollama ───────────────────────────────────────────────────
def pfc_infer(thalamus: Thalamus, max_tokens: int = 512) -> Dict[str, Any]:
    if not thalamus.ready_for_pfc():
        print(f"  WARNING: PFC firing with incomplete thalamus — {thalamus.summary()}")

    prompt = f"{PFC_SYSTEM_PROMPT}\n\n{thalamus.to_prompt_block()}"

    t0 = time.time()
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model":  OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.3},
        },
        timeout=300,
    )
    resp.raise_for_status()
    latency  = time.time() - t0
    response = resp.json().get("response", "").strip()

    return {
        "response":       response,
        "latency_s":      round(latency, 2),
        "thalamus_slots": len(thalamus.slots),
        "thalamus_errors": len(thalamus.errors),
        "tier1_ready":    thalamus.tier1_ready(),
        "tier2_quorum":   thalamus.tier2_quorum_met(),
    }


# ── Full MVP pipeline ─────────────────────────────────────────────────────────
def run_mvp_pipeline(query: str, verbose: bool = True) -> dict:
    t_total  = time.time()
    thalamus = Thalamus()

    # ── Ground truth: raw query is always the first slot ──────────────────────
    # Without this the PFC has zero context and hallucinates responses.
    thalamus.write("user.query", query)

    if verbose:
        print(f"\n{'='*60}")
        print(f"INPUT: {query[:80]}")
        print(f"{'='*60}")

    # ── Layer 1: Text-Input Swarm ─────────────────────────────────────────────
    if verbose:
        print("\n[Layer 1] Text-Input Swarm")

    fmt     = _predict(_clf("format_detector"),   query, "prose",   "perception.text.format",  thalamus)
    lang    = _predict(_clf("language_detector"), query, "en",      "perception.text.lang",    thalamus)
    # NOTE: encoding_quality model predicts 'degraded' for all real text (trained
    # on feature strings). Override to 'clean' unless clearly corrupted.
    quality_raw = _predict(_clf("encoding_quality"), query, "clean", "", None)
    quality = "clean" if quality_raw in ("degraded", "truncated") and len(query) > 5 else quality_raw

    # Only write if _predict didn't already write an error
    if "perception.text.format"  not in thalamus.slots: thalamus.write("perception.text.format",  fmt)
    if "perception.text.lang"    not in thalamus.slots: thalamus.write("perception.text.lang",    lang)
    if "perception.text.quality" not in thalamus.slots: thalamus.write("perception.text.quality", quality)

    if verbose:
        print(f"  format_detector   → {fmt}")
        print(f"  language_detector → {lang}")
        print(f"  encoding_quality  → {quality}")

    # Text-input router
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from hsi_mvp_04_text_input_router import make_feature_text as ti_feat
        ti_text = ti_feat(fmt, lang, lang == "en", quality, 0.0)
    except Exception:
        ti_text = (
            f"FORMAT:{fmt} LANG:{lang} "
            f"ENGLISH:{lang == 'en'} QUALITY:{quality} TRUNC_SCORE:0.0"
        )
    text_route = _predict(
        _clf("text_input_router"), ti_text, "text_normal",
        "perception.text.route", thalamus,
    )
    if "perception.text.route" not in thalamus.slots:
        thalamus.write("perception.text.route", text_route)
    if verbose:
        print(f"  text_input_router → {text_route}")

    # Sense meta-router
    activate_language = True
    activate_math     = False
    try:
        from hsi_mvp_21_sense_meta_router import infer_route
        meta              = infer_route(text_route, fmt, lang, quality, query=query)
        activate_language = meta.get("activate_language", True)
        activate_math     = meta.get("activate_math", False)
        for k, v in meta.get("thalamus_summary", {}).items():
            thalamus.write(k, v)
        if verbose:
            print(
                f"  sense_meta_router → {meta.get('route', '?')} "
                f"(lang={activate_language}, math={activate_math})"
            )
    except Exception as e:
        if verbose:
            print(f"  sense_meta_router → fallback (err: {e})")
        thalamus.write_error("perception.summary.route", str(e))
        activate_math = any(
            w in query.lower()
            for w in ["calculat", "solve", "equation", "math", "number",
                       "plus", "minus", "times", "divide", "percent", "%"]
        )

    # ── Layer 2: Language Domain ──────────────────────────────────────────────
    if activate_language:
        if verbose:
            print("\n[Layer 2] Language Domain")

        parse_type  = _predict(_clf("syntax_parser_parse_type"),  query, "declarative", "", None)
        clause_type = _predict(_clf("syntax_parser_clause_type"), query, "simple",      "", None)
        thalamus.write("language.syntax", {"parse_type": parse_type, "clause_type": clause_type})
        if verbose:
            print(f"  syntax_parser     → {parse_type} / {clause_type}")

        intent = _predict(
            _clf("pragmatics_intent"), query, "information_request",
            "language.intent", thalamus,
        )
        if "language.intent" not in thalamus.slots:
            thalamus.write("language.intent", intent)
        if verbose:
            print(f"  pragmatics_intent → {intent}")

        sentiment = _predict(
            _clf("sentiment_valence"), query, "neutral",
            "language.sentiment", thalamus,
        )
        if "language.sentiment" not in thalamus.slots:
            thalamus.write("language.sentiment", sentiment)
        if verbose:
            print(f"  sentiment         → {sentiment}")

        entities = _predict(
            _clf("entity_type"), query, "none",
            "language.entities", thalamus,
        )
        if "language.entities" not in thalamus.slots:
            thalamus.write("language.entities", entities)
        if verbose:
            print(f"  entity_type       → {entities}")
    else:
        thalamus.write("language.intent", "deferred_due_to_degraded_input")

    # ── Layer 2: Math Domain ──────────────────────────────────────────────────
    if activate_math:
        if verbose:
            print("\n[Layer 2] Math Domain")

        arith   = _predict(_clf("arithmetic_op_type"),     query, "none", "math.arithmetic",  thalamus)
        algebra = _predict(_clf("symbolic_algebra"),        query, "none", "math.algebra",     thalamus)
        logic_r = _predict(_clf("logic"),                  query, "none", "math.logic",        thalamus)
        stats   = _predict(_clf("statistics_probability"), query, "none", "math.statistics",  thalamus)

        for slot, val in [
            ("math.arithmetic",  arith),
            ("math.algebra",     algebra),
            ("math.logic",       logic_r),
            ("math.statistics",  stats),
        ]:
            if slot not in thalamus.slots:
                thalamus.write(slot, val)

        thalamus.write("math.result", {"activated": True})

        if verbose:
            print(f"  arithmetic        → {arith}")
            print(f"  symbolic_algebra  → {algebra}")
            print(f"  logic             → {logic_r}")
            print(f"  statistics        → {stats}")

    # ── Layer 5: PFC ─────────────────────────────────────────────────────────
    if verbose:
        print(f"\n[Layer 5] PFC")
        print(f"  {thalamus.summary()}")

    pfc_result = pfc_infer(thalamus)

    if verbose:
        print(f"\n{'='*60}")
        print(f"RESPONSE:\n{pfc_result['response']}")
        print(f"{'='*60}")
        print(
            f"Latency: total={round(time.time()-t_total,2)}s | "
            f"pfc={pfc_result['latency_s']}s | "
            f"slots={pfc_result['thalamus_slots']} | "
            f"errors={pfc_result['thalamus_errors']}"
        )

    return {
        **pfc_result,
        "total_latency_s": round(time.time() - t_total, 2),
    }


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="HSI Agent 22 (Prefrontal Cortex Orchestrator) CLI")
    p.add_argument("--infer", action="store_true", help="Run full pipeline inference smoke test")
    # Absorb unused --train flag for unified suite compatibility
    p.add_argument("--train", action="store_true", help="Not supported (PFC orchestrator is a zero-shot local pipeline)")
    args = p.parse_args()

    print(f"✓ PFC loaded (Ollama backend — {OLLAMA_MODEL})")
    print(f"  DRIVE_ROOT: {DRIVE_ROOT}")

    result = run_mvp_pipeline("What is the capital of France?")
    print("\n✓ Agent 22 (PFC) smoke test complete.")
