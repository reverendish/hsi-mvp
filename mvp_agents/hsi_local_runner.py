#!/usr/bin/env python3
"""
HSI MVP — Local Runner
------------------------------------------------------------
Run the full HSI MVP pipeline locally using Ollama for the PFC
and locally-loaded DeBERTa classifiers for agents 01–21.

PRE-REQUISITES:
  1. Models downloaded from Google Drive to ~/hsi_mvp/models/
     (See the workflow doc for the exact rsync/rclone command)
  2. Ollama installed: https://ollama.ai
  3. PFC model pulled: ollama pull qwen2.5:7b-instruct
  4. Python deps installed: pip install transformers torch accelerate

USAGE:
  # Interactive mode
  python hsi_local_runner.py

  # Single query
  python hsi_local_runner.py --query "What is the capital of France?"

  # Different Ollama model
  HSI_OLLAMA_MODEL=llama3.1:8b python hsi_local_runner.py

  # Different models directory
  HSI_MODELS_DIR=/path/to/models python hsi_local_runner.py

ENVIRONMENT VARIABLES:
  HSI_RUNTIME      = local         (auto-detected, but can be forced)
  HSI_OLLAMA_MODEL = qwen2.5:7b-instruct  (any Ollama model)
  OLLAMA_HOST      = http://localhost:11434
  HSI_MODELS_DIR   = ~/hsi_mvp/models
  HSI_VERBOSE      = 1             (set to 0 to suppress pipeline trace)
"""

import os, sys, json, argparse, time

# ── Environment setup ─────────────────────────────────────────────────────────
os.environ.setdefault("HSI_RUNTIME", "local")

HSI_MODELS_DIR = os.environ.get(
    "HSI_MODELS_DIR",
    os.path.expanduser("~/hsi_mvp/models")
)
OLLAMA_MODEL   = os.environ.get("HSI_OLLAMA_MODEL", "qwen2.5:7b-instruct")
VERBOSE        = os.environ.get("HSI_VERBOSE", "1") == "1"

# Override DRIVE_ROOT so the pipeline finds models in the right place
# hsi_mvp_22_pfc.py uses DRIVE_ROOT/models/* — we set DRIVE_ROOT = parent of models/
DRIVE_ROOT_LOCAL = os.path.dirname(HSI_MODELS_DIR)
os.environ["HSI_DRIVE_ROOT"] = DRIVE_ROOT_LOCAL

# Add the directory containing the HSI scripts to sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


# ── Dependency check ──────────────────────────────────────────────────────────
def check_dependencies():
    missing = []
    try:
        import torch
        import transformers
    except ImportError:
        missing.append("transformers torch")

    if missing:
        print("Missing Python dependencies. Install with:")
        print(f"  pip install {' '.join(missing)}")
        sys.exit(1)

    # Check Ollama
    import urllib.request, urllib.error
    ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    try:
        urllib.request.urlopen(f"{ollama_host}/api/tags", timeout=3)
    except urllib.error.URLError:
        print(f"✗ Ollama not running at {ollama_host}")
        print(f"  Start it:  ollama serve")
        print(f"  Pull PFC:  ollama pull {OLLAMA_MODEL}")
        sys.exit(1)

    print("✓ Dependencies OK")


# ── Model directory check ─────────────────────────────────────────────────────
def check_models():
    required = [
        "format_detector",
        "language_detector",
        "encoding_quality",
        "text_input_router",
        "sense_meta_router",
        "syntax_parser_parse_type",
        "syntax_parser_clause_type",
        "pragmatics_intent",
        "language_router",
        "math_domain_router",
    ]
    optional = [
        "semantic_role_labeller",
        "entity_relation_extractor",
        "sentiment_affect",
        "arithmetic",
        "symbolic_algebra",
        "statistics_probability",
        "logic",
    ]

    if not os.path.exists(HSI_MODELS_DIR):
        print(f"✗ Models directory not found: {HSI_MODELS_DIR}")
        print(f"  Set HSI_MODELS_DIR or download models from Drive first.")
        print(f"  See workflow doc: step 4 (Download from Drive)")
        sys.exit(1)

    missing_required = []
    for m in required:
        if not os.path.exists(os.path.join(HSI_MODELS_DIR, m)):
            missing_required.append(m)

    missing_optional = []
    for m in optional:
        if not os.path.exists(os.path.join(HSI_MODELS_DIR, m)):
            missing_optional.append(m)

    if missing_required:
        print(f"✗ Missing required models in {HSI_MODELS_DIR}:")
        for m in missing_required:
            print(f"    {m}/")
        print(f"\n  Train these in Colab first, then download to {HSI_MODELS_DIR}")
        sys.exit(1)

    if missing_optional:
        print(f"⚠  Optional models not found (pipeline will use defaults):")
        for m in missing_optional:
            print(f"    {m}/")

    print(f"✓ Models found in {HSI_MODELS_DIR}")
    return len(missing_optional) == 0


# ── Pipeline wrapper ──────────────────────────────────────────────────────────
def run_query(query: str, verbose: bool = True) -> dict:
    """
    Run a query through the full HSI MVP pipeline.
    Imports the PFC module (which auto-detects local runtime).
    """
    # Patch DRIVE_ROOT in the PFC module so it finds local models
    import importlib

    # Temporarily set env var so pfc module reads correct paths
    os.environ["HSI_RUNTIME"] = "local"

    # Import the pipeline
    try:
        import hsi_mvp_22_pfc as pfc_module
    except ImportError as e:
        print(f"✗ Could not import hsi_mvp_22_pfc: {e}")
        print(f"  Make sure hsi_mvp_22_pfc.py is in the same directory as this script")
        sys.exit(1)

    # Override DRIVE_ROOT in the module so it reads from local models dir
    pfc_module.DRIVE_ROOT = DRIVE_ROOT_LOCAL

    result = pfc_module.run_mvp_pipeline(query, verbose=verbose)
    return result


# ── Interactive REPL ──────────────────────────────────────────────────────────
def interactive_repl():
    print(f"\n{'='*60}")
    print(f"  HSI MVP — Local Interactive Mode")
    print(f"  PFC:    Ollama ({OLLAMA_MODEL})")
    print(f"  Models: {HSI_MODELS_DIR}")
    print(f"{'='*60}")
    print(f"  Type your query and press Enter.")
    print(f"  Commands: :verbose on/off | :model <name> | :quit")
    print(f"{'='*60}\n")

    verbose = VERBOSE
    history = []

    while True:
        try:
            query = input("HSI> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if not query:
            continue

        # REPL commands
        if query.startswith(":"):
            parts = query[1:].split()
            cmd   = parts[0].lower() if parts else ""
            if cmd in ("quit", "exit", "q"):
                print("Bye.")
                break
            elif cmd == "verbose":
                verbose = (len(parts) < 2 or parts[1].lower() not in ("off", "0", "false"))
                print(f"Verbose: {verbose}")
            elif cmd == "model":
                if len(parts) > 1:
                    os.environ["HSI_OLLAMA_MODEL"] = parts[1]
                    print(f"Ollama model set to: {parts[1]}")
                    print("(Reload the script to apply)")
                else:
                    print(f"Current model: {os.environ.get('HSI_OLLAMA_MODEL', OLLAMA_MODEL)}")
            elif cmd == "history":
                for i, (q, r) in enumerate(history, 1):
                    print(f"\n[{i}] Q: {q[:60]}")
                    print(f"     A: {r[:100]}...")
            else:
                print(f"Unknown command: {cmd}. Available: :verbose :model :history :quit")
            continue

        # Run pipeline
        t0 = time.time()
        result = run_query(query, verbose=verbose)
        elapsed = time.time() - t0

        if not verbose:
            # Clean output if verbose is off
            print(f"\n{result['response']}\n")
            print(f"[{elapsed:.1f}s | PFC: {result['latency_s']}s | "
                  f"{result['thalamus_slots']} thalamus slots]")

        history.append((query, result['response']))


# ── Benchmark mode ────────────────────────────────────────────────────────────
BENCHMARK_QUERIES = [
    ("language", "What is the difference between a metaphor and a simile?"),
    ("math",     "What is 347 multiplied by 28?"),
    ("mixed",    "If a train travels 120 miles in 2 hours, explain why its speed is 60 mph."),
    ("code",     "def fib(n): return n if n <= 1 else fib(n-1) + fib(n-2)"),
    ("social",   "Could you perhaps help me understand something I'm struggling with?"),
]

def run_benchmark():
    print(f"\n{'='*60}")
    print(f"  HSI MVP — Benchmark Mode")
    print(f"{'='*60}\n")
    results = []
    for category, query in BENCHMARK_QUERIES:
        print(f"\n[{category.upper()}] {query[:60]}...")
        r = run_query(query, verbose=False)
        results.append({
            "category":       category,
            "query":          query,
            "response":       r["response"][:200],
            "latency_total":  r["total_latency_s"],
            "latency_pfc":    r["latency_s"],
            "thalamus_slots": r["thalamus_slots"],
        })
        print(f"  Response:  {r['response'][:120]}...")
        print(f"  Total: {r['total_latency_s']}s | PFC: {r['latency_s']}s | "
              f"Slots: {r['thalamus_slots']}")

    print(f"\n{'='*60}")
    print(f"  Benchmark Summary")
    print(f"{'='*60}")
    total_times = [r["latency_total"] for r in results]
    print(f"  Queries:       {len(results)}")
    print(f"  Avg latency:   {sum(total_times)/len(total_times):.2f}s")
    print(f"  Min latency:   {min(total_times):.2f}s")
    print(f"  Max latency:   {max(total_times):.2f}s")

    # Save results
    bench_path = os.path.join(DRIVE_ROOT_LOCAL, "logs", "benchmark_results.json")
    os.makedirs(os.path.dirname(bench_path), exist_ok=True)
    with open(bench_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: {bench_path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HSI MVP Local Runner")
    parser.add_argument("--query",     type=str,  help="Single query (non-interactive)")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark suite")
    parser.add_argument("--check",     action="store_true", help="Check deps and models only")
    parser.add_argument("--no-verbose",action="store_true", help="Suppress pipeline trace")
    args = parser.parse_args()

    # Always check deps first
    check_dependencies()
    all_models_present = check_models()

    if args.check:
        print("\n✓ All checks passed." if all_models_present else "\n⚠  Some optional models missing.")
        sys.exit(0)

    verbose = VERBOSE and not args.no_verbose

    if args.benchmark:
        run_benchmark()
    elif args.query:
        result = run_query(args.query, verbose=verbose)
        if not verbose:
            print(f"\n{result['response']}")
    else:
        interactive_repl()
