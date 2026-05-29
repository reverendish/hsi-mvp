#!/usr/bin/env python3
"""
HSI Swarm Cascading Retraining Orchestrator
--------------------------------------------------
Automates the sequential retraining sequence of all 21 classification nodes.
Ensures correct ordering, robust process separation, and individual isolation logging.
"""

import os
import sys
import subprocess
import time
import argparse
from typing import List, Dict, Any

WORKSPACE_DIR = "/Users/ishsitotombe/Desktop/evo"
AGENT_DIR = os.path.join(WORKSPACE_DIR, "mvp_agents")
DRIVE_ROOT = os.environ.get("HSI_DRIVE_ROOT", os.path.join(WORKSPACE_DIR, "hsi_mvp"))
LOG_DIR = os.path.join(DRIVE_ROOT, "training_logs")

# Cascading order definition (starting from root classification down to leaf node groups)
TRAINING_SEQUENCE = [
    # Level 1: Input Perception Swarm & Root Router
    ("21", "hsi_mvp_21_sense_meta_router.py", "Sense Meta Router (Root Router)"),
    ("01", "hsi_mvp_01_format_detector.py", "Format Detector"),
    ("02", "hsi_mvp_02_language_detector.py", "Language Detector"),
    ("03", "hsi_mvp_03_encoding_quality.py", "Encoding Quality Detector"),
    ("04", "hsi_mvp_04_text_input_router.py", "Text Input Router"),
    
    # Level 2: Language Processing Swarm
    ("10", "hsi_mvp_10_language_router.py", "Language Domain Router"),
    ("05", "hsi_mvp_05_syntax_parser.py", "Syntax Parser"),
    ("06", "hsi_mvp_06_semantic_role_labeller.py", "Semantic Role Labeller"),
    ("07", "hsi_mvp_07_pragmatics_intent.py", "Pragmatics Intent Classifier"),
    ("08", "hsi_mvp_08_entity_relation_extractor.py", "Entity & Relation Extractor"),
    ("09", "hsi_mvp_09_sentiment_affect.py", "Sentiment & Affect Analyser"),
    ("19", "hsi_mvp_19_coreference_resolver.py", "Coreference Resolver"),
    ("20", "hsi_mvp_20_discourse_structure.py", "Discourse Structure Analyser"),
    
    # Level 3: Math & Logic Reasoning Swarm
    ("15", "hsi_mvp_15_math_domain_router.py", "Math Domain Router"),
    ("11", "hsi_mvp_11_arithmetic.py", "Arithmetic Solver"),
    ("12", "hsi_mvp_12_symbolic_algebra.py", "Symbolic Algebra Resolver"),
    ("13", "hsi_mvp_13_statistics_probability.py", "Statistics & Probability Solver"),
    ("14", "hsi_mvp_14_logic.py", "Formal Logic Engine"),
    ("16", "hsi_mvp_16_geometry_spatial.py", "Geometry & Spatial Reasoner"),
    
    # Level 4: Advanced Reasoning Swarm
    ("17", "hsi_mvp_17_causal_inference.py", "Causal Inference Engine"),
    ("18", "hsi_mvp_18_constraint_satisfaction.py", "Constraint Satisfaction Solver"),
]

def parse_args():
    p = argparse.ArgumentParser(description="HSI Cascading Retraining Orchestrator")
    p.add_argument("--dry-run", action="store_true", help="Print the training schedule and commands without running them")
    p.add_argument("--agents", nargs="+", help="Train specific agents by ID (e.g. 01 02 21)")
    p.add_argument("--range", help="Train a range of steps (e.g. 1-5)")
    return p.parse_args()

def run_orchestration():
    args = parse_args()
    os.makedirs(LOG_DIR, exist_ok=True)
    os.environ["HSI_DRIVE_ROOT"] = DRIVE_ROOT

    # Filter sequence based on arguments
    sequence = TRAINING_SEQUENCE
    if args.agents:
        sequence = [s for s in sequence if s[0] in args.agents]
    elif args.range:
        try:
            start, end = map(int, args.range.split("-"))
            sequence = sequence[start-1:end]
        except Exception as e:
            print(f"❌ Invalid range format: {args.range}. Use format like '1-5'.")
            sys.exit(1)

    print("=" * 80)
    print(" HSI SWARM CASCADING RETRAINING SYSTEM")
    print(f" Drive Root: {DRIVE_ROOT}")
    print(f" Target Sequence Length: {len(sequence)} agents")
    print("=" * 80)

    if args.dry_run:
        print("\n[DRY RUN] Scheduled Retraining Steps:")
        for idx, (agent_id, filename, desc) in enumerate(sequence, start=1):
            log_file = os.path.join(LOG_DIR, f"agent_{agent_id}_train.log")
            print(f"  Step {idx:02d} | Agent {agent_id:2s} | {desc:35s} | Log: {os.path.basename(log_file)}")
        print("\nDry-run complete. No models were retrained.")
        return

    # Execute training loop
    total_t0 = time.time()
    for idx, (agent_id, filename, desc) in enumerate(sequence, start=1):
        script_path = os.path.join(AGENT_DIR, filename)
        log_file = os.path.join(LOG_DIR, f"agent_{agent_id}_train.log")
        
        print(f"\n[{idx}/{len(sequence)}] Retraining Agent {agent_id} ({desc})...")
        print(f"  ↳ Script: {filename}")
        print(f"  ↳ Logging to: {log_file}")
        
        t0 = time.time()
        try:
            with open(log_file, "w") as log_f:
                # Spawn training subprocess
                proc = subprocess.Popen(
                    [sys.executable, script_path, "--train"],
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env=os.environ.copy()
                )
                
                # Monitor execution
                while proc.poll() is None:
                    elapsed = time.time() - t0
                    # Standard ML update message
                    print(f"\r  Training active... {elapsed:.1f}s elapsed", end="", flush=True)
                    time.sleep(1)
                    
            status = proc.returncode
            elapsed = time.time() - t0
            print(f"\r  ✓ Training complete in {elapsed:.1f}s (Exit code: {status})")
            
            if status != 0:
                print(f"  ❌ Agent {agent_id} training failed! Please inspect log: {log_file}")
                # Optional: break if root fails, but for swarm we might want to continue or exit
                sys.exit(status)
                
        except Exception as e:
            print(f"\n  ❌ Process spawn failure: {e}")
            sys.exit(1)

    total_elapsed = time.time() - total_t0
    print("\n" + "=" * 80)
    print(f" CASCADING RETRAINING SUCCESSFUL!")
    print(f" Total Retraining Time: {total_elapsed/60:.1f} minutes")
    print(f" All trained models saved to: {DRIVE_ROOT}/models/")
    print("=" * 80)

if __name__ == "__main__":
    run_orchestration()
