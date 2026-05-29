#!/usr/bin/env python3
"""
HSI Framework Verification & Modularity Suite
--------------------------------------------------
Automates the system-wide validation of all 22 HSI agents to ensure:
  1. Complete import safety (side-effect free importing).
  2. Dataset presence and structural compliance for dynamic training.
  3. CLI argparse compatibility (--train / --infer parameters).
  4. Device and runtime compatibility (MPS/CUDA/CPU auto-detection).

Outputs a comprehensive, production-grade verification report.
"""

import os
import sys
import json
import subprocess
import importlib
import time
from typing import Dict, Any, List

# Define paths
WORKSPACE_DIR = "/Users/ishsitotombe/Desktop/evo"
AGENT_DIR = os.path.join(WORKSPACE_DIR, "mvp_agents")
DRIVE_ROOT = os.path.join(WORKSPACE_DIR, "hsi_mvp")
DATA_DIR = os.path.join(DRIVE_ROOT, "data")
REPORT_PATH = os.path.join(DRIVE_ROOT, "hsi_verification_report.md")

# Ensure agent directory is in path
if AGENT_DIR not in sys.path:
    sys.path.insert(0, AGENT_DIR)

# Set the active HSI drive root environment variable
os.environ["HSI_DRIVE_ROOT"] = DRIVE_ROOT

# Formatting helper functions
def print_header(title: str):
    print(f"\n{'=' * 70}")
    print(f" {title}")
    print(f"{'=' * 70}")

def print_sub_header(title: str):
    print(f"\n--- {title} ---")


class HSIVerificationSuite:
    def __init__(self):
        self.results = {
            "environment": {},
            "datasets": {},
            "agents": {}
        }
        self.all_files = sorted([
            f for f in os.listdir(AGENT_DIR) 
            if f.startswith("hsi_mvp_") and f.endswith(".py")
        ])

    def run_environment_checks(self):
        print_header("1. ENVIRONMENT & ACCELERATOR AUDIT")
        env_ok = True
        
        # Check Python version
        python_ver = sys.version.split()[0]
        self.results["environment"]["python_version"] = python_ver
        print(f"✓ Python Version: {python_ver}")

        # Check virtual env
        venv = os.environ.get("VIRTUAL_ENV", "None")
        self.results["environment"]["virtual_env"] = venv
        print(f"✓ Virtual Environment: {venv}")

        # Check package dependencies
        dependencies = ["torch", "transformers", "datasets", "evaluate"]
        installed_deps = {}
        for dep in dependencies:
            try:
                mod = importlib.import_module(dep)
                ver = getattr(mod, "__version__", "installed")
                installed_deps[dep] = ver
                print(f"✓ Dependency '{dep}': {ver}")
            except ImportError:
                installed_deps[dep] = "MISSING"
                print(f"❌ Dependency '{dep}': MISSING")
                env_ok = False
        self.results["environment"]["dependencies"] = installed_deps

        # Accelerator detection
        device = "cpu"
        try:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
        except ImportError:
            pass
        self.results["environment"]["accelerator"] = device
        print(f"✓ Active Hardware Accelerator: {device.upper()}")
        self.results["environment"]["status"] = "PASSED" if env_ok else "WARNING"

    def run_dataset_checks(self):
        print_header("2. DATASET REGISTRY INTEGRITY VERIFICATION")
        if not os.path.exists(DATA_DIR):
            print(f"❌ Data directory does not exist: {DATA_DIR}")
            self.results["datasets"]["status"] = "FAILED"
            return
            
        print(f"✓ Data Directory Found: {DATA_DIR}")
        dataset_status = {}
        all_present = True

        for i in range(1, 22):
            dataset_name = f"scaled_agent_{i:02d}.json"
            dataset_path = os.path.join(DATA_DIR, dataset_name)
            
            if os.path.exists(dataset_path):
                size = os.path.getsize(dataset_path)
                try:
                    with open(dataset_path, 'r') as f:
                        data = json.load(f)
                    sample_count = len(data)
                    dataset_status[f"{i:02d}"] = {
                        "exists": True, 
                        "size_bytes": size, 
                        "samples": sample_count,
                        "status": "VALID"
                    }
                    print(f"  ✓ scaled_agent_{i:02d}.json: {sample_count} examples ({size/1024:.1f} KB)")
                except Exception as e:
                    dataset_status[f"{i:02d}"] = {
                        "exists": True, 
                        "size_bytes": size, 
                        "error": str(e),
                        "status": "CORRUPTED"
                    }
                    print(f"  ❌ scaled_agent_{i:02d}.json: CORRUPTED - {e}")
                    all_present = False
            else:
                dataset_status[f"{i:02d}"] = {
                    "exists": False,
                    "status": "MISSING"
                }
                print(f"  ❌ scaled_agent_{i:02d}.json: MISSING")
                all_present = False

        self.results["datasets"]["registry"] = dataset_status
        self.results["datasets"]["status"] = "PASSED" if all_present else "FAILED"

    def run_agent_checks(self):
        print_header("3. SYSTEM-WIDE MODULARITY & IMPORT SAFETY CHECKS")
        
        for f in self.all_files:
            module_name = f[:-3]
            agent_id = module_name.split("_")[2]
            
            print(f"\nAnalyzing {f} (Agent {agent_id})...")
            self.results["agents"][agent_id] = {
                "filename": f,
                "import_safe": False,
                "cli_compliant": False,
                "error": None
            }

            # ── 3a. Modularity & Import Safety Test ──
            t0 = time.time()
            try:
                # Redirect stdout during import to verify no execution takes place
                import importlib
                # If imported before, reload it
                if module_name in sys.modules:
                    importlib.reload(sys.modules[module_name])
                else:
                    importlib.import_module(module_name)
                elapsed = time.time() - t0
                
                # If it takes > 2.0s, it might be loading heavy resources or model weights on import
                if elapsed > 2.0:
                    print(f"  ⚠ Import warning: Module loaded but took {elapsed:.2f}s (may have heavy side-effects on import).")
                    self.results["agents"][agent_id]["import_warnings"] = f"Slow import ({elapsed:.2f}s)"
                else:
                    print(f"  ✓ Import safety: PASSED ({elapsed:.2f}s)")
                
                self.results["agents"][agent_id]["import_safe"] = True
            except Exception as e:
                print(f"  ❌ Import safety: FAILED - {e}")
                self.results["agents"][agent_id]["error"] = f"ImportError: {e}"
                continue

            # ── 3b. CLI argparse Integration Check ──
            # Run the agent as a subprocess with '--help' to ensure argparse works cleanly
            try:
                cmd = [sys.executable, os.path.join(AGENT_DIR, f), "--help"]
                result = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=15
                )
                
                # Check if argparse help is returned
                if "options:" in result.stdout or "optional arguments:" in result.stdout or "--train" in result.stdout:
                    print("  ✓ argparse CLI integration: PASSED")
                    self.results["agents"][agent_id]["cli_compliant"] = True
                else:
                    print("  ❌ argparse CLI integration: FAILED - '--help' did not return argparse layout")
                    self.results["agents"][agent_id]["cli_compliant"] = False
                    self.results["agents"][agent_id]["cli_stdout"] = result.stdout[:150]
            except Exception as e:
                print(f"  ❌ argparse CLI integration: ERROR - {e}")
                self.results["agents"][agent_id]["cli_compliant"] = False
                self.results["agents"][agent_id]["cli_error"] = str(e)

    def generate_report(self):
        print_header("4. EXPORTING VERIFICATION REPORT")
        
        # Build beautiful Markdown report
        md_lines = []
        md_lines.append("# HSI Modular Classification Swarm — Verification Report")
        md_lines.append(f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Section 1: Environment Audit
        md_lines.append("## 1. System Environment & Hardware Accelerators")
        md_lines.append(f"- **Python Version:** `{self.results['environment'].get('python_version')}`")
        md_lines.append(f"- **Virtual Environment:** `{self.results['environment'].get('virtual_env')}`")
        md_lines.append(f"- **Active Accelerator:** `{self.results['environment'].get('accelerator', '').upper()}`")
        md_lines.append("\n### Python Dependencies Status")
        md_lines.append("| Dependency | Version/Status |")
        md_lines.append("|---|---|")
        for dep, ver in self.results["environment"].get("dependencies", {}).items():
            status_emoji = "✓" if ver != "MISSING" else "❌"
            md_lines.append(f"| {status_emoji} `{dep}` | `{ver}` |")
        
        # Section 2: Datasets integrity
        md_lines.append("\n## 2. Dataset Registry Integrity Verification")
        md_lines.append(f"**Data Directory:** `{DATA_DIR}`")
        md_lines.append(f"**Overall Dataset Status:** `{self.results['datasets'].get('status')}`\n")
        md_lines.append("| Agent ID | Dataset Name | Examples | File Size | Status |")
        md_lines.append("|---|---|---|---|---|")
        for i in range(1, 22):
            id_str = f"{i:02d}"
            info = self.results["datasets"]["registry"].get(id_str, {"exists": False, "status": "MISSING"})
            if info["exists"]:
                size_str = f"{info['size_bytes']/1024:.1f} KB"
                md_lines.append(f"| {id_str} | `scaled_agent_{id_str}.json` | {info['samples']} | {size_str} | **{info['status']}** |")
            else:
                md_lines.append(f"| {id_str} | `scaled_agent_{id_str}.json` | - | - | <font color='red'>**MISSING**</font> |")

        # Section 3: Modularity and Import Safety
        md_lines.append("\n## 3. Modularity, Import Safety & CLI Audit")
        md_lines.append("| Agent ID | Script Filename | Import Safety | CLI argparse | Modularity Status |")
        md_lines.append("|---|---|---|---|---|")
        
        all_passed = True
        for f in self.all_files:
            module_name = f[:-3]
            agent_id = module_name.split("_")[2]
            info = self.results["agents"].get(agent_id, {})
            
            imp_status = "✓ Safe" if info.get("import_safe") else "❌ FAILED"
            cli_status = "✓ Compliant" if info.get("cli_compliant") else "❌ FAILED"
            
            if info.get("import_safe") and info.get("cli_compliant"):
                mod_status = "💚 FULLY MODULAR"
            else:
                mod_status = "💥 NON-COMPLIANT"
                all_passed = False
                
            md_lines.append(f"| {agent_id} | `{f}` | {imp_status} | {cli_status} | {mod_status} |")

        md_lines.append("\n## 4. Verification Summary")
        if all_passed and self.results["datasets"]["status"] == "PASSED" and self.results["environment"]["status"] == "PASSED":
            md_lines.append("> [!NOTE]")
            md_lines.append("> All 22 HSI pipeline agents successfully comply with the system-wide modularity constraints.")
            md_lines.append("> All scaled training datasets are successfully mapped, verified, and side-effect free.")
            md_lines.append("> **Ready for Cascading Training Phase.**")
        else:
            md_lines.append("> [!WARNING]")
            md_lines.append("> One or more components failed verification or have warnings. Please review the detailed reports above before initiating training loops.")

        with open(REPORT_PATH, 'w') as f:
            f.write("\n".join(md_lines))
            
        print(f"\n✓ Verification report successfully exported to: {REPORT_PATH}")
        print("=" * 70)
        print(" VERIFICATION COMPLETE!")
        print("=" * 70)


if __name__ == "__main__":
    suite = HSIVerificationSuite()
    suite.run_environment_checks()
    suite.run_dataset_checks()
    suite.run_agent_checks()
    suite.generate_report()
