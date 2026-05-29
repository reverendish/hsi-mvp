# Mock sklearn package for offline training
import sys
import os
import importlib

# Transparently forward to real sklearn if installed
orig_sys_path = list(sys.path)
sys.path = [p for p in sys.path if "mvp_agents" not in p]

saved_modules = {}
for name in list(sys.modules.keys()):
    if name == "sklearn" or name.startswith("sklearn."):
        saved_modules[name] = sys.modules[name]
        del sys.modules[name]

try:
    real_sklearn = importlib.import_module("sklearn")
    globals().update({k: v for k, v in real_sklearn.__dict__.items() if not k.startswith("__")})
except ImportError:
    pass
finally:
    sys.path = orig_sys_path
    sys.modules.update(saved_modules)
