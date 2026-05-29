import sys
import os
import importlib

# Try to load real sklearn.metrics
orig_sys_path = list(sys.path)
sys.path = [p for p in sys.path if "mvp_agents" not in p]

saved_modules = {}
for name in list(sys.modules.keys()):
    if name == "sklearn" or name.startswith("sklearn."):
        saved_modules[name] = sys.modules[name]
        del sys.modules[name]

real_metrics = None
try:
    real_metrics = importlib.import_module("sklearn.metrics")
    globals().update({k: v for k, v in real_metrics.__dict__.items() if not k.startswith("__")})
except ImportError:
    pass
finally:
    sys.path = orig_sys_path
    sys.modules.update(saved_modules)

# Custom or fallback implementations
if real_metrics is None or not hasattr(real_metrics, "accuracy_score"):
    def accuracy_score(y_true, y_pred, *, normalize=True, sample_weight=None):
        """
        Pure Python implementation of accuracy_score.
        """
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must be of equal length")
        correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
        if normalize:
            return correct / len(y_true) if y_true else 0.0
        return correct

