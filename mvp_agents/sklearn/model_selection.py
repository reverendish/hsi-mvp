import os
import random
import builtins
import sys
import importlib
from collections import defaultdict
from typing import List, Tuple, Any

import platform
_IS_MAC = platform.system() == "Darwin"

# Disable MPS only on macOS (broken with DeBERTa on Apple Silicon)
if _IS_MAC:
    try:
        import torch
        torch.backends.mps.is_available = lambda: False
        torch.backends.mps.is_built = lambda: False
    except ImportError:
        pass

# Try to load real sklearn.model_selection
orig_sys_path = list(sys.path)
sys.path = [p for p in sys.path if "mvp_agents" not in p]

saved_modules = {}
for name in list(sys.modules.keys()):
    if name == "sklearn" or name.startswith("sklearn."):
        saved_modules[name] = sys.modules[name]
        del sys.modules[name]

real_model_selection = None
try:
    real_model_selection = importlib.import_module("sklearn.model_selection")
    globals().update({k: v for k, v in real_model_selection.__dict__.items() if not k.startswith("__")})
except ImportError:
    pass
finally:
    sys.path = orig_sys_path
    sys.modules.update(saved_modules)

# Set MPS memory watermark to unlimited as a safety net (still prefer CPU below)
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

# Resolve local base model path from env var (Mac only — Colab downloads from HuggingFace)
_DRIVE_ROOT = os.environ.get("HSI_DRIVE_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hsi_mvp"))
_LOCAL_BASE = os.path.join(_DRIVE_ROOT, "deberta_base")

# Transparently patch transformers to redirect deberta-v3-small to our local sanitized base model
try:
    import transformers
    
    if _IS_MAC:
        # On Mac: redirect to local base model (avoids network downloads)
        original_tokenizer_from_pretrained = transformers.AutoTokenizer.from_pretrained
        def patched_tokenizer_from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
            if pretrained_model_name_or_path == "microsoft/deberta-v3-small":
                pretrained_model_name_or_path = _LOCAL_BASE
            return original_tokenizer_from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        transformers.AutoTokenizer.from_pretrained = patched_tokenizer_from_pretrained

        original_model_from_pretrained = transformers.AutoModelForSequenceClassification.from_pretrained
        def patched_model_from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
            if pretrained_model_name_or_path == "microsoft/deberta-v3-small":
                pretrained_model_name_or_path = _LOCAL_BASE
            return original_model_from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        transformers.AutoModelForSequenceClassification.from_pretrained = patched_model_from_pretrained

        if hasattr(transformers, "pipeline"):
            original_pipeline = transformers.pipeline
            def patched_pipeline(task=None, model=None, *args, **kwargs):
                if model == "microsoft/deberta-v3-small":
                    model = _LOCAL_BASE
                return original_pipeline(task=task, model=model, *args, **kwargs)
            transformers.pipeline = patched_pipeline

    # 4. Patch TrainingArguments via __post_init__ (dataclass hook — fires after all fields resolve)
    original_post_init = transformers.TrainingArguments.__post_init__
    def patched_post_init(self):
        original_post_init(self)
        
        # Enforce highly stable DeBERTa-v3-small hyperparameters globally (on both Mac and Colab CUDA)
        if self.learning_rate > 1e-5:
            print(f"[HSI Intercept] Stabilizing learning_rate: {self.learning_rate} -> 1e-5")
            self.learning_rate = 1e-5
            
        if self.adam_epsilon < 1e-6:
            print(f"[HSI Intercept] Stabilizing adam_epsilon: {self.adam_epsilon} -> 1e-6")
            self.adam_epsilon = 1e-6
            
        if _IS_MAC:
            # Force CPU on macOS to avoid MPS OOM / nan gradients
            self.per_device_train_batch_size = 8
            self.per_device_eval_batch_size = 16
            self.dataloader_num_workers = 0
            self.dataloader_pin_memory = False
            self.no_cuda = True
            self.use_mps_device = False
            self.use_cpu = True
    transformers.TrainingArguments.__post_init__ = patched_post_init
        
except ImportError:
    pass

# Transparently patch evaluate to avoid FileExistsError and offline download issue
try:
    import evaluate
    class DummyAccuracyMetric:
        def compute(self, predictions, references):
            import numpy as np
            preds = np.array(predictions)
            refs = np.array(references)
            return {"accuracy": float(np.mean(preds == refs))}
            
    def patched_load(path, *args, **kwargs):
        if path == "accuracy":
            return DummyAccuracyMetric()
        return original_load(path, *args, **kwargs)
        
    original_load = evaluate.load
    evaluate.load = patched_load
except Exception:
    pass

def train_test_split(*arrays, test_size=0.2, random_state=None, stratify=None):
    """
    Pure Python/NumPy compatible implementation of train_test_split.
    Supports stratified splitting.
    """
    if not arrays:
        raise ValueError("At least one array required as input")
    
    n_samples = len(arrays[0])
    for arr in arrays:
        if len(arr) != n_samples:
            raise ValueError("All input arrays must have the same length")
            
    if random_state is not None:
        random.seed(random_state)
        
    if stratify is not None:
        if len(stratify) != n_samples:
            raise ValueError("stratify must have the same length as inputs")
            
        # Group indices by label
        label_groups = defaultdict(list)
        for idx, label in enumerate(stratify):
            label_groups[label].append(idx)
            
        train_indices = []
        test_indices = []
        
        for label, indices in label_groups.items():
            # Shuffle indices for this group
            shuffled = list(indices)
            random.shuffle(shuffled)
            
            # Determine split point for this stratum
            n_test = max(1, int(round(len(shuffled) * test_size)))
            # If we only have 1 sample, keep it in train
            if len(shuffled) == 1:
                n_test = 0
            
            test_indices.extend(shuffled[:n_test])
            train_indices.extend(shuffled[n_test:])
            
        # Shuffle final indices so train/test samples are not grouped by label
        random.shuffle(train_indices)
        random.shuffle(test_indices)
    else:
        indices = list(range(n_samples))
        random.shuffle(indices)
        n_test = int(round(n_samples * test_size))
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]
        
    result = []
    for arr in arrays:
        # Check if array is numpy array or pandas series
        is_numpy = hasattr(arr, "iloc") or hasattr(arr, "ndim")
        
        if is_numpy:
            import numpy as np
            arr_np = np.array(arr)
            train_part = arr_np[train_indices].tolist() if hasattr(arr, "tolist") else list(arr_np[train_indices])
            test_part = arr_np[test_indices].tolist() if hasattr(arr, "tolist") else list(arr_np[test_indices])
        else:
            train_part = [arr[i] for i in train_indices]
            test_part = [arr[i] for i in test_indices]
            
        result.extend([train_part, test_part])
        
    return tuple(result)

# Inject into builtins so that global functions like build_dataset can see it 
# even if it was imported locally inside run_training.
builtins.train_test_split = train_test_split
