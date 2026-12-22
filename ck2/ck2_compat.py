"""Lets CorridorKey 2.0 (written for PyTorch 2.9.1) run on newer PyTorch.

Newer versions return attention in autocast's dtype (bfloat16) instead of the query's, and the
engine then fails with "index_copy_(): self and source expected to have the same dtype".
Python loads this at start-up (ck2_compat.pth); nothing happens until the engine is imported."""
import sys


class _WhenEngineLoads:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name == "corridorkey":
            sys.meta_path.remove(_WhenEngineLoads)
            patch()
        return None


def patch():
    import torch.nn.functional as F
    original = F.scaled_dot_product_attention

    def scaled_dot_product_attention(query, *args, **kwargs):
        return original(query, *args, **kwargs).to(query.dtype)
    F.scaled_dot_product_attention = scaled_dot_product_attention


sys.meta_path.insert(0, _WhenEngineLoads)
