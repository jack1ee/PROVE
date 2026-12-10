"""Measure the paper's cold and reference-cached inference paths."""

from dataclasses import replace

import torch
from torch import nn

from ..data import save_json
from ..models import build_prove


def benchmark_batch(tokens, dimension, device):
    return {
        "video_tensor": torch.randn(1, tokens, dimension, device=device),
        "video_mask": torch.ones(1, tokens, dtype=torch.bool, device=device),
        "video_tensor_exo": torch.randn(1, tokens, dimension, device=device),
        "video_mask_exo": torch.ones(1, tokens, dtype=torch.bool, device=device),
        "video_length": torch.tensor([[tokens, tokens, 1]], device=device),
        "duration_exo": torch.tensor([tokens], device=device),
    }


@torch.no_grad()
def force_caption_budget(model):
    for module in model.modules():
        decoder = getattr(module, "logit", None)
        if hasattr(module, "max_caption_len") and isinstance(decoder, nn.Linear):
            decoder.weight[0].zero_()
            decoder.bias[0] = -1e9


def measure_cost(model, batch):
    from thop import profile as thop_profile

    params = sum(p.numel() for p in model.parameters())
    macs, _ = thop_profile(model, inputs=(batch,), verbose=False)
    return {"params": params, "gflops": macs / 1e9}


class Inference(nn.Module):
    def __init__(self, model, cache=None):
        super().__init__()
        self.model = model
        self.cache = cache

    def forward(self, batch):
        return self.model(batch, captions=True, reference_cache=self.cache)


@torch.no_grad()
def profile(config, device, output_dir):
    torch.manual_seed(0)
    config = replace(config, max_caption_len=30, feature_length=200)
    model = build_prove(config).to(device).eval()
    force_caption_budget(model)
    batch = benchmark_batch(200, config.feature_dim, device)
    cache = model.build_reference_cache(batch)
    cold, hot = Inference(model), Inference(model, cache)
    direct, cached = cold(batch), hot(batch)
    checked = [
        "pred_boxes", "pred_logits", "pred_count", "mimic_fine_logits", "mimic_match_confidence",
        "pair_match_logits", "pair_mimic_logits", "seq",
    ]
    for key in checked:
        if not torch.allclose(direct[key], cached[key], rtol=1e-5, atol=1e-6):
            raise AssertionError(f"Cached inference changed {key}.")
    rows = {
        "PROVE": {"input_tokens_per_view": 200, **measure_cost(cold, batch)},
        "PROVE (cached Exo)": {"input_tokens_per_view": 200, **measure_cost(hot, batch)},
    }
    result = {
        "device": device, "backend": "thop", "batch_size": 1, "max_caption_len": 30, "seed": 0,
        "counting_rule": "One multiply-accumulate is one FLOP. Cached cost excludes reference preparation.",
        "equivalence_checked_outputs": checked,
        "cache_reduction": 1 - rows["PROVE (cached Exo)"]["gflops"] / rows["PROVE"]["gflops"],
        "rows": rows,
    }
    save_json(output_dir / "efficiency.json", result)
    return result
