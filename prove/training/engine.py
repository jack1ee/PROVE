"""Single-stage training and checkpoint handling."""

import inspect
import logging
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..data import EgoMe, make_loader, move_batch, save_json
from ..evaluation import evaluate
from ..models import build_prove
from .losses import PROVECriterion


def seed_process(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_checkpoint(path, device="cpu", resume=False):
    kwargs = {"map_location": device}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    checkpoint = torch.load(path, **kwargs)
    if resume and checkpoint.get("format") != 1:
        raise ValueError("Training resume requires a PROVE release checkpoint.")
    return checkpoint


def load_weights(model, checkpoint):
    if checkpoint.get("format") == 1 and checkpoint["variant"] != model.variant:
        raise ValueError(f"Checkpoint variant is {checkpoint['variant']}, requested {model.variant}.")
    source = checkpoint.get("model", checkpoint)
    if all(key.startswith("module.") for key in source):
        source = {key[7:]: value for key, value in source.items()}
    obsolete_prefixes = ("consist_proj.", "query_quality_head.")
    obsolete_keys = {"metric_logit_center"}
    if model.explicit_metric:
        obsolete_prefixes += ("pair_verifier.", "video_verifier.")
    if model.pair_soft_null_logit_param is None:
        obsolete_keys.add("pair_soft_null_logit_param")
    if checkpoint.get("format") != 1:
        source = {
            name: value for name, value in source.items()
            if name not in obsolete_keys and not name.startswith(obsolete_prefixes)
        }
    model.load_state_dict(source, strict=True)


def save_checkpoint(path, checkpoint):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train(config, variant, protocol, device, output_dir, resume=None):
    seed_process(config.seed)
    train_split, val_split = ("heldout_train", "heldout_val") if protocol == "held-out" else ("train", "val")
    checkpoint = load_checkpoint(resume, resume=True) if resume else None
    # Use the same frozen text features for Exo target selection in every variant.
    use_text = True
    if checkpoint is not None:
        # Restore the data policy of checkpoints created before target selection was decoupled.
        previous_use_text = variant != "no-text-loss" and (config.text_weight > 0 or variant == "explicit-metric")
        use_text = checkpoint.get("use_text_for_exo_targets", previous_use_text)
    training = EgoMe(config, train_split, use_text=use_text, use_pseudo=True)
    validation = EgoMe(config, val_split, use_text=False, use_pseudo=False)
    loader = make_loader(training, config.batch_size, config.workers, shuffle=True, device=device)
    val_loader = make_loader(validation, config.eval_batch_size, device=device)
    model = build_prove(config, variant, protocol).to(device)
    criterion = PROVECriterion(config, variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    steps = len(loader) * config.epochs
    warmup_steps = int(steps * config.warmup)

    def multiplier(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, steps - warmup_steps)
        return (1 + math.cos(math.pi * progress)) * 0.5

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": asdict(config), "variant": variant, "protocol": protocol,
        "torch": str(torch.__version__), "use_text_for_exo_targets": use_text,
    }
    start, best, stale, history = 0, -1.0, 0, []
    if checkpoint is not None:
        for name in ("variant", "protocol", "config"):
            if checkpoint[name] != manifest[name]:
                raise ValueError(f"Resume {name} does not match this run.")
        load_weights(model, checkpoint)
        optimizer.load_state_dict(checkpoint["optimizer"])
        # AdamW skips parameters with no gradient. Previously updated parameters
        # have zeroed gradients at the next batch in an uninterrupted run.
        for parameter in optimizer.state:
            parameter.grad = torch.zeros_like(parameter)
        scheduler.load_state_dict(checkpoint["scheduler"])
        start, best, stale, history = (checkpoint[k] for k in ("next_epoch", "best", "stale", "history"))
        random.setstate(checkpoint["python_rng"])
        np_rng = checkpoint["numpy_rng"]
        np.random.set_state((np_rng[0], np.asarray(np_rng[1], dtype=np.uint32), *np_rng[2:]))
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if torch.device(device).type == "cuda" and checkpoint.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu(), device)
        del checkpoint
    elif (output_dir / "model-last.pth").exists():
        raise FileExistsError(f"{output_dir} already contains a checkpoint. Use --resume to continue it.")

    save_json(output_dir / "run.json", manifest)
    if stale > config.early_stop:
        return history
    for epoch in range(start, config.epochs):
        model.train()
        cumulative = 0.
        for step, data in enumerate(loader, 1):
            batch = move_batch(data, device)
            optimizer.zero_grad(set_to_none=False)
            prediction = model(batch)
            loss, _ = criterion(prediction, batch, model.caption_head)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, batch {step}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            scheduler.step()
            cumulative += float(loss.detach())
            if step == 1 or step % 20 == 0 or step == len(loader):
                logging.info("Epoch %d, batch %d / %d, loss %.4f", epoch + 1, step, len(loader), cumulative / step)

        metrics = evaluate(model, val_loader, device)
        score = metrics["fine_auprc_error_mean"]
        if score is None:
            raise ValueError("Validation must contain annotated errors.")
        better = score > best
        stale = 0 if better else stale + 1
        best = max(score, best)
        history.append({"epoch": epoch + 1, "train_loss": cumulative / len(loader), **metrics})
        weights = {
            **manifest, "format": 1, "model": model.state_dict(), "epoch": epoch + 1, "metrics": metrics,
        }
        if better:
            save_checkpoint(output_dir / "model-best.pth", weights)
        rng = np.random.get_state()
        save_checkpoint(output_dir / "model-last.pth", {
            **weights, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "next_epoch": epoch + 1, "best": best, "stale": stale, "history": history,
            "torch_rng": torch.get_rng_state(), "numpy_rng": (rng[0], rng[1].tolist(), *rng[2:]),
            "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
        })
        save_json(output_dir / "history.json", history)
        logging.info("Epoch %d validation error AP %.6f", epoch + 1, score)
        if stale > config.early_stop:
            break
    return history
