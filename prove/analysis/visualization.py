"""Timeline, relation matrix and t-SNE figures from a PROVE checkpoint."""

import hashlib
import inspect

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.utils.data import Subset

from ..data import EgoMe, load_json, make_loader, move_batch, pair_key, save_json
from ..evaluation import postprocess, relation_record
from ..evaluation.correspondence import query_pair_ids, segment_tiou, timestamps_from_boxes
from ..models import build_prove
from ..training import load_checkpoint, load_weights


def tsne(values, cap, seed=42):
    dim = min(40, values.shape[0] - 1, values.shape[1])
    if dim < 2:
        raise ValueError("t-SNE requires at least three descriptors.")
    values = PCA(n_components=dim, random_state=seed).fit_transform(values)
    iteration_key = "max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"
    return TSNE(
        n_components=2, init="pca", learning_rate="auto", random_state=seed,
        perplexity=min(cap, len(values) - 1), **{iteration_key: 2000},
    ).fit_transform(values)


def save_figure(figure, path):
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_timeline(ego, exo, relation, path):
    fig = plt.figure(figsize=(10.8, 5.4), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(0.9, 0.9, 3))
    for i, (records, query_ids, view) in enumerate([
        (ego, relation["ego_query_ids"], "Ego"), (exo, relation["exo_query_ids"], "Exo"),
    ]):
        axis = fig.add_subplot(grid[i, :])
        row_by_id = {row["query_id"]: row for row in records}
        for j, query in enumerate(query_ids):
            row = row_by_id[query]
            start, end = row["timestamp"]
            correctness = row.get("mimic_fine_score", 1.)
            axis.broken_barh([(start, max(end - start, 0.01))], (j - 0.36, 0.72),
                             facecolor=plt.cm.RdYlGn(correctness) if i == 0 else "#377dbb")
        axis.set(yticks=list(range(len(query_ids))), yticklabels=[f"q{q}" for q in query_ids], ylabel=view)
        if i == 1:
            axis.set_xlabel("Time (s)")
    assignment = np.asarray(relation["assignment"])
    null = relation["null_probability"]
    columns = [f"q{q}" for q in relation["exo_query_ids"]]
    correspond = np.column_stack([assignment, null]) if null is not None else assignment
    for col, (title, values, labels) in enumerate([
        ("Correspondence", correspond, columns + (["Null"] if null is not None else [])),
        ("Conditional correctness", np.asarray(relation["correctness_probabilities"]), columns),
    ]):
        axis = fig.add_subplot(grid[2, col])
        heatmap = axis.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        axis.set(
            title=title, xlabel="Exo query", ylabel="Ego query",
            xticks=range(len(labels)), xticklabels=labels,
            yticks=range(len(relation["ego_query_ids"])),
            yticklabels=[f"q{q}" for q in relation["ego_query_ids"]],
        )
        fig.colorbar(heatmap, ax=axis, fraction=0.04)
    save_figure(fig, path)


def best_queries(branch, batch_index, target):
    pair_ids = target["pair_step_id"].tolist()
    gt = {pair: box for pair, box in zip(pair_ids, timestamps_from_boxes(target["boxes"], 1)) if pair >= 0}
    ids = branch["retained_queries"][batch_index].tolist()
    boxes = timestamps_from_boxes(branch["pred_boxes"][batch_index], 1)
    by_query = query_pair_ids({i: boxes[i] for i in ids}, gt, 0.5)
    best = {}
    for query, pair in by_query.items():
        rank = (segment_tiou(boxes[query], gt[pair]), float(branch["pred_logits"][batch_index, query]), query)
        if pair not in best or rank > best[pair]:
            best[pair] = rank
    return {pair: rank[2] for pair, rank in best.items()}


def complete_pairing(left, right):
    ego_ids, exo_ids = left["pair_step_id"].tolist(), right["pair_step_id"].tolist()
    return (
        left["mimic_overall_label"].item() == 1 and len(ego_ids) == len(exo_ids) >= 2
        and set(ego_ids) == set(exo_ids) and min(ego_ids) >= 0
        and len(set(ego_ids)) == len(ego_ids)
    )


@torch.no_grad()
def collect_descriptors(model, dataset, device, max_videos, step_videos):
    order = sorted(
        range(len(dataset)),
        key=lambda i: hashlib.sha256(f"42:{pair_key(dataset.keys[i][0])}".encode()).hexdigest(),
    )
    indices = order[:max_videos]
    if len(indices) < 2 or step_videos < 1:
        raise ValueError("Visualization requires at least two video pairs and one step example.")
    video_vectors = {"encoder_ego": [], "encoder_exo": [], "step_ego": [], "step_exo": []}
    step_vectors, step_pairs, selected, keys = [], [], [], []

    def collect(indices, include_video):
        view = Subset(dataset, indices)
        view.collate = dataset.collate
        loader = make_loader(view, min(dataset.config.eval_batch_size, 8), device=device)
        for data in loader:
            batch = move_batch(data, device)
            prediction = model(batch)
            exo = prediction["exo_outputs"]
            if include_video:
                keys.extend(data["video_key"])
                for name, branch in (("ego", prediction), ("exo", exo)):
                    context = branch["others"]
                    mask = (~context["mask_flatten"]).to(context["memory"].dtype)
                    avg = (context["memory"] * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
                    video_vectors[f"encoder_{name}"].extend(F.normalize(avg, dim=-1).cpu().numpy())
                    video_vectors[f"step_{name}"].extend(branch["video_embedding"].cpu().numpy())
            for i, (left, right) in enumerate(zip(data["video_target"], data["video_target_exo"])):
                if len(selected) >= step_videos:
                    break
                if not complete_pairing(left, right):
                    continue
                e_queries, x_queries = best_queries(prediction, i, left), best_queries(exo, i, right)
                shared = sorted(e_queries.keys() & x_queries.keys())
                if len(shared) < 2:
                    continue
                selected.append(data["video_key"][i])
                for pair in shared:
                    step_pairs.append([data["video_key"][i], pair])
                    step_vectors.extend([
                        prediction["metric_embed"][i, e_queries[pair]].cpu().numpy(),
                        exo["metric_embed"][i, x_queries[pair]].cpu().numpy(),
                    ])
            if not include_video and len(selected) >= step_videos:
                break

    collect(indices, True)
    if len(selected) < step_videos:
        collect([i for i in order[max_videos:] if "FALSE" not in dataset.keys[i][0].upper()], False)
    if len(selected) < step_videos:
        raise ValueError(f"Found {len(selected)} eligible step examples, requested {step_videos}.")
    return {key: np.stack(value) for key, value in video_vectors.items()}, np.stack(step_vectors), keys, step_pairs, selected


@torch.no_grad()
def timelines(model, dataset, args, device):
    merged = []
    if args.predictions_dir:
        detail = load_json(args.predictions_dir / "relations.json")
        predictions = load_json(args.predictions_dir / "predictions.json")["results"]
        relations = detail["relations"]
        eligible = sorted(key for key, relation in relations.items() if relation["ego_query_ids"] and relation["exo_query_ids"])
        if not eligible:
            raise ValueError("No eligible relation exports.")
        candidates = [key for key in eligible if "FALSE" in key.upper()] or eligible
        null_key = max(candidates, key=lambda key: max(relations[key]["null_probability"] or [0.0]))
        second = next((key for key in candidates if key != null_key), null_key)
        keys = args.video_key or list(dict.fromkeys([null_key, second]))
        for key in keys:
            relation = relations[key]
            merged.append((key, predictions[key], detail["results_exo"][relation["exo_key"]], relation))
    else:
        by_key = {ego: i for i, (ego, _) in enumerate(dataset.keys)}
        keys = args.video_key or [key for key in sorted(by_key) if "FALSE" in key.upper()][:2]
        if not keys:
            keys = sorted(by_key)[:2]
        for key in keys:
            data = move_batch(dataset.collate([dataset[by_key[key]]]), device)
            ego = model(data, captions=True, return_relations=True)
            exo = ego["exo_outputs"]
            ego_rows = postprocess(ego, data["video_length"][:, 1], dataset.vocabulary, ego=True)[0]
            exo_rows = postprocess(exo, data["duration_exo"], dataset.vocabulary)[0]
            detail = relation_record(*ego["relations"][0], ego["ordered_queries"][0], exo["ordered_queries"][0], model.assignment)
            merged.append((key, ego_rows, exo_rows, detail))
    for i, (_, ego, exo, detail) in enumerate(merged, 1):
        plot_timeline(ego, exo, detail, args.output_dir / f"timeline_{i}.png")
    return keys


def visualize(config, args, device):
    matplotlib.use("Agg")
    np.random.seed(42)
    dataset = EgoMe(config, "val")
    model = build_prove(config)
    load_weights(model, load_checkpoint(args.checkpoint))
    model = model.to(device).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    timeline_keys = timelines(model, dataset, args, device)
    video, steps, keys, step_pairs, step_keys = collect_descriptors(model, dataset, device, args.max_videos, args.step_videos)
    np.savez_compressed(args.output_dir / "descriptors.npz", **video, steps=steps)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    n = len(keys)
    for axis, stage, title in zip(axes, ("encoder", "step"), ("Encoder memory", "Pooled step descriptors")):
        points = tsne(np.concatenate([video[f"{stage}_ego"], video[f"{stage}_exo"]]), 30)
        axis.scatter(*points[:n].T, label="Ego", color="#0969a2", s=12, alpha=.8)
        axis.scatter(*points[n:].T, label="Exo", color="#c66328", s=12, alpha=.8, marker="^")
        axis.set(title=title, xticks=[], yticks=[])
        axis.legend()
    save_figure(fig, args.output_dir / "video_tsne.png")

    points = tsne(steps, 15)
    fig, axis = plt.subplots(figsize=(7, 5), layout="constrained")
    for i in range(len(step_pairs)):
        color = plt.cm.tab20(i % 20)
        axis.plot(*points[2*i:2*i+2].T, color=color, alpha=.5)
        axis.scatter(*points[2*i], color=color, marker="o", s=25)
        axis.scatter(*points[2*i+1], color=color, marker="^", s=25)
    axis.scatter([], [], color="#252525", marker="o", label="Ego")
    axis.scatter([], [], color="#252525", marker="^", label="Exo")
    axis.set(title="Pseudo-paired step descriptors", xticks=[], yticks=[])
    axis.legend()
    save_figure(fig, args.output_dir / "step_tsne.png")
    report = {
        "sampling_seed": 42, "video_pairs": keys, "step_examples": step_keys, "step_pairs": step_pairs,
        "timelines": timeline_keys, "step_tiou": 0.5, "video_tsne_perplexity_cap": 30, "step_tsne_perplexity_cap": 15,
    }
    save_json(args.output_dir / "analysis.json", report)
    return {"video_pairs": len(keys), "step_examples": len(step_keys), "timeline_count": len(timeline_keys)}
