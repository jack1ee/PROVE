"""Set prediction and PROVE training objectives."""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from .. import geometry


@torch.no_grad()
def match_events(outputs, targets):
    probability = outputs["pred_logits"].sigmoid().squeeze(-1)
    boxes = geometry.box_cl_to_xy(outputs["pred_boxes"])
    scores = 2 * (
        0.25 * (1 - probability).pow(2) * -(probability + 1e-8).log()
        - 0.75 * probability.pow(2) * -(1 - probability + 1e-8).log()
    )
    matched = []
    for b, target in enumerate(targets):
        giou = geometry.generalized_box_iou(boxes[b], geometry.box_cl_to_xy(target["boxes"]))
        cost = scores[b, :, None] - 4 * giou
        source, indices = linear_sum_assignment(cost.cpu().numpy())
        matched.append((torch.as_tensor(source, device=cost.device), torch.as_tensor(indices, device=cost.device)))
    return matched


class PROVECriterion(nn.Module):
    def __init__(self, config, variant):
        super().__init__()
        self.config = config
        self.variant = variant
        self.num_classes = 1
        self.dvc_focal_alpha = config.dvc_focal_alpha
        self.dvc_focal_gamma = config.dvc_focal_gamma
        self.text_temp = config.text_temperature
        # EgoMe event-count frequencies used to weight the count loss.
        self.register_buffer("counter_class_rate", torch.tensor([
            0., 0., 0.004186728072011723, 0.31034121833786893, 0.30584048566045635,
            0.1692484823110739, 0.11586769939292443, 0.04940339124973833, 0.024387691019468284,
            0.010466820180029307, 0.005966087502616705, 0.0020933640360058614,
            0.0017793594306049821, 0.00020933640360058616, 0., 0.00020933640360058616,
            0., 0., 0., 0., 0.,
        ]))

    def _parsing_loss(self, outputs, targets, indices, captioner, stream):
        count = max(1, sum(len(target["boxes"]) for target in targets))
        stats = self.loss_labels(outputs, targets, indices, count)
        stats.update(self.loss_boxes(outputs, targets, indices, count))
        stats.update(self.loss_counter(outputs, targets))
        if captioner is not None:
            stats.update(self.loss_caption(outputs, targets, indices, captioner, stream))
        return stats

    def forward(self, outputs, batch, caption_heads):
        targets, exo_targets = batch["video_target"], batch["video_target_exo"]
        exo_outputs = outputs["exo_outputs"]
        ego_match, exo_match = match_events(outputs, targets), match_events(exo_outputs, exo_targets)
        text_weight = 0.0 if self.variant == "no-text-loss" else self.config.text_weight
        video_weight = 0.0 if self.variant == "no-video-loss" else self.config.video_weight
        rank_weight = 0.0 if self.variant == "no-rank-loss" else self.config.rank_weight
        stats = {}
        weights = {
            "loss_ce": 2.0, "loss_giou": 4.0, "loss_counter": 2.0,
            "loss_caption": 2.5, "loss_text_align": text_weight,
        }
        total = outputs["pred_logits"].sum() * 0
        for stream, parsed, target, indices in (
            ("ego", outputs, targets, ego_match), ("exo", exo_outputs, exo_targets, exo_match),
        ):
            main = self._parsing_loss(parsed, target, indices, caption_heads[-1], stream)
            if text_weight:
                main.update(self.loss_text_align(parsed, target, indices))
            total = total + sum(weights[key] * value for key, value in main.items())
            stats.update({f"{stream}_{key}": value for key, value in main.items()})
            for i, stage in enumerate(parsed["aux_outputs"]):
                auxiliary = self._parsing_loss(
                    stage, target, match_events(stage, target),
                    caption_heads[i] if stream == "exo" else None, stream,
                )
                total = total + sum(weights[key] * value for key, value in auxiliary.items())

        if self.variant == "explicit-metric":
            metric, video = self._explicit_losses(outputs, targets, exo_targets, ego_match, exo_match)
            stats.update(loss_metric=metric, loss_video=video)
            total = total + metric + video_weight * video
        else:
            binary, rank = self._verification_loss(outputs, targets, ego_match, rank_weight)
            stats.update(loss_correctness=binary, loss_rank=rank)
            total = total + self.config.correctness_weight * binary + rank_weight * rank
            if video_weight:
                logits = outputs["video_pair_mimic_logits"]
                labels = torch.diag(torch.cat([target["mimic_overall_label"] for target in targets]))
                video = sigmoid_focal_loss_binary(logits, labels)
                stats["loss_video"] = video
                total = total + video_weight * video
        return total, stats

    def _verification_loss(self, outputs, targets, matches, rank_weight):
        logits = outputs["mimic_fine_logits"].squeeze(-1)
        zero = logits.sum() * 0
        pred, labels, rank = [], [], []
        for b, ((source, truth), target, retained) in enumerate(zip(matches, targets, outputs["retained_queries"])):
            values = target["mimic_fine_label"][truth]
            pred.append(logits[b, source])
            labels.append(values)
            if rank_weight:
                error_queries = source[values == 0]
                error_mask = (retained[:, None] == error_queries).any(1)
                positives = -logits[b, retained[error_mask]]
                negatives = -logits[b, retained[~error_mask]]
                if positives.numel() and negatives.numel():
                    hard = negatives.topk(min(self.config.rank_negatives, negatives.numel())).values
                    rank.append(F.softplus(self.config.rank_margin - positives[:, None] + hard[None, :]).mean())
        classes = torch.cat(labels)
        weight = torch.ones_like(classes)
        weight[classes == 0] = self.config.error_weight
        binary = F.binary_cross_entropy_with_logits(torch.cat(pred), classes, weight=weight) if classes.numel() else zero
        return binary, torch.stack(rank).mean() if rank else zero

    def _explicit_losses(self, outputs, targets, exo_targets, ego_match, exo_match):
        """Train cosine embeddings on the shared heuristic pairs."""
        ego, exo = outputs["metric_embed"], outputs["exo_outputs"]["metric_embed"]
        ego_scores = outputs["pred_logits"].sigmoid().squeeze(-1)
        exo_scores = outputs["exo_outputs"]["pred_logits"].sigmoid().squeeze(-1)
        zero = ego.sum() * 0
        metric, video = [], []
        for i, ((src, gt), (other_src, other_gt)) in enumerate(zip(ego_match, exo_match)):
            left, right = targets[i], exo_targets[i]
            right_order = right["boxes"][other_gt, 0].argsort()
            right_ids = right["pair_step_id"][other_gt[right_order]].tolist()
            right_query = other_src[right_order]
            left_ids = left["pair_step_id"][gt].tolist()
            cols = {pair: col for col, pair in enumerate(right_ids) if pair >= 0}
            pairs = [
                (int(query), cols[pair], float(left["boxes"][j, 0]))
                for query, j, pair in zip(src, gt, left_ids)
                if pair in cols and left["mimic_fine_label"][j] > 0.5
            ]
            pairs.sort(key=lambda record: record[2])
            if not pairs:
                continue
            left_query = [query for query, _, _ in pairs]
            match_cols = torch.tensor([col for _, col, _ in pairs], device=ego.device)
            left_features = F.normalize(ego[i, left_query], dim=-1)
            right_features = F.normalize(exo[i, right_query], dim=-1)
            metric.append(F.cross_entropy((left_features @ right_features.T) / 0.25, match_cols))
            exo_selected = right_query[match_cols]
            left_proto = F.normalize((ego[i, left_query] * ego_scores[i, left_query].softmax(0)[:, None]).sum(0), dim=-1)
            right_proto = F.normalize((exo[i, exo_selected] * exo_scores[i, exo_selected].softmax(0)[:, None]).sum(0), dim=-1)
            video.append(F.mse_loss(left_proto, right_proto.detach()))

        return torch.stack(metric).mean() if metric else zero, torch.stack(video).mean() if video else zero

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def loss_labels(self, outputs, targets, indices, num_boxes):
        src_logits = outputs["pred_logits"]
        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            return {"loss_ce": src_logits.sum() * 0}
        matched_labels = torch.cat([target["labels"][ids] for target, (_, ids) in zip(targets, indices)])
        # The final one-hot column represents background and is removed before focal loss.
        target_classes = torch.full(src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = matched_labels
        target_classes_onehot = torch.zeros(
            [src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1],
            dtype=src_logits.dtype,
            layout=src_logits.layout,
            device=src_logits.device,
        )
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
        target_classes_onehot = target_classes_onehot[:, :, :-1]
        loss_ce = sigmoid_focal_loss(
            src_logits,
            target_classes_onehot,
            num_boxes,
            alpha=self.dvc_focal_alpha,
            gamma=self.dvc_focal_gamma,
        ) * src_logits.shape[1]
        return {"loss_ce": loss_ce}

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            return {"loss_giou": outputs["pred_boxes"].sum() * 0}
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)
        loss_giou = 1 - torch.diag(
            geometry.generalized_box_iou(
                geometry.box_cl_to_xy(src_boxes),
                geometry.box_cl_to_xy(target_boxes),
            )
        )
        return {"loss_giou": loss_giou.sum() / num_boxes}

    def loss_counter(self, outputs, targets):
        if "pred_count" not in outputs:
            return {}
        pred_count = outputs["pred_count"]
        max_length = pred_count.shape[1] - 1
        counter_target = [min(len(t["labels"]), max_length) for t in targets]
        counter_target = torch.tensor(counter_target, device=pred_count.device, dtype=torch.long)
        counter_target_onehot = torch.zeros_like(pred_count)
        counter_target_onehot.scatter_(1, counter_target.unsqueeze(-1), 1)
        weight = self.counter_class_rate[:max_length + 1].to(pred_count.device)
        counter_loss = cross_entropy_with_gaussian_mask(pred_count, counter_target_onehot, weight)
        return {"loss_counter": counter_loss}

    def _stack_caption_tensor(self, captions, device):
        if len(captions) == 0:
            return None, None
        cap_tensors = []
        cap_lengths = []
        max_len = max(len(cap) for cap in captions)
        for cap in captions:
            if isinstance(cap, torch.Tensor):
                t = cap.to(device=device, dtype=torch.long)
            else:
                t = torch.as_tensor(cap, device=device, dtype=torch.long)
            cap_lengths.append(int(t.numel()))
            if t.numel() < max_len:
                t = F.pad(t, (0, max_len - t.numel()))
            cap_tensors.append(t)
        return torch.stack(cap_tensors, dim=0), torch.as_tensor(cap_lengths, device=device, dtype=torch.long)

    def loss_caption(self, outputs, targets, indices, cap_head, stream):
        if cap_head is None or "hs_embed" not in outputs:
            return {"loss_caption": outputs["pred_logits"].sum() * 0}
        feats, caps = [], []
        hs = outputs["hs_embed"]
        for b, (pred_idx, tgt_idx) in enumerate(indices):
            if len(pred_idx) == 0:
                continue
            feats.append(hs[b, pred_idx])
            tgt_caps = targets[b].get("caption_label", [])
            caps.extend([tgt_caps[int(i)] for i in tgt_idx.tolist()])
        if not feats or not caps:
            return {"loss_caption": hs.sum() * 0}
        feat_tensor = torch.cat(feats, dim=0)
        cap_tensor, cap_lengths = self._stack_caption_tensor(caps, hs.device)
        if cap_tensor is None:
            return {"loss_caption": hs.sum() * 0}
        if cap_tensor.shape[1] <= 1:
            return {"loss_caption": hs.sum() * 0}
        pred_seq = cap_head(feat_tensor.unsqueeze(1), cap_tensor, stream=stream)
        target_tokens = cap_tensor[:, 1:]
        target_max_len = target_tokens.shape[1]
        # Supervise EOS and mask padding.
        target_mask = torch.arange(target_max_len, device=hs.device).unsqueeze(0) < (cap_lengths - 1).unsqueeze(1)
        if target_mask.sum() <= 0:
            return {"loss_caption": hs.sum() * 0}
        steps = pred_seq.shape[1]
        token_logprobs = pred_seq.gather(2, target_tokens[:, :steps, None]).squeeze(2)
        cap_loss = -(token_logprobs * target_mask[:, :steps]).sum(1) / (target_mask.sum(1) + 1e-6)
        return {"loss_caption": cap_loss.mean()}

    def loss_text_align(self, outputs, targets, indices):
        if "vl_proj" not in outputs:
            return {"loss_text_align": outputs["pred_logits"].sum() * 0}
        vis_feat_list = []
        text_feats = []
        for b, (pred_idx, tgt_idx) in enumerate(indices):
            if pred_idx.numel() == 0:
                continue
            text_embed = targets[b].get("text_embed", None)
            if text_embed is None:
                continue
            if isinstance(text_embed, torch.Tensor):
                text_embed = text_embed.to(outputs["vl_proj"].device)
            else:
                text_embed = torch.as_tensor(text_embed, device=outputs["vl_proj"].device)
            if text_embed.dim() != 2 or text_embed.shape[0] == 0:
                continue
            valid = (tgt_idx >= 0) & (tgt_idx < text_embed.shape[0])
            if valid.sum() == 0:
                continue
            vis_feat_list.append(outputs["vl_proj"][b, pred_idx[valid]])
            text_feats.append(text_embed[tgt_idx[valid]])
        if not vis_feat_list or not text_feats:
            return {"loss_text_align": outputs["vl_proj"].sum() * 0}
        vis_feat = torch.cat(vis_feat_list, dim=0)
        text_feat = torch.cat(text_feats, dim=0)
        if vis_feat.shape[0] != text_feat.shape[0]:
            raise RuntimeError(
                "loss_text_align pair mismatch: vis_count={} text_count={}".format(
                    vis_feat.shape[0], text_feat.shape[0]
                )
            )
        v = F.normalize(vis_feat, dim=-1)
        t = F.normalize(text_feat, dim=-1)
        logits = torch.matmul(v, t.T) / self.text_temp
        labels = torch.arange(v.shape[0], device=v.device)
        return {"loss_text_align": F.cross_entropy(logits, labels)}


def sigmoid_focal_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2):
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    return loss.mean(1).sum() / num_boxes


def sigmoid_focal_loss_binary(inputs, targets, alpha: float = 0.25, gamma: float = 2, sample_weight=None):
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    if sample_weight is not None:
        loss = loss * sample_weight
    return loss.mean()


def cross_entropy_with_gaussian_mask(inputs, targets, weight):
    _, max_seq_len = targets.shape
    gaussian_mu = torch.arange(max_seq_len, device=inputs.device).unsqueeze(0).expand(max_seq_len, max_seq_len).float()
    x = gaussian_mu.transpose(0, 1)
    gaussian_sigma = 2
    mask_dict = torch.exp(-((x - gaussian_mu) ** 2) / (2 * gaussian_sigma ** 2))
    _, ind = targets.max(dim=1)
    mask = mask_dict[ind]

    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none", weight=1 - weight)
    coef = targets + (1 - mask) * (1 - targets)
    loss = loss * coef
    loss = loss.mean(1)
    return loss.mean()
