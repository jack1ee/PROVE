"""PROVE parses two views, relates their steps and verifies ego execution."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..config import Config, assignment_method
from .alignment import assign_references
from .deformable import _get_clones, inverse_sigmoid
from .encoder import BaseEncoder
from .heads import LightCaptioner, MLP, PairVerifier, VideoVerifier
from .heads import ViewSpecificCaptionHead, ViewSpecificHead, ViewSpecificQueryEmbedding
from .transformer import PROVETransformer


def retain_queries(branch):
    proposals = branch["pred_logits"].sigmoid().squeeze(-1)
    scores, ranked = proposals.topk(proposals.shape[1], dim=1)
    counts = branch["pred_count"].argmax(1).clamp(min=1).tolist()
    retained = [indices[:count] for indices, count in zip(ranked, counts)]
    ordered = [
        ids[branch["pred_boxes"][i, ids, 0].argsort()] if ids.numel() > 1 else ids
        for i, ids in enumerate(retained)
    ]
    return ranked, scores, retained, ordered


def pool_descriptors(embeddings, event_logits, retained):
    event_scores = event_logits.sigmoid().amax(dim=-1)
    return torch.stack([
        F.normalize((features[ids] * weights[ids].softmax(0)[:, None]).sum(0), dim=0)
        for features, weights, ids in zip(embeddings, event_scores, retained)
    ])


class PROVE(nn.Module):
    def __init__(self, config, variant, protocol):
        super().__init__()
        self.config = config
        self.variant = variant
        self.assignment = assignment_method(variant)
        self.order_weight = 0.0 if variant == "no-order" else config.order_weight
        self.explicit_metric = variant == "explicit-metric"
        dim = config.hidden_dim
        self.backbone_ego = BaseEncoder(config.num_feature_levels, config.feature_dim, dim)
        self.backbone_exo = BaseEncoder(config.num_feature_levels, config.feature_dim, dim)
        self.transformer = PROVETransformer(
            d_model=dim, nhead=config.nheads, num_encoder_layers=config.enc_layers,
            num_decoder_layers=config.dec_layers, dim_feedforward=config.transformer_ff_dim,
            dropout=config.transformer_dropout, num_feature_levels=config.num_feature_levels,
            return_intermediate_dec=True, prim_beta_init=config.prim_beta_init,
            prim_enable=variant not in ("no-prim", "explicit-metric"),
            decoder_view_mode="independent" if self.explicit_metric else "shared",
        )
        captioner = LightCaptioner(dim, config.vocab_size, config.max_caption_len, config.caption_dropout)
        self.query_embed = ViewSpecificQueryEmbedding(config.num_queries, 2 * dim)
        head_args = dim, self.explicit_metric, config.lora_rank, config.lora_dropout
        class_head = ViewSpecificHead(nn.Linear(dim, 1), *head_args)
        bbox_head = ViewSpecificHead(MLP(dim, dim, 2, 3), *head_args)
        count_head = ViewSpecificHead(nn.Linear(dim, config.num_queries + 1), *head_args)
        self.metric_head = ViewSpecificHead(nn.Linear(dim, dim), *head_args)
        self.vl_bridge = ViewSpecificHead(MLP(dim, dim, config.text_dim, 3), *head_args)
        caption_head = ViewSpecificCaptionHead(captioner, *head_args)
        self.caption_head = nn.ModuleList([caption_head] * config.dec_layers)

        avg_count, correct_prior, video_prior = (
            (4.443691588785047, 0.9207371575792629, 0.7773364485981309)
            if protocol == "held-out" else (4.449235922126858, 0.9213, 0.7764)
        )
        if not self.explicit_metric:
            self.pair_verifier = PairVerifier(dim, dim, 0.1, correct_prior, variant == "correctness-only")
            self.video_verifier = VideoVerifier(dim, dim, video_prior)
        if self.assignment in ("soft_row_null", "hard_argmax"):
            self.pair_soft_null_logit_param = nn.Parameter(torch.tensor(0.0))
        else:
            self.pair_soft_null_logit_param = None

        prior = min(1 - 1e-4, avg_count / config.num_queries)
        for head in class_head.iter_heads():
            nn.init.constant_(head.bias, math.log(prior / (1 - prior)))
        for head in bbox_head.iter_heads():
            nn.init.constant_(head.layers[-1].bias[1:], -2.0)
        metric_heads = self.metric_head.iter_heads()
        for head in metric_heads:
            nn.init.xavier_uniform_(head.weight)
            nn.init.zeros_(head.bias)
        with torch.no_grad():
            metric_heads[-1].weight.mul_(0.5)

        self.class_head = _get_clones(class_head, config.dec_layers)
        self.bbox_head = _get_clones(bbox_head, config.dec_layers)
        self.count_head = _get_clones(count_head, config.dec_layers)
        self.transformer.set_bbox_head(self.bbox_head)

    def _parse_branch(self, decoded, initial, stream):
        hidden, references, context = decoded
        stages = []
        for i, state in enumerate(hidden):
            reference = inverse_sigmoid(initial if i == 0 else references[i - 1])
            boxes = self.bbox_head[i](state, stream=stream)
            if reference.shape[-1] == 2:
                boxes = boxes + reference
            else:
                boxes[..., :1] = boxes[..., :1] + reference
            stages.append({
                "pred_logits": self.class_head[i](state, stream=stream),
                "pred_boxes": boxes.sigmoid(),
                "pred_count": self.count_head[i](state.max(1).values, stream=stream),
                "hs_embed": state,
            })
        output = stages[-1]
        output["aux_outputs"] = stages[:-1]
        output["metric_embed"] = F.normalize(self.metric_head(hidden[-1], stream=stream), dim=-1)
        output["vl_proj"] = self.vl_bridge(hidden[-1], stream=stream)
        output["others"] = context
        return output

    @torch.no_grad()
    def _caption(self, branch, stream):
        hidden = branch["hs_embed"]
        batch, count, dim = hidden.shape
        clip = hidden.reshape(batch * count, 1, dim)
        seq, scores = self.caption_head[-1].sample(clip, stream=stream)
        length = seq.shape[-1]
        branch["seq"] = seq.reshape(batch, count, length)
        branch["caption_logprobs"] = scores.reshape(batch, count, length)

    def _verify(self, ego, exo, matcher, return_relations):
        ego["ranked_queries"], _, ego["retained_queries"], ego_ids = retain_queries(ego)
        exo["ranked_queries"], _, exo["retained_queries"], exo_ids = retain_queries(exo)
        ego["ordered_queries"], exo["ordered_queries"] = ego_ids, exo_ids
        ego_feat, exo_feat = ego["metric_embed"], exo["metric_embed"]
        if self.explicit_metric:
            correspondence = ego_feat @ exo_feat.transpose(1, 2)
            correctness = None
        else:
            ego["video_embedding"] = pool_descriptors(ego_feat, ego["pred_logits"], ego["retained_queries"])
            if "video_embedding" not in exo:
                exo["video_embedding"] = pool_descriptors(exo_feat, exo["pred_logits"], exo["retained_queries"])
            video_logits = self.video_verifier(ego["video_embedding"], exo["video_embedding"])
            ego["video_pair_mimic_logits"] = video_logits
            ego["mimic_overall_logits"] = video_logits.diagonal().unsqueeze(-1)
            if self.training and self.config.pair_noise:
                ego_feat = ego_feat + self.config.pair_noise * torch.randn_like(ego_feat)
                exo_feat = exo_feat + self.config.pair_noise * torch.randn_like(exo_feat)
            correspondence, correctness = self.pair_verifier(ego_feat, exo_feat, ego["pred_boxes"], exo["pred_boxes"])
        ego["pair_match_logits"], ego["pair_mimic_logits"] = correspondence, correctness

        method = self.assignment if matcher is None else assignment_method(self.variant, matcher)
        scores, validity, confidence, diagnostics = [], [], [], []
        for i, (left, right) in enumerate(zip(ego_ids, exo_ids)):
            match = correspondence[i][left[:, None], right] if correspondence is not None else None
            correct = correctness[i][left[:, None], right] if correctness is not None else None
            assigned = assign_references(method, match, correct, self.pair_soft_null_logit_param, self.order_weight, self.training)
            shape = (ego["pred_logits"].shape[1],)
            scores.append(assigned.logits.new_zeros(shape).scatter(0, left, assigned.logits))
            validity.append(assigned.valid.new_zeros(shape).scatter(0, left, assigned.valid))
            confidence.append(assigned.confidence.new_zeros(shape).scatter(0, left, assigned.confidence))
            if return_relations:
                diagnostics.append((assigned, match, correct))
        ego["mimic_fine_logits"] = torch.stack(scores).unsqueeze(-1)
        ego["mimic_valid_mask"] = torch.stack(validity)
        ego["mimic_match_confidence"] = torch.stack(confidence)
        if self.explicit_metric:
            ego["mimic_overall_logits"] = torch.stack([
                logits[valid].mean() if valid.any() else logits.new_zeros(())
                for logits, valid in zip(scores, validity)
            ]).unsqueeze(-1)
        if return_relations:
            ego["relations"] = diagnostics

    @torch.no_grad()
    def build_reference_cache(self, batch, include_captions=True):
        """Store the Exo encoder's layer memories and decoded reference queries."""
        if self.training:
            raise RuntimeError("Reference caching requires evaluation mode.")
        exo = self.backbone_exo(batch["video_tensor_exo"], ~batch["video_mask_exo"], batch["duration_exo"])
        cache = self.transformer.encode_reference(*exo, self.query_embed.get("exo"))
        branch = self._parse_branch(cache["exo_branch"], cache["init_reference_exo"], "exo")
        if not self.explicit_metric:
            _, _, retained, _ = retain_queries(branch)
            branch["video_embedding"] = pool_descriptors(branch["metric_embed"], branch["pred_logits"], retained)
        if include_captions:
            self._caption(branch, "exo")
        return cache, branch

    def forward_with_reference_cache(self, batch, reference_cache, **kwargs):
        return self.forward(batch, reference_cache=reference_cache, **kwargs)

    def forward(self, batch, *, matcher=None, captions=False, return_relations=False, reference_cache=None):
        """Return ego predictions, exo predictions and optional assignment grids.

        Feature tensors use [batch, clips, channels]. A True mask entry marks a real clip.
        """
        if self.training and (reference_cache is not None or matcher is not None):
            raise ValueError("Reference caching and matcher overrides require evaluation mode.")
        ego_features = self.backbone_ego(batch["video_tensor"], ~batch["video_mask"], batch["video_length"][:, 1])
        ego_queries = self.query_embed.get("ego")
        if reference_cache is None:
            exo_features = self.backbone_exo(batch["video_tensor_exo"], ~batch["video_mask_exo"], batch["duration_exo"])
            ego_decoded, exo_decoded, ego_initial, exo_initial = self.transformer(
                *ego_features, *exo_features, ego_queries, self.query_embed.get("exo")
            )
            exo = self._parse_branch(exo_decoded, exo_initial, "exo")
        else:
            cache, exo = reference_cache
            ego_decoded, _, ego_initial, _ = self.transformer.forward_with_reference_cache(*ego_features, ego_queries, cache)
            exo = dict(exo)
        ego = self._parse_branch(ego_decoded, ego_initial, "ego")
        self._verify(ego, exo, matcher, return_relations)
        if captions:
            self._caption(ego, "ego")
            if "seq" not in exo:
                self._caption(exo, "exo")
        ego["exo_outputs"] = exo
        return ego


def build_prove(config=None, variant="prove", protocol="official"):
    """Construct a PROVE model from a configuration and an optional paper ablation."""
    return PROVE(config or Config(), variant, protocol)
