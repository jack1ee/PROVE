# The light caption head is adapted from PDVC and SAVA-X.
"""Prediction heads, view adapters and pair classifiers."""

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn


class CaptionCore(nn.Module):
    def __init__(self, dim, layers, dropout):
        super().__init__()
        self.rnn = nn.LSTM(2 * dim, dim, layers, bias=False, dropout=dropout)

    def forward(self, token_embedding, clip, state):
        context = clip.sum(1) / (1 + 1e-5)
        output, state = self.rnn(torch.cat([token_embedding, context], 1).unsqueeze(0), state)
        return output.squeeze(0), state


class LightCaptioner(nn.Module):
    def __init__(self, dim, vocab_size, max_caption_len, dropout):
        super().__init__()
        self.dim = dim
        self.layers = 2
        self.max_caption_len = max_caption_len
        self.embed = nn.Embedding(vocab_size + 1, dim)
        self.logit = nn.Linear(dim, vocab_size + 1)
        self.dropout = nn.Dropout(dropout)
        nn.init.uniform_(self.embed.weight, -0.1, 0.1)
        nn.init.zeros_(self.logit.bias)
        nn.init.uniform_(self.logit.weight, -0.1, 0.1)
        self.core = CaptionCore(dim, self.layers, dropout)

    def init_hidden(self, clip):
        shape = (self.layers, len(clip), self.dim)
        return clip.new_zeros(shape), clip.new_zeros(shape)

    def forward(self, clip, seq):
        state = self.init_hidden(clip)
        outputs = []
        for i in range(seq.size(1) - 1):
            if i >= 1 and not (seq[:, i] != 0).any():
                break
            output, state = self.step(seq[:, i], clip, state)
            outputs.append(output)
        return torch.stack(outputs, 1)

    def step(self, token, clip, state):
        output, state = self.core(self.embed(token), clip, state)
        logprobs = F.log_softmax(self.logit(self.dropout(output)), dim=1)
        return logprobs, state

    def sample(self, clip):
        token = clip.new_zeros(len(clip), dtype=torch.long)
        state = self.init_hidden(clip)
        logprobs, state = self.step(token, clip, state)
        unfinished = torch.ones_like(token, dtype=torch.bool)
        tokens, scores = [], []
        for _ in range(self.max_caption_len):
            score, token = logprobs.max(1)
            logprobs, state = self.step(token, clip, state)
            unfinished = unfinished & (token > 0)
            if not unfinished.any():
                break
            tokens.append(token * unfinished)
            scores.append(score)
        if not tokens:
            shape = (len(clip), 0)
            return clip.new_empty(shape, dtype=torch.long), clip.new_empty(shape)
        return torch.stack(tokens, 1), torch.stack(scores, 1)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.gelu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class ViewLoRAAdapter(nn.Module):
    def __init__(self, dim, rank, alpha, dropout=0.0):
        super().__init__()
        self.rank = max(0, int(rank))
        self.scale = float(alpha) / max(1, self.rank) if self.rank > 0 else 0.0
        self.dropout = nn.Dropout(dropout)
        if self.rank > 0:
            self.down = nn.Linear(dim, self.rank, bias=False)
            self.up = nn.Linear(self.rank, dim, bias=False)
            nn.init.zeros_(self.up.weight)
        else:
            self.down = None
            self.up = None

    def forward(self, x):
        if self.rank <= 0:
            return x
        return x + self.up(self.down(self.dropout(x))) * self.scale


class ViewSpecificQueryEmbedding(nn.Module):
    def __init__(self, count, dim):
        super().__init__()
        self.ego_embed = nn.Embedding(count, dim)
        self.exo_embed = nn.Embedding(count, dim)

    def get(self, stream):
        return (self.ego_embed if stream == "ego" else self.exo_embed).weight


class ViewSpecificHead(nn.Module):
    def __init__(self, base, dim, independent, rank, dropout):
        super().__init__()
        self.independent = independent
        if independent:
            self.ego_head = copy.deepcopy(base)
            self.exo_head = copy.deepcopy(base)
        else:
            self.base = base
            self.ego_adapter = ViewLoRAAdapter(dim, rank, rank, dropout)
            self.exo_adapter = ViewLoRAAdapter(dim, rank, rank, dropout)

    def iter_heads(self):
        return (self.ego_head, self.exo_head) if self.independent else (self.base,)

    def head_for(self, stream):
        if self.independent:
            return self.ego_head if stream == "ego" else self.exo_head
        return self.base

    def adapt(self, tensor, stream):
        if self.independent:
            return tensor
        adapter = self.ego_adapter if stream == "ego" else self.exo_adapter
        return adapter(tensor)

    def forward(self, tensor, stream):
        return self.head_for(stream)(self.adapt(tensor, stream))


class ViewSpecificCaptionHead(ViewSpecificHead):
    def forward(self, clip, seq, stream):
        return self.head_for(stream)(self.adapt(clip, stream), seq)

    def sample(self, clip, stream):
        return self.head_for(stream).sample(self.adapt(clip, stream))


def _logit_bias_from_prior_prob(prior_prob):
    prior_prob = max(1e-4, min(1.0 - 1e-4, float(prior_prob)))
    return -math.log((1.0 - prior_prob) / prior_prob)


class PairBinaryVerifier(nn.Module):
    def __init__(self, metric_dim, hidden_dim, prior_prob=0.1):
        super().__init__()
        hidden_dim = max(1, int(hidden_dim))
        pair_dim = int(metric_dim) * 4 + 2
        self.prior_prob = float(prior_prob)
        self.trunk = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_dim, 1)
        self._reset_parameters()

    def _reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
        # Initialize the final bias from the class prior.
        if self.head.bias is not None:
            nn.init.constant_(self.head.bias, _logit_bias_from_prior_prob(self.prior_prob))

    def forward(self, ego_feat, exo_feat, ego_boxes, exo_boxes):
        num_ego = ego_feat.shape[1]
        num_exo = exo_feat.shape[1]
        ego_expand = ego_feat.unsqueeze(2).expand(-1, -1, num_exo, -1)
        exo_expand = exo_feat.unsqueeze(1).expand(-1, num_ego, -1, -1)
        center_gap = torch.abs(ego_boxes[:, :, None, 0] - exo_boxes[:, None, :, 0]).unsqueeze(-1)
        width_gap = torch.abs(ego_boxes[:, :, None, 1] - exo_boxes[:, None, :, 1]).unsqueeze(-1)
        pair_feat = torch.cat(
            [
                ego_expand,
                exo_expand,
                torch.abs(ego_expand - exo_expand),
                ego_expand * exo_expand,
                center_gap,
                width_gap,
            ],
            dim=-1,
        )
        shared_feat = self.trunk(pair_feat)
        return self.head(shared_feat).squeeze(-1)


class PairVerifier(nn.Module):
    def __init__(self, dim, width, match_prior, correct_prior, correctness_only):
        super().__init__()
        if not correctness_only:
            self.match_verifier = PairBinaryVerifier(dim, width, match_prior)
        else:
            self.match_verifier = None
        self.mimic_verifier = PairBinaryVerifier(dim, width, correct_prior)

    def forward(self, ego, exo, ego_boxes, exo_boxes):
        args = ego, exo, ego_boxes, exo_boxes
        correspondence = self.match_verifier(*args) if self.match_verifier is not None else None
        return correspondence, self.mimic_verifier(*args)


class VideoVerifier(nn.Module):
    def __init__(self, metric_dim, hidden_dim, mimic_prior_prob=0.02):
        super().__init__()
        hidden_dim = max(1, int(hidden_dim))
        pair_dim = int(metric_dim) * 4
        self.mimic_prior_prob = float(mimic_prior_prob)
        self.trunk = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.mimic_head = nn.Linear(hidden_dim, 1)
        self._reset_parameters()

    def _reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
        if self.mimic_head.bias is not None:
            nn.init.constant_(self.mimic_head.bias, _logit_bias_from_prior_prob(self.mimic_prior_prob))

    def forward(self, ego_feat, exo_feat):
        num_ego = ego_feat.shape[0]
        num_exo = exo_feat.shape[0]
        ego_expand = ego_feat.unsqueeze(1).expand(num_ego, num_exo, -1)
        exo_expand = exo_feat.unsqueeze(0).expand(num_ego, num_exo, -1)
        pair_feat = torch.cat(
            [
                ego_expand,
                exo_expand,
                torch.abs(ego_expand - exo_expand),
                ego_expand * exo_expand,
            ],
            dim=-1,
        )
        shared_feat = self.trunk(pair_feat)
        return self.mimic_head(shared_feat).squeeze(-1)
