"""Dual-view parsing with progressive reference injection."""

import copy

import torch
from torch import nn

from .deformable import DeformableTransformerEncoderLayer, DeformableTransformerDecoderLayer
from .deformable import DeformableTransformerDecoder, _get_clones


class PRIM(nn.Module):
    def __init__(
        self,
        d_model,
        nhead,
        dropout,
        beta_init,
        enabled,
    ):
        super().__init__()
        self.enabled = enabled
        # PyTorch 1.7 attention uses sequence-first inputs.
        try:
            self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self._mha_batch_first = True
        except TypeError:
            self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
            self._mha_batch_first = False
        self.gate_net = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.dropout = nn.Dropout(dropout)
        self.beta = nn.Parameter(torch.tensor(beta_init, dtype=torch.float32))

    def forward(self, ego_src, exo_src, ego_mask=None, exo_mask=None):
        if not self.enabled:
            return ego_src
        ego_norm = self.norm_q(ego_src)
        kv_norm = self.norm_kv(exo_src)
        padding_mask_k = ~exo_mask
        if self._mha_batch_first:
            ctx, _ = self.cross_attn(ego_norm, kv_norm, kv_norm, key_padding_mask=padding_mask_k)
        else:
            q = ego_norm.transpose(0, 1)
            k = kv_norm.transpose(0, 1)
            v = kv_norm.transpose(0, 1)
            ctx, _ = self.cross_attn(q, k, v, key_padding_mask=padding_mask_k)
            ctx = ctx.transpose(0, 1)
        gate_in = torch.cat([ego_src, ctx, (ego_src - ctx).abs(), ego_src * ctx], dim=-1)
        gate = self.gate_net(gate_in)
        inj = torch.sigmoid(self.beta) * gate * self.dropout(ctx)
        mid = ego_src + inj
        return mid + self.ffn(self.ffn_norm(mid))


class PROVETransformer(nn.Module):
    def __init__(
        self,
        d_model=256,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
        activation="gelu",
        return_intermediate_dec=False,
        num_feature_levels=4,
        dec_n_points=4,
        enc_n_points=4,
        prim_beta_init=0.1,
        prim_enable=True,
        decoder_view_mode="shared",
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.num_feature_levels = num_feature_levels
        self.num_decoder_layers = num_decoder_layers
        self.decoder_view_mode = decoder_view_mode

        encoder_layer = DeformableTransformerEncoderLayer(
            d_model,
            dim_feedforward,
            dropout,
            activation,
            num_feature_levels,
            nhead,
            enc_n_points,
        )
        self.encoder_layers_ego = _get_clones(encoder_layer, num_encoder_layers)
        self.encoder_layers_exo = _get_clones(encoder_layer, num_encoder_layers)
        self.prim_layers = nn.ModuleList(
            [
                PRIM(
                    d_model,
                    nhead,
                    dropout,
                    beta_init=prim_beta_init,
                    enabled=prim_enable,
                )
                for _ in range(num_encoder_layers)
            ]
        )

        decoder_layer = DeformableTransformerDecoderLayer(
            d_model,
            dim_feedforward,
            dropout,
            activation,
            num_feature_levels,
            nhead,
            dec_n_points,
        )
        base_decoder = DeformableTransformerDecoder(decoder_layer, num_decoder_layers, return_intermediate_dec)
        base_reference = nn.Linear(d_model, 1)
        if self.decoder_view_mode == "independent":
            self.decoder_ego = base_decoder
            self.decoder_exo = copy.deepcopy(base_decoder)
            self.reference_points_ego = base_reference
            self.reference_points_exo = copy.deepcopy(base_reference)
        else:
            self.decoder_ego = base_decoder
            self.decoder_exo = base_decoder
            self.reference_points_ego = base_reference
            self.reference_points_exo = base_reference
        # Keep the decoder path used by paper checkpoints.
        self.decoder = self.decoder_ego

        self.level_embed = nn.Parameter(torch.Tensor(num_feature_levels, d_model))
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        seen_ref = set()
        for ref_layer in [self.reference_points_ego, self.reference_points_exo]:
            if id(ref_layer) in seen_ref:
                continue
            nn.init.xavier_uniform_(ref_layer.weight, gain=1.0)
            nn.init.constant_(ref_layer.bias, 0.0)
            seen_ref.add(id(ref_layer))
        nn.init.normal_(self.level_embed)

    def _select_by_stream(self, stream, ego_obj, exo_obj):
        return ego_obj if stream == "ego" else exo_obj

    def set_bbox_head(self, bbox_head):
        seen_decoders = set()
        for decoder in [self.decoder_ego, self.decoder_exo]:
            if id(decoder) in seen_decoders:
                continue
            decoder.bbox_head = bbox_head
            seen_decoders.add(id(decoder))

    def get_valid_ratio(self, mask):
        return torch.sum(~mask, 1).float() / mask.shape[1]

    def prepare_multiscale_input(self, srcs, masks, pos_embeds):
        src_flatten, mask_flatten, lvl_pos_embed_flatten, temporal_shapes = [], [], [], []
        for lvl, (src, mask, pos_embed) in enumerate(zip(srcs, masks, pos_embeds)):
            length = src.shape[-1]
            temporal_shapes.append(length)
            src = src.transpose(1, 2)
            pos_embed = pos_embed.transpose(1, 2)
            lvl_pos_embed_flatten.append(pos_embed + self.level_embed[lvl].view(1, 1, -1))
            src_flatten.append(src)
            mask_flatten.append(mask)

        src_flatten = torch.cat(src_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        temporal_shapes = torch.as_tensor(temporal_shapes, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat((temporal_shapes.new_zeros((1,)), temporal_shapes.cumsum(0)[:-1]))
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)
        return src_flatten, mask_flatten, lvl_pos_embed_flatten, temporal_shapes, level_start_index, valid_ratios

    def get_reference_points(self, temporal_shapes, valid_ratios, device):
        reference_points_list = []
        for lvl, length in enumerate(temporal_shapes):
            length = int(length.item()) if torch.is_tensor(length) else int(length)
            ref = torch.linspace(0.5, length - 0.5, length, dtype=torch.float32, device=device)
            ref = ref.reshape(-1)[None] / (valid_ratios[:, None, lvl] * length)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points[:, :, :, None]

    def _decode_branch(self, memory, temporal_shapes, level_start_index, valid_ratios, query_embed, mask_flatten, stream):
        bs = memory.shape[0]
        decoder = self._select_by_stream(stream, self.decoder_ego, self.decoder_exo)
        ref_layer = self._select_by_stream(stream, self.reference_points_ego, self.reference_points_exo)

        query_pos, tgt = torch.chunk(query_embed, 2, dim=1)
        query_pos = query_pos.unsqueeze(0).expand(bs, -1, -1)
        tgt = tgt.unsqueeze(0).expand(bs, -1, -1)


        ref_pts_query = ref_layer(query_pos).sigmoid()
        hs, inter_ref = decoder(
            tgt,
            ref_pts_query,
            memory,
            temporal_shapes,
            level_start_index,
            valid_ratios,
            query_pos=query_pos,
            src_padding_mask=mask_flatten,
            stream=stream,
        )
        others = {
            "memory": memory,
            "mask_flatten": mask_flatten,
            "spatial_shapes": temporal_shapes,
            "level_start_index": level_start_index,
            "valid_ratios": valid_ratios,
            "proposals_mask": torch.ones(bs, query_pos.shape[1], device=memory.device, dtype=torch.bool),
        }
        return hs, inter_ref, others, ref_pts_query

    def encode_reference(self, srcs_exo, masks_exo, pos_exo, query_embed_exo):
        """Encode/decode an Exo reference once for later online Ego queries."""
        src_flat, mask_flat, pos_flat, shapes, start_idx, valid_ratios = self.prepare_multiscale_input(
            srcs_exo, masks_exo, pos_exo
        )
        ref_pts = self.get_reference_points(shapes, valid_ratios, src_flat.device)
        memory = src_flat
        layer_memories = []
        for layer_exo in self.encoder_layers_exo:
            memory = layer_exo(memory, pos_flat, ref_pts, shapes, start_idx, mask_flat)
            layer_memories.append(memory)
        exo_branch = self._decode_branch(
            memory, shapes, start_idx, valid_ratios, query_embed_exo, mask_flat, stream="exo"
        )
        return {
            "layer_memories": tuple(layer_memories),
            "mask_flatten": mask_flat,
            "temporal_shapes": shapes,
            "level_start_index": start_idx,
            "valid_ratios": valid_ratios,
            "exo_branch": exo_branch[:3],
            "init_reference_exo": exo_branch[3],
        }

    def forward_with_reference_cache(self, srcs_ego, masks_ego, pos_ego, query_embed_ego, reference_cache):
        """Run only the online Ego encoder/decoder while reusing cached Exo states."""
        src_flat, mask_flat, pos_flat, shapes, start_idx, valid_ratios = self.prepare_multiscale_input(
            srcs_ego, masks_ego, pos_ego
        )
        ref_pts = self.get_reference_points(shapes, valid_ratios, src_flat.device)
        memory = src_flat
        cached_layers = reference_cache["layer_memories"]
        if len(cached_layers) != len(self.encoder_layers_ego):
            raise ValueError("reference cache encoder depth does not match Ego encoder depth")
        exo_mask = ~reference_cache["mask_flatten"]
        for layer_ego, prim, memory_exo in zip(self.encoder_layers_ego, self.prim_layers, cached_layers):
            memory = layer_ego(memory, pos_flat, ref_pts, shapes, start_idx, mask_flat)
            memory = prim(memory, memory_exo, ego_mask=~mask_flat, exo_mask=exo_mask)
        ego_branch = self._decode_branch(
            memory, shapes, start_idx, valid_ratios, query_embed_ego, mask_flat, stream="ego"
        )
        return (
            ego_branch[:3],
            reference_cache["exo_branch"],
            ego_branch[3],
            reference_cache["init_reference_exo"],
        )

    def forward(self, srcs_ego, masks_ego, pos_ego, srcs_exo, masks_exo, pos_exo, query_embed_ego, query_embed_exo=None):
        src_flat_ego, mask_flat_ego, pos_flat_ego, shapes_ego, start_idx_ego, valid_ratios_ego = self.prepare_multiscale_input(srcs_ego, masks_ego, pos_ego)
        src_flat_exo, mask_flat_exo, pos_flat_exo, shapes_exo, start_idx_exo, valid_ratios_exo = self.prepare_multiscale_input(srcs_exo, masks_exo, pos_exo)

        ref_pts_ego = self.get_reference_points(shapes_ego, valid_ratios_ego, src_flat_ego.device)
        ref_pts_exo = self.get_reference_points(shapes_exo, valid_ratios_exo, src_flat_exo.device)

        mem_ego = src_flat_ego
        mem_exo = src_flat_exo
        for layer_ego, layer_exo, prim in zip(self.encoder_layers_ego, self.encoder_layers_exo, self.prim_layers):
            mem_ego = layer_ego(mem_ego, pos_flat_ego, ref_pts_ego, shapes_ego, start_idx_ego, mask_flat_ego)
            mem_exo = layer_exo(mem_exo, pos_flat_exo, ref_pts_exo, shapes_exo, start_idx_exo, mask_flat_exo)
            mem_ego = prim(mem_ego, mem_exo, ego_mask=~mask_flat_ego, exo_mask=~mask_flat_exo)

        if query_embed_exo is None:
            query_embed_exo = query_embed_ego
        ego_branch = self._decode_branch(mem_ego, shapes_ego, start_idx_ego, valid_ratios_ego, query_embed_ego, mask_flat_ego, stream="ego")
        exo_branch = self._decode_branch(mem_exo, shapes_exo, start_idx_exo, valid_ratios_exo, query_embed_exo, mask_flat_exo, stream="exo")
        hs_ego, inter_ref_ego, others_ego, init_reference_out_ego = ego_branch
        hs_exo, inter_ref_exo, others_exo, init_reference_out_exo = exo_branch
        return (
            hs_ego,
            inter_ref_ego,
            others_ego,
        ), (
            hs_exo,
            inter_ref_exo,
            others_exo,
        ), init_reference_out_ego, init_reference_out_exo
