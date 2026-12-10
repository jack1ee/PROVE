"""Log-space lattice operations for Monotonic CRF inference."""

import torch


class MonotonicCRF:
    pair_crf_skip_ego_logit = 0.0
    pair_crf_skip_exo_logit = 0.0

    def _monotonic_crf_reverse_padded_scores(self, match_score, lengths_ego, lengths_exo):
        reversed_score = match_score.new_full(match_score.shape, float("-inf"))
        batch_size = int(match_score.shape[0])
        for b in range(batch_size):
            num_ego = int(lengths_ego[b].item())
            num_exo = int(lengths_exo[b].item())
            if num_ego <= 0 or num_exo <= 0:
                continue
            reversed_score[b, :num_ego, :num_exo] = torch.flip(match_score[b, :num_ego, :num_exo], dims=(0, 1))
        return reversed_score

    def _monotonic_crf_diagonals_to_lattice(self, diag_values, diag_i_starts, num_ego, num_exo):
        batch_size = int(diag_values[0].shape[0])
        lattice = diag_values[0].new_full((batch_size, num_ego + 1, num_exo + 1), float("-inf"))
        for diag_id, diag_tensor in enumerate(diag_values):
            i_start = diag_i_starts[diag_id]
            diag_len = int(diag_tensor.shape[1])
            for offset in range(diag_len):
                i_idx = i_start + offset
                j_idx = diag_id - i_idx
                lattice[:, i_idx, j_idx] = diag_tensor[:, offset]
        return lattice

    def _monotonic_crf_forward_diagonals_batched(self, match_score, lengths_ego, lengths_exo, skip_ego_score, skip_exo_score):
        batch_size, num_ego, num_exo = match_score.shape
        diag_values = [match_score.new_zeros((batch_size, 1))]
        diag_i_starts = [0]

        for diag_id in range(1, num_ego + num_exo + 1):
            i_start = max(0, diag_id - num_exo)
            i_end = min(num_ego, diag_id)
            i_vals = torch.arange(i_start, i_end + 1, device=match_score.device, dtype=torch.long)
            j_vals = diag_id - i_vals
            cur_len = int(i_vals.numel())
            candidates = match_score.new_full((batch_size, 3, cur_len), float("-inf"))

            prev_diag = diag_values[diag_id - 1]
            prev_i_start = diag_i_starts[diag_id - 1]

            up_mask = i_vals > 0
            if bool(up_mask.any()):
                up_pos = torch.nonzero(up_mask, as_tuple=False).flatten()
                up_src = (i_vals.index_select(0, up_pos) - 1 - prev_i_start).long()
                candidates[:, 0, up_pos] = prev_diag.index_select(1, up_src) + skip_ego_score

            left_mask = j_vals > 0
            if bool(left_mask.any()):
                left_pos = torch.nonzero(left_mask, as_tuple=False).flatten()
                left_src = (i_vals.index_select(0, left_pos) - prev_i_start).long()
                candidates[:, 1, left_pos] = prev_diag.index_select(1, left_src) + skip_exo_score

            if diag_id >= 2:
                prev_prev_diag = diag_values[diag_id - 2]
                prev_prev_i_start = diag_i_starts[diag_id - 2]
                match_mask = up_mask & left_mask
                if bool(match_mask.any()):
                    match_pos = torch.nonzero(match_mask, as_tuple=False).flatten()
                    match_i = i_vals.index_select(0, match_pos)
                    match_j = j_vals.index_select(0, match_pos)
                    diag_src = (match_i - 1 - prev_prev_i_start).long()
                    match_term = prev_prev_diag.index_select(1, diag_src) + match_score[:, match_i - 1, match_j - 1]
                    candidates[:, 2, match_pos] = match_term

            cur_diag = torch.logsumexp(candidates, dim=1)
            valid_mask = (i_vals.unsqueeze(0) <= lengths_ego.unsqueeze(1)) & (j_vals.unsqueeze(0) <= lengths_exo.unsqueeze(1))
            cur_diag = torch.where(valid_mask, cur_diag, cur_diag.new_full(cur_diag.shape, float("-inf")))
            diag_values.append(cur_diag)
            diag_i_starts.append(i_start)

        return self._monotonic_crf_diagonals_to_lattice(diag_values, diag_i_starts, num_ego, num_exo)

    def _monotonic_crf_forward_backward_batched(self, match_score, lengths_ego, lengths_exo, skip_ego_score=None, skip_exo_score=None):
        if skip_ego_score is None:
            skip_ego_score = self.pair_crf_skip_ego_logit
        if skip_exo_score is None:
            skip_exo_score = self.pair_crf_skip_exo_logit
        alpha = self._monotonic_crf_forward_diagonals_batched(match_score, lengths_ego, lengths_exo, skip_ego_score, skip_exo_score)
        reversed_score = self._monotonic_crf_reverse_padded_scores(match_score, lengths_ego, lengths_exo)
        reversed_alpha = self._monotonic_crf_forward_diagonals_batched(
            reversed_score,
            lengths_ego,
            lengths_exo,
            skip_ego_score,
            skip_exo_score,
        )
        beta = reversed_alpha.new_full(reversed_alpha.shape, float("-inf"))
        batch_size = int(match_score.shape[0])
        for b in range(batch_size):
            num_ego = int(lengths_ego[b].item())
            num_exo = int(lengths_exo[b].item())
            beta[b, :num_ego + 1, :num_exo + 1] = torch.flip(
                reversed_alpha[b, :num_ego + 1, :num_exo + 1],
                dims=(0, 1),
            )
        batch_ids = torch.arange(match_score.shape[0], device=match_score.device, dtype=torch.long)
        log_z = alpha[batch_ids, lengths_ego, lengths_exo]
        if not torch.isfinite(log_z).all():
            bad_batch_ids = torch.nonzero(~torch.isfinite(log_z), as_tuple=False).flatten()
            bad_summaries = []
            for bad_idx in bad_batch_ids[:4].tolist():
                num_ego = int(lengths_ego[bad_idx].item())
                num_exo = int(lengths_exo[bad_idx].item())
                local_score = match_score[bad_idx, :num_ego, :num_exo]
                nan_count = int(torch.isnan(local_score).sum().item())
                posinf_count = int(torch.isposinf(local_score).sum().item())
                neginf_count = int(torch.isneginf(local_score).sum().item())
                finite_mask = torch.isfinite(local_score)
                if bool(finite_mask.any()):
                    finite_vals = local_score[finite_mask]
                    finite_min = float(finite_vals.min().item())
                    finite_max = float(finite_vals.max().item())
                else:
                    finite_min = 0.0
                    finite_max = 0.0
                bad_summaries.append(
                    "b{} len=({},{}) nan={} +inf={} -inf={} finite_min={:.4f} finite_max={:.4f}".format(
                        bad_idx,
                        num_ego,
                        num_exo,
                        nan_count,
                        posinf_count,
                        neginf_count,
                        finite_min,
                        finite_max,
                    )
                )
            raise RuntimeError(
                "monotonic_crf forward-backward produced a non-finite partition. {}".format(
                    " | ".join(bad_summaries)
                )
            )
        edge_log_prob = alpha[:, :-1, :-1] + match_score + beta[:, 1:, 1:] - log_z[:, None, None]
        match_marginals = torch.clamp(edge_log_prob.exp(), min=0.0, max=1.0)
        valid_edge_mask = (
            torch.arange(match_score.shape[1], device=match_score.device, dtype=torch.long).view(1, -1, 1) < lengths_ego.view(-1, 1, 1)
        ) & (
            torch.arange(match_score.shape[2], device=match_score.device, dtype=torch.long).view(1, 1, -1) < lengths_exo.view(-1, 1, 1)
        )
        match_marginals = torch.where(valid_edge_mask, match_marginals, torch.zeros_like(match_marginals))
        return alpha, beta, log_z, match_marginals

    def _monotonic_crf_forward_backward(self, match_score, skip_ego_score=None, skip_exo_score=None):
        lengths_ego = torch.as_tensor([match_score.shape[0]], device=match_score.device, dtype=torch.long)
        lengths_exo = torch.as_tensor([match_score.shape[1]], device=match_score.device, dtype=torch.long)
        alpha, beta, log_z, match_marginals = self._monotonic_crf_forward_backward_batched(
            match_score.unsqueeze(0),
            lengths_ego,
            lengths_exo,
            skip_ego_score=skip_ego_score,
            skip_exo_score=skip_exo_score,
        )
        return alpha[0], beta[0], log_z[0], match_marginals[0]

    def _monotonic_crf_viterbi_batched(self, match_score, lengths_ego, lengths_exo, skip_ego_score=None, skip_exo_score=None):
        if skip_ego_score is None:
            skip_ego_score = self.pair_crf_skip_ego_logit
        if skip_exo_score is None:
            skip_exo_score = self.pair_crf_skip_exo_logit
        batch_size, num_ego, num_exo = match_score.shape
        diag_values = [match_score.new_zeros((batch_size, 1))]
        diag_i_starts = [0]
        action = torch.full((batch_size, num_ego + 1, num_exo + 1), -1, device=match_score.device, dtype=torch.long)

        for diag_id in range(1, num_ego + num_exo + 1):
            i_start = max(0, diag_id - num_exo)
            i_end = min(num_ego, diag_id)
            i_vals = torch.arange(i_start, i_end + 1, device=match_score.device, dtype=torch.long)
            j_vals = diag_id - i_vals
            cur_len = int(i_vals.numel())
            candidates = match_score.new_full((batch_size, 3, cur_len), float("-inf"))

            prev_diag = diag_values[diag_id - 1]
            prev_i_start = diag_i_starts[diag_id - 1]

            up_mask = i_vals > 0
            if bool(up_mask.any()):
                up_pos = torch.nonzero(up_mask, as_tuple=False).flatten()
                up_src = (i_vals.index_select(0, up_pos) - 1 - prev_i_start).long()
                candidates[:, 0, up_pos] = prev_diag.index_select(1, up_src) + skip_ego_score

            left_mask = j_vals > 0
            if bool(left_mask.any()):
                left_pos = torch.nonzero(left_mask, as_tuple=False).flatten()
                left_src = (i_vals.index_select(0, left_pos) - prev_i_start).long()
                candidates[:, 1, left_pos] = prev_diag.index_select(1, left_src) + skip_exo_score

            if diag_id >= 2:
                prev_prev_diag = diag_values[diag_id - 2]
                prev_prev_i_start = diag_i_starts[diag_id - 2]
                match_mask = up_mask & left_mask
                if bool(match_mask.any()):
                    match_pos = torch.nonzero(match_mask, as_tuple=False).flatten()
                    match_i = i_vals.index_select(0, match_pos)
                    match_j = j_vals.index_select(0, match_pos)
                    diag_src = (match_i - 1 - prev_prev_i_start).long()
                    match_term = prev_prev_diag.index_select(1, diag_src) + match_score[:, match_i - 1, match_j - 1]
                    candidates[:, 2, match_pos] = match_term

            best_score, best_action = torch.max(candidates, dim=1)
            valid_mask = (i_vals.unsqueeze(0) <= lengths_ego.unsqueeze(1)) & (j_vals.unsqueeze(0) <= lengths_exo.unsqueeze(1))
            best_score = torch.where(valid_mask, best_score, best_score.new_full(best_score.shape, float("-inf")))
            best_action = torch.where(valid_mask, best_action, best_action.new_full(best_action.shape, -1))
            diag_values.append(best_score)
            diag_i_starts.append(i_start)
            for offset in range(cur_len):
                action[:, i_vals[offset], j_vals[offset]] = best_action[:, offset]

        dp = self._monotonic_crf_diagonals_to_lattice(diag_values, diag_i_starts, num_ego, num_exo)
        batch_ids = torch.arange(batch_size, device=match_score.device, dtype=torch.long)
        path_scores = dp[batch_ids, lengths_ego, lengths_exo]
        matched_pairs_batch = []
        for b in range(batch_size):
            i = int(lengths_ego[b].item())
            j = int(lengths_exo[b].item())
            matched_pairs = []
            while i > 0 or j > 0:
                step = int(action[b, i, j].item())
                if step < 0:
                    break
                if step == 2:
                    matched_pairs.append((i - 1, j - 1))
                    i -= 1
                    j -= 1
                elif step == 0:
                    i -= 1
                else:
                    j -= 1
            matched_pairs.reverse()
            matched_pairs_batch.append(matched_pairs)
        return matched_pairs_batch, path_scores

    def _monotonic_crf_viterbi(self, match_score, skip_ego_score=None, skip_exo_score=None):
        lengths_ego = torch.as_tensor([match_score.shape[0]], device=match_score.device, dtype=torch.long)
        lengths_exo = torch.as_tensor([match_score.shape[1]], device=match_score.device, dtype=torch.long)
        matched_pairs_batch, path_scores = self._monotonic_crf_viterbi_batched(
            match_score.unsqueeze(0),
            lengths_ego,
            lengths_exo,
            skip_ego_score=skip_ego_score,
            skip_exo_score=skip_exo_score,
        )
        return matched_pairs_batch[0], path_scores[0]
