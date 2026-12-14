
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LargeMarginCosineLineHead(nn.Module):
    """
    Large-margin cosine classifier for line-level vulnerability localization.

    It explicitly separates vulnerable and non-vulnerable line representations
    on the unit hypersphere.  Inference uses the raw cosine decision logits;
    training subtracts an additive cosine margin from the ground-truth class.

    The scalar line logit is z_vul - z_benign, therefore
    sigmoid(line_logit) == softmax(class_logits)[..., 1].
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        dropout: float = 0.1,
        scale: float = 16.0,
        margin: float = 0.20,
    ):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.weight = nn.Parameter(torch.empty(2, hidden_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = float(scale)
        self.margin = float(margin)

    def forward(self, hidden: torch.Tensor):
        x = self.dropout(hidden)
        metric_features = F.normalize(self.proj(x), p=2, dim=-1)
        class_weight = F.normalize(self.weight, p=2, dim=-1)
        cosine = torch.matmul(metric_features, class_weight.t())
        class_logits = self.scale * cosine
        line_logits = class_logits[..., 1] - class_logits[..., 0]
        return line_logits, class_logits, metric_features

    def margin_loss(
        self,
        class_logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        pos_weight: Optional[float] = None,
    ) -> torch.Tensor:
        targets = targets.long()
        one_hot = F.one_hot(targets, num_classes=2).to(class_logits.dtype)
        margin_logits = class_logits - one_hot * (self.scale * self.margin)

        valid = mask.bool().reshape(-1)
        logits_flat = margin_logits.reshape(-1, 2)[valid]
        targets_flat = targets.reshape(-1)[valid]
        if logits_flat.numel() == 0:
            return class_logits.sum() * 0.0

        if pos_weight is None:
            class_weight = None
        else:
            class_weight = torch.tensor(
                [1.0, float(pos_weight)],
                device=class_logits.device,
                dtype=class_logits.dtype,
            )
        return F.cross_entropy(
            logits_flat,
            targets_flat,
            weight=class_weight,
        )

class FunctionHead(nn.Module):
    """
    Function classifier AFTER CodeT5:
      CodeT5 contextualized line features
      -> Conv1D
      -> GELU
      -> masked global max pooling
      -> dense
      -> 2-class logits
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        conv_dim: int = 300,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("func_conv_kernel must be odd.")
        self.conv = nn.Conv1d(
            hidden_dim,
            conv_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Linear(conv_dim, conv_dim)
        self.out = nn.Linear(conv_dim, 2)

    def forward(
        self,
        hidden: torch.Tensor,
        mask: torch.Tensor,
        return_features: bool = False,
        apply_dropout: bool = True,
    ):
        valid = mask.bool()
        x = hidden * valid.unsqueeze(-1).to(hidden.dtype)
        x = x.transpose(1, 2)  # [B,D,N]
        x = F.gelu(self.conv(x))
        x = x.masked_fill(~valid.unsqueeze(1), -1e4)
        x = x.max(dim=-1).values

        if apply_dropout:
            x = self.dropout(x)

        features = F.gelu(self.dense(x))
        logits = self.out(
            self.dropout(features) if apply_dropout else features
        )
        if return_features:
            return logits, features
        return logits

class E2ECBI(nn.Module):
    """
    Enhanced E2E-CBI:
      1) single-stage end-to-end dual-granularity detection;
      2) multi-view intervention (zero-mask + neutral replacement);
      3) hard pseudo-evidence mining with both line risk and semantic similarity;
      4) hard pseudo-evidence stability regularization;
      5) boundary weighting by function uncertainty + function/line disagreement.

    No OT, no Sinkhorn, no codebook, no prototype, no latent-scope branch,
    no Stage-I/Stage-II training.
    """

    def __init__(
        self,
        t5,
        hidden_dim: int = 768,
        dropout: float = 0.1,
        func_conv_dim: int = 300,
        func_conv_kernel: int = 3,
        line_scale: float = 16.0,
        line_margin: float = 0.20,
    ):
        super().__init__()
        self.t5 = t5
        self.word_embedding = t5.shared
        self.hidden_dim = hidden_dim

        self.rnn_statement_embedding = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        self.line_head = LargeMarginCosineLineHead(
            hidden_dim=hidden_dim,
            dropout=dropout,
            scale=line_scale,
            margin=line_margin,
        )
        self.func_head = FunctionHead(
            hidden_dim=hidden_dim,
            conv_dim=func_conv_dim,
            kernel_size=func_conv_kernel,
            dropout=dropout,
        )

    def encode_statements(
        self,
        input_ids: torch.Tensor,
        statement_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_lines, n_tokens = input_ids.shape
        token_emb = self.word_embedding(input_ids)
        flat = token_emb.reshape(
            bsz * n_lines,
            n_tokens,
            self.hidden_dim,
        )
        _, h = self.rnn_statement_embedding(flat)
        line_emb = h[-1].reshape(
            bsz,
            n_lines,
            self.hidden_dim,
        )

        return self.t5(
            inputs_embeds=line_emb,
            attention_mask=statement_mask,
        ).last_hidden_state

    @staticmethod
    def _masked_bce_with_logits(
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        pos_weight: Optional[float] = None,
    ) -> torch.Tensor:
        if pos_weight is None:
            loss = F.binary_cross_entropy_with_logits(
                logits,
                targets,
                reduction="none",
            )
        else:
            pw = torch.as_tensor(
                pos_weight,
                device=logits.device,
                dtype=logits.dtype,
            )
            loss = F.binary_cross_entropy_with_logits(
                logits,
                targets,
                reduction="none",
                pos_weight=pw,
            )
        loss = loss * mask.float()
        return loss.sum() / mask.float().sum().clamp_min(1.0)

    @staticmethod
    def _vulnerability_margin(
        func_logits: torch.Tensor,
    ) -> torch.Tensor:
        return func_logits[:, 1] - func_logits[:, 0]

    @staticmethod
    def _smooth_mil_probability(
        line_logits: torch.Tensor,
        statement_mask: torch.Tensor,
        temperature: float = 0.25,
    ) -> torch.Tensor:
        masked = line_logits.masked_fill(
            statement_mask == 0,
            -1e4,
        )
        mil_logit = (
            torch.logsumexp(
                masked / temperature,
                dim=1,
            )
            * temperature
        )
        return torch.sigmoid(mil_logit)

    @staticmethod
    def _safe_context_anchor(
        hidden: torch.Tensor,
        labels: torch.Tensor,
        statement_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Per-function neutral anchor from valid GT-negative lines.
        Detached intentionally to prevent the model from gaming the replacement
        view by moving the anchor representation.
        """
        valid = statement_mask.bool()
        benign_line_mask = valid & (labels <= 0.5)

        weight = benign_line_mask.float().unsqueeze(-1)
        count = weight.sum(dim=1).clamp_min(1.0)
        anchor = (hidden * weight).sum(dim=1) / count

        # Fallback for the rare function containing no GT-negative valid line.
        valid_weight = valid.float().unsqueeze(-1)
        fallback = (
            (hidden * valid_weight).sum(dim=1)
            / valid_weight.sum(dim=1).clamp_min(1.0)
        )
        has_benign = benign_line_mask.any(dim=1, keepdim=True)
        anchor = torch.where(has_benign, anchor, fallback)
        return anchor.detach()

    @staticmethod
    def _build_hard_pseudo_evidence_masks(
        hidden: torch.Tensor,
        labels: torch.Tensor,
        statement_mask: torch.Tensor,
        line_logits: torch.Tensor,
        func_labels: torch.Tensor,
        similarity_weight: float = 0.50,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build:
          vul_mask: all GT vulnerable lines
          spur_mask: same number of GT-negative lines selected by
                     line risk + semantic similarity to the vulnerable anchor
          eligible: vulnerable functions with both positive and negative lines

        Selection uses detached scores only.
        """
        valid = statement_mask.bool()
        vul_mask = (labels > 0.5) & valid
        spur_mask = torch.zeros_like(vul_mask)

        eligible = (
            (func_labels == 1)
            & (vul_mask.sum(dim=-1) > 0)
        )

        h_det = hidden.detach()
        h_norm = F.normalize(h_det, dim=-1)
        risk = torch.sigmoid(line_logits.detach())

        for b in range(labels.size(0)):
            if not bool(eligible[b].item()):
                continue

            num_vul = int(vul_mask[b].sum().item())
            neg_candidates = valid[b] & (~vul_mask[b])
            idx = torch.where(neg_candidates)[0]
            if idx.numel() == 0:
                continue

            vul_anchor = h_det[b, vul_mask[b]].mean(dim=0, keepdim=True)
            vul_anchor = F.normalize(vul_anchor, dim=-1)
            cos = torch.matmul(
                h_norm[b, idx],
                vul_anchor.squeeze(0),
            )
            cos01 = (cos + 1.0) * 0.5

            score = (
                risk[b, idx]
                + similarity_weight * cos01
            )

            k = min(num_vul, int(idx.numel()))
            chosen_local = torch.topk(
                score,
                k=k,
                largest=True,
            ).indices
            chosen = idx[chosen_local]
            spur_mask[b, chosen] = True

        eligible = (
            eligible
            & (spur_mask.sum(dim=-1) > 0)
        )
        return vul_mask, spur_mask, eligible

    @staticmethod
    def _replace_masked_lines(
        hidden: torch.Tensor,
        line_mask: torch.Tensor,
        anchor: torch.Tensor,
    ) -> torch.Tensor:
        return torch.where(
            line_mask.unsqueeze(-1),
            anchor.unsqueeze(1).expand_as(hidden),
            hidden,
        )

    @staticmethod
    def cross_class_hard_overlap_loss(
        metric_features: torch.Tensor,
        labels: torch.Tensor,
        statement_mask: torch.Tensor,
        line_logits: torch.Tensor,
        similarity_margin: float = 0.30,
        topk_pairs: int = 256,
        max_positive_lines: int = 64,
        max_negative_lines: int = 256,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Training-only Cross-Class Hard-Overlap Separation (HOS).

        Motivation:
          V2 can classify many lines correctly, but vulnerable and benign line
          representations still overlap heavily.  We therefore act directly on
          the normalized metric space used by the V2 line classifier.

        Important design choice:
          - DO NOT pull all vulnerable lines into one cluster;
          - DO NOT pull all benign lines into one cluster;
          - ONLY repel the most confusing cross-class pairs.

        This preserves multi-modal code semantics while explicitly opening a
        margin between opposite-label representations that are currently too
        similar.

        Hard positives are vulnerable lines with the LOWEST current vulnerable
        probability. Hard negatives are benign lines with the HIGHEST current
        vulnerable probability. Among these candidates, only the cross-class
        pairs with the largest cosine similarities are penalized.
        """
        valid = statement_mask.bool().reshape(-1)
        target = labels.reshape(-1) > 0.5
        feats = metric_features.reshape(-1, metric_features.size(-1))
        logits = line_logits.reshape(-1)

        pos_idx = torch.where(valid & target)[0]
        neg_idx = torch.where(valid & (~target))[0]

        zero = metric_features.sum() * 0.0
        if pos_idx.numel() == 0 or neg_idx.numel() == 0:
            return zero, {
                "overlap_hard_similarity": zero.detach(),
                "overlap_max_similarity": zero.detach(),
                "overlap_pair_count": zero.detach(),
            }

        with torch.no_grad():
            prob = torch.sigmoid(logits.detach())

            if pos_idx.numel() > max_positive_lines:
                # Lowest vulnerable probabilities = hardest positive lines.
                pos_order = torch.topk(
                    -prob[pos_idx],
                    k=max_positive_lines,
                    largest=True,
                ).indices
                pos_idx = pos_idx[pos_order]

            if neg_idx.numel() > max_negative_lines:
                # Highest vulnerable probabilities = hardest benign lines.
                neg_order = torch.topk(
                    prob[neg_idx],
                    k=max_negative_lines,
                    largest=True,
                ).indices
                neg_idx = neg_idx[neg_order]

        pos_feat = F.normalize(feats[pos_idx], p=2, dim=-1)
        neg_feat = F.normalize(feats[neg_idx], p=2, dim=-1)
        similarity = torch.matmul(pos_feat, neg_feat.t())
        flat_similarity = similarity.reshape(-1)

        k = min(int(topk_pairs), int(flat_similarity.numel()))
        if k <= 0:
            return zero, {
                "overlap_hard_similarity": zero.detach(),
                "overlap_max_similarity": zero.detach(),
                "overlap_pair_count": zero.detach(),
            }

        hard_similarity = torch.topk(
            flat_similarity,
            k=k,
            largest=True,
        ).values

        # Squared hinge: once an opposite-class pair is sufficiently separated,
        # it contributes exactly zero and therefore does not distort the already
        # useful V2 representation geometry.
        violation = F.relu(hard_similarity - float(similarity_margin))
        loss = (violation * violation).mean()

        diagnostics = {
            "overlap_hard_similarity": hard_similarity.mean().detach(),
            "overlap_max_similarity": hard_similarity.max().detach(),
            "overlap_pair_count": torch.as_tensor(
                float(k),
                device=metric_features.device,
            ).detach(),
        }
        return loss, diagnostics

    def enhanced_evidence_intervention_loss(
        self,
        hidden: torch.Tensor,
        statement_mask: torch.Tensor,
        labels: torch.Tensor,
        func_labels: torch.Tensor,
        line_logits: torch.Tensor,
        base_func_logits: torch.Tensor,
        mil_prob: torch.Tensor,
        cbi_margin: float = 0.50,
        necessity_margin: float = 0.25,
        cbi_min_weight: float = 0.10,
        uncertainty_weight: float = 0.50,
        disagreement_weight: float = 0.50,
        hard_similarity_weight: float = 0.50,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        """
        Multi-view causal-inspired evidence intervention.

        Vulnerable evidence views:
          H_v_zero: GT vulnerable lines -> 0
          H_v_repl: GT vulnerable lines -> neutral anchor

        Hard pseudo-evidence control views:
          H_s_zero: hard GT-negative lines -> 0
          H_s_repl: hard GT-negative lines -> neutral anchor

        Robust gap:
          delta_v = min(delta_v_zero, delta_v_repl)
          delta_s = max(delta_s_zero, delta_s_repl)

        This requires the true vulnerable evidence to remain more influential
        than hard pseudo-evidence under BOTH intervention styles.
        """
        vul_mask, spur_mask, eligible = (
            self._build_hard_pseudo_evidence_masks(
                hidden=hidden,
                labels=labels,
                statement_mask=statement_mask,
                line_logits=line_logits,
                func_labels=func_labels,
                similarity_weight=hard_similarity_weight,
            )
        )

        zero = hidden.sum() * 0.0
        if not bool(eligible.any().item()):
            diag = {
                "delta_vul": zero.detach(),
                "delta_spur": zero.detach(),
                "delta_vul_zero": zero.detach(),
                "delta_vul_replace": zero.detach(),
                "delta_spur_zero": zero.detach(),
                "delta_spur_replace": zero.detach(),
                "evidence_gap": zero.detach(),
                "boundary_weight": zero.detach(),
                "eligible_ratio": zero.detach(),
                "uncertainty": zero.detach(),
                "disagreement": zero.detach(),
            }
            return zero, zero, zero, diag

        neutral_anchor = self._safe_context_anchor(
            hidden,
            labels,
            statement_mask,
        )

        # Vulnerable-evidence views.
        h_v_zero = hidden.masked_fill(
            vul_mask.unsqueeze(-1),
            0.0,
        )
        h_v_repl = self._replace_masked_lines(
            hidden,
            vul_mask,
            neutral_anchor,
        )

        # Hard pseudo-evidence views.
        h_s_zero = hidden.masked_fill(
            spur_mask.unsqueeze(-1),
            0.0,
        )
        h_s_repl = self._replace_masked_lines(
            hidden,
            spur_mask,
            neutral_anchor,
        )

        # Deterministic head passes: intervention differences should not be
        # contaminated by independent dropout masks.
        base_cbi_logits = self.func_head(
            hidden,
            statement_mask,
            apply_dropout=False,
        )
        v_zero_logits = self.func_head(
            h_v_zero,
            statement_mask,
            apply_dropout=False,
        )
        v_repl_logits = self.func_head(
            h_v_repl,
            statement_mask,
            apply_dropout=False,
        )
        s_zero_logits = self.func_head(
            h_s_zero,
            statement_mask,
            apply_dropout=False,
        )
        s_repl_logits = self.func_head(
            h_s_repl,
            statement_mask,
            apply_dropout=False,
        )

        base_margin = self._vulnerability_margin(base_cbi_logits)
        delta_v_zero = (
            base_margin
            - self._vulnerability_margin(v_zero_logits)
        )
        delta_v_repl = (
            base_margin
            - self._vulnerability_margin(v_repl_logits)
        )
        delta_s_zero = (
            base_margin
            - self._vulnerability_margin(s_zero_logits)
        )
        delta_s_repl = (
            base_margin
            - self._vulnerability_margin(s_repl_logits)
        )

        # Robust worst-case evidence gap across intervention styles.
        delta_v = torch.minimum(
            delta_v_zero,
            delta_v_repl,
        )
        delta_s = torch.maximum(
            delta_s_zero,
            delta_s_repl,
        )
        evidence_gap = delta_v - delta_s

        # Boundary weighting.
        p_func = torch.softmax(
            base_func_logits.detach(),
            dim=-1,
        )[:, 1]
        uncertainty = 4.0 * p_func * (1.0 - p_func)
        disagreement = (
            p_func
            - mil_prob.detach()
        ).abs()

        boundary_weight = (
            cbi_min_weight
            + uncertainty_weight * uncertainty
            + disagreement_weight * disagreement
        )

        # 1) True vulnerable evidence should dominate hard pseudo-evidence.
        cbi_hinge = F.relu(
            cbi_margin
            - evidence_gap
        )

        # 2) True vulnerable evidence must have nontrivial necessity.
        necessity_hinge = F.relu(
            necessity_margin
            - delta_v
        )

        # 3) Removing/replacing hard pseudo-evidence should not strongly
        #    change the function margin.
        stability_per_sample = 0.5 * (
            F.smooth_l1_loss(
                delta_s_zero,
                torch.zeros_like(delta_s_zero),
                reduction="none",
            )
            + F.smooth_l1_loss(
                delta_s_repl,
                torch.zeros_like(delta_s_repl),
                reduction="none",
            )
        )

        sel = eligible.float()
        denom = (
            boundary_weight * sel
        ).sum().clamp_min(1e-8)

        cbi_loss = (
            boundary_weight
            * cbi_hinge
            * sel
        ).sum() / denom

        necessity_loss = (
            boundary_weight
            * necessity_hinge
            * sel
        ).sum() / denom

        stability_loss = (
            boundary_weight
            * stability_per_sample
            * sel
        ).sum() / denom

        diag = {
            "delta_vul": delta_v[eligible].mean().detach(),
            "delta_spur": delta_s[eligible].mean().detach(),
            "delta_vul_zero": delta_v_zero[eligible].mean().detach(),
            "delta_vul_replace": delta_v_repl[eligible].mean().detach(),
            "delta_spur_zero": delta_s_zero[eligible].mean().detach(),
            "delta_spur_replace": delta_s_repl[eligible].mean().detach(),
            "evidence_gap": evidence_gap[eligible].mean().detach(),
            "boundary_weight": boundary_weight[eligible].mean().detach(),
            "eligible_ratio": eligible.float().mean().detach(),
            "uncertainty": uncertainty[eligible].mean().detach(),
            "disagreement": disagreement[eligible].mean().detach(),
        }
        return cbi_loss, necessity_loss, stability_loss, diag

    def forward(
        self,
        input_ids: torch.Tensor,
        statement_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        func_labels: Optional[torch.Tensor] = None,
        line_pos_weight: Optional[float] = None,
        func_pos_weight: Optional[float] = None,
        consistency_weight: float = 0.10,
        cbi_weight: float = 0.20,
        necessity_weight: float = 0.05,
        stability_weight: float = 0.10,
        cbi_margin: float = 0.50,
        necessity_margin: float = 0.25,
        cbi_min_weight: float = 0.10,
        cbi_uncertainty_weight: float = 0.50,
        cbi_disagreement_weight: float = 0.50,
        hard_similarity_weight: float = 0.50,
        overlap_weight: float = 0.0,
        overlap_margin: float = 0.30,
        overlap_topk_pairs: int = 256,
        overlap_max_positive_lines: int = 64,
        overlap_max_negative_lines: int = 256,
    ) -> Dict[str, torch.Tensor]:
        h = self.encode_statements(
            input_ids,
            statement_mask,
        )

        line_logits, line_class_logits, line_metric_features = self.line_head(h)
        func_logits, func_features = self.func_head(
            h,
            statement_mask,
            return_features=True,
        )

        line_probs = (
            torch.sigmoid(line_logits)
            * statement_mask.float()
        )
        func_probs = torch.softmax(
            func_logits,
            dim=-1,
        )
        mil_prob = self._smooth_mil_probability(
            line_logits,
            statement_mask,
        )

        out = {
            "line_logits": line_logits,
            "line_class_logits": line_class_logits,
            "line_metric_features": line_metric_features,
            "line_probs": line_probs,
            "func_logits": func_logits,
            "func_probs": func_probs,
            "func_features": func_features,
            "mil_prob": mil_prob,
        }

        if labels is None or func_labels is None:
            return out

        labels = labels.float()
        func_labels = func_labels.long()

        line_loss = self.line_head.margin_loss(
            line_class_logits,
            labels,
            statement_mask,
            line_pos_weight,
        )

        if func_pos_weight is None:
            func_loss = F.cross_entropy(
                func_logits,
                func_labels,
            )
        else:
            func_weight = torch.tensor(
                [1.0, float(func_pos_weight)],
                device=func_logits.device,
                dtype=func_logits.dtype,
            )
            func_loss = F.cross_entropy(
                func_logits,
                func_labels,
                weight=func_weight,
            )

        cons_loss = F.mse_loss(
            func_probs[:, 1],
            mil_prob,
        )

        (
            cbi_loss,
            necessity_loss,
            stability_loss,
            diag,
        ) = self.enhanced_evidence_intervention_loss(
            hidden=h,
            statement_mask=statement_mask,
            labels=labels,
            func_labels=func_labels,
            line_logits=line_logits,
            base_func_logits=func_logits,
            mil_prob=mil_prob,
            cbi_margin=cbi_margin,
            necessity_margin=necessity_margin,
            cbi_min_weight=cbi_min_weight,
            uncertainty_weight=cbi_uncertainty_weight,
            disagreement_weight=cbi_disagreement_weight,
            hard_similarity_weight=hard_similarity_weight,
        )

        overlap_loss, overlap_diag = self.cross_class_hard_overlap_loss(
            metric_features=line_metric_features,
            labels=labels,
            statement_mask=statement_mask,
            line_logits=line_logits,
            similarity_margin=overlap_margin,
            topk_pairs=overlap_topk_pairs,
            max_positive_lines=overlap_max_positive_lines,
            max_negative_lines=overlap_max_negative_lines,
        )

        total = (
            line_loss
            + func_loss
            + consistency_weight * cons_loss
            + cbi_weight * cbi_loss
            + necessity_weight * necessity_loss
            + stability_weight * stability_loss
            + overlap_weight * overlap_loss
        )

        out.update(
            {
                "loss": total,
                "line_loss": line_loss.detach(),
                "line_margin_loss": line_loss.detach(),
                "func_loss": func_loss.detach(),
                "cons_loss": cons_loss.detach(),
                "cbi_loss": cbi_loss.detach(),
                "necessity_loss": necessity_loss.detach(),
                "stability_loss": stability_loss.detach(),
                "overlap_loss": overlap_loss.detach(),
                "overlap_weight": torch.as_tensor(
                    float(overlap_weight),
                    device=total.device,
                ).detach(),
                **overlap_diag,
                **diag,
            }
        )
        return out
