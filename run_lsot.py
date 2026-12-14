
from __future__ import absolute_import, division, print_function

import argparse
import ast
import json
import logging
import math
import os
import random
import sys
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import (
    DataLoader,
    Dataset,
    RandomSampler,
    SequentialSampler,
    WeightedRandomSampler,
)
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    T5EncoderModel,
    get_linear_schedule_with_warmup,
)
from transformers.utils import logging as hf_logging

from lsot_model import E2ECBI


logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Compact progress display
# -----------------------------------------------------------------------------
# Training/test shell scripts mirror stdout/stderr into log files with `tee`.
# A normal tqdm bar then loses its TTY semantics and every refresh may become a
# new log line.  To keep one dynamic line on the terminal while preserving clean
# epoch-level logs, progress bars write directly to /dev/tty when available.
# In non-interactive environments they are disabled rather than expanded into
# thousands of lines.
_PROGRESS_STREAM = None


def _get_progress_stream():
    global _PROGRESS_STREAM
    if _PROGRESS_STREAM is not None:
        return _PROGRESS_STREAM
    try:
        if os.path.exists('/dev/tty'):
            _PROGRESS_STREAM = open('/dev/tty', 'w', buffering=1)
            return _PROGRESS_STREAM
    except Exception:
        pass
    if getattr(sys.stderr, 'isatty', lambda: False)():
        _PROGRESS_STREAM = sys.stderr
        return _PROGRESS_STREAM
    return None


def compact_tqdm(iterable=None, **kwargs):
    stream = _get_progress_stream()
    kwargs.setdefault('dynamic_ncols', True)
    kwargs.setdefault('leave', False)
    kwargs.setdefault('mininterval', 1.0)
    kwargs.setdefault('maxinterval', 5.0)
    kwargs.setdefault('smoothing', 0.1)
    if stream is None:
        kwargs['disable'] = True
    else:
        kwargs['file'] = stream
    return tqdm(iterable, **kwargs)


@dataclass
class InputFeatures:
    input_ids: List[List[int]]
    statement_mask: List[int]
    labels: List[int]
    func_label: int
    num_statements: int


class DeepVulMatchCSV(Dataset):
    """
    Drop-in reader for the same processed_*.csv files used by the server-working
    code. Required:
      func_before
      statement_label
      function_label (optional; derived from statement labels if absent)
    """

    def __init__(
        self,
        tokenizer,
        args,
        file_path: str,
        shuffle: bool = False,
    ):
        df = pd.read_csv(file_path)
        if shuffle:
            df = df.sample(
                frac=1.0,
                random_state=args.seed,
            ).reset_index(drop=True)
        self.features = [
            self._convert(row, tokenizer, args)
            for _, row in compact_tqdm(
                df.iterrows(),
                total=len(df),
                desc=f"load:{os.path.basename(file_path)}",
            )
        ]

    @staticmethod
    def _parse_labels(
        value,
        max_num_statements: int,
    ) -> List[int]:
        if isinstance(value, str):
            try:
                labels = ast.literal_eval(value)
            except Exception:
                labels = [
                    int(x.strip())
                    for x in value.strip("[]").split(",")
                    if x.strip()
                ]
        else:
            labels = list(value)

        labels = [int(x) for x in labels]
        if len(labels) < max_num_statements:
            labels += [0] * (
                max_num_statements - len(labels)
            )
        return labels[:max_num_statements]

    @classmethod
    def _convert(cls, row, tokenizer, args):
        source = str(
            row["func_before"]
        ).split("\n")[:args.max_num_statements]

        labels = cls._parse_labels(
            row["statement_label"],
            args.max_num_statements,
        )

        num_statements = len(source)
        pad_line = [
            tokenizer.pad_token_id
        ] * args.max_tokens_per_statement

        input_ids = []
        for line in source:
            ids = tokenizer.encode(
                line,
                truncation=True,
                max_length=args.max_tokens_per_statement,
                padding="max_length",
                add_special_tokens=False,
            )
            input_ids.append(ids)

        while len(input_ids) < args.max_num_statements:
            input_ids.append(pad_line)

        statement_mask = (
            [1] * num_statements
            + [0] * (
                args.max_num_statements
                - num_statements
            )
        )

        if (
            "function_label" in row.index
            and not pd.isna(
                row["function_label"]
            )
        ):
            func_label = int(
                row["function_label"]
            )
        else:
            func_label = int(
                any(labels)
            )

        return InputFeatures(
            input_ids=input_ids,
            statement_mask=statement_mask,
            labels=labels,
            func_label=func_label,
            num_statements=num_statements,
        )

    def __len__(self):
        return len(self.features)

    def __getitem__(self, i):
        x = self.features[i]
        return (
            torch.tensor(
                x.input_ids,
                dtype=torch.long,
            ),
            torch.tensor(
                x.statement_mask,
                dtype=torch.long,
            ),
            torch.tensor(
                x.labels,
                dtype=torch.float,
            ),
            torch.tensor(
                x.func_label,
                dtype=torch.long,
            ),
            torch.tensor(
                x.num_statements,
                dtype=torch.long,
            ),
        )


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batch_to_device(batch, device):
    return [
        x.to(device)
        for x in batch
    ]


def compute_line_pos_weight(
    dataset: DeepVulMatchCSV,
    max_weight: float,
) -> float:
    pos = 0
    neg = 0
    for f in dataset.features:
        valid = f.labels[
            :f.num_statements
        ]
        pos += sum(valid)
        neg += (
            len(valid)
            - sum(valid)
        )
    raw = (
        neg / max(pos, 1)
    )
    return float(
        min(
            max_weight,
            max(1.0, raw),
        )
    )


def compute_func_pos_weight(
    dataset: DeepVulMatchCSV,
    max_weight: float,
) -> float:
    pos = sum(
        int(f.func_label == 1)
        for f in dataset.features
    )
    neg = len(dataset.features) - pos
    raw = (
        neg / max(pos, 1)
    )
    return float(
        min(
            max_weight,
            max(
                1.0,
                math.sqrt(raw),
            ),
        )
    )


def build_class_aware_sampler(
    dataset: DeepVulMatchCSV,
    power: float,
    max_pos_weight: float,
):
    labels = np.asarray(
        [
            int(f.func_label)
            for f in dataset.features
        ],
        dtype=np.int64,
    )
    pos = int(
        (labels == 1).sum()
    )
    neg = int(
        (labels == 0).sum()
    )

    if pos == 0 or neg == 0:
        return RandomSampler(dataset), 1.0

    ratio = (
        neg / max(pos, 1)
    )
    pos_weight = min(
        max_pos_weight,
        max(
            1.0,
            ratio ** power,
        ),
    )

    weights = np.where(
        labels == 1,
        pos_weight,
        1.0,
    ).astype(np.float64)

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(
            weights,
            dtype=torch.double,
        ),
        num_samples=len(dataset),
        replacement=True,
    )
    return sampler, float(pos_weight)


def best_f1_threshold(
    y_true,
    y_prob,
    default: float = 0.5,
) -> float:
    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    )
    y_prob = np.asarray(
        y_prob,
        dtype=np.float64,
    )
    if (
        y_true.size == 0
        or np.unique(y_true).size < 2
    ):
        return float(default)

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            y_prob,
        )
    )
    if thresholds.size == 0:
        return float(default)

    f1 = (
        2.0
        * precision[:-1]
        * recall[:-1]
        / np.maximum(
            precision[:-1]
            + recall[:-1],
            1e-12,
        )
    )
    return float(
        thresholds[
            int(np.nanargmax(f1))
        ]
    )


def cbi_ramp_weight(
    epoch_index: int,
    max_weight: float,
    ramp_epochs: int,
) -> float:
    """
    Single-stage training with gradual CBI activation.
    This is NOT a separate pretraining stage.
    """
    if ramp_epochs <= 0:
        return float(max_weight)
    progress = min(
        1.0,
        float(epoch_index + 1)
        / float(ramp_epochs),
    )
    return float(
        max_weight * progress
    )


def train(
    args,
    model,
    train_dataset,
    eval_dataset,
):
    if args.class_aware_sampling:
        train_sampler, sample_pos_weight = (
            build_class_aware_sampler(
                train_dataset,
                power=args.sampler_power,
                max_pos_weight=args.max_sampler_pos_weight,
            )
        )
        logger.info(
            "class-aware sampler positive weight=%.4f",
            sample_pos_weight,
        )
    else:
        train_sampler = RandomSampler(
            train_dataset
        )

    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=args.train_batch_size,
        num_workers=args.num_workers,
    )
    eval_loader = DataLoader(
        eval_dataset,
        sampler=SequentialSampler(
            eval_dataset
        ),
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
    )

    line_pw = compute_line_pos_weight(
        train_dataset,
        args.max_line_pos_weight,
    )
    func_pw = compute_func_pos_weight(
        train_dataset,
        args.max_func_pos_weight,
    )

    logger.info(
        "line positive weight=%.4f",
        line_pw,
    )
    logger.info(
        "function positive weight=%.4f",
        func_pw,
    )

    no_decay = [
        "bias",
        "LayerNorm.weight",
        "layer_norm.weight",
    ]
    groups = [
        {
            "params": [
                p
                for n, p
                in model.named_parameters()
                if not any(
                    nd in n
                    for nd in no_decay
                )
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p
                for n, p
                in model.named_parameters()
                if any(
                    nd in n
                    for nd in no_decay
                )
            ],
            "weight_decay": 0.0,
        },
    ]

    optimizer = torch.optim.AdamW(
        groups,
        lr=args.learning_rate,
        eps=args.adam_epsilon,
    )

    steps_per_epoch = max(
        1,
        math.ceil(
            len(train_loader)
            / args.gradient_accumulation_steps
        ),
    )
    total_steps = (
        args.epochs
        * steps_per_epoch
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(
            total_steps
            * args.warmup_ratio
        ),
        num_training_steps=total_steps,
    )

    best_line_f1 = -1.0
    best_epoch = -1
    history = []
    optimizer.zero_grad()

    for epoch in range(
        args.epochs
    ):
        current_cbi_weight = (
            cbi_ramp_weight(
                epoch,
                args.cbi_weight,
                args.cbi_ramp_epochs,
            )
        )
        current_overlap_weight = (
            cbi_ramp_weight(
                epoch,
                args.overlap_weight,
                args.overlap_ramp_epochs,
            )
        )

        model.train()
        running = 0.0
        bar = compact_tqdm(
            train_loader,
            desc=f"e2e-cbi-epoch-{epoch+1}",
        )

        for step, batch in enumerate(
            bar
        ):
            (
                input_ids,
                statement_mask,
                labels,
                func_labels,
                _,
            ) = batch_to_device(
                batch,
                args.device,
            )

            out = model(
                input_ids=input_ids,
                statement_mask=statement_mask,
                labels=labels,
                func_labels=func_labels,
                line_pos_weight=line_pw,
                func_pos_weight=func_pw,
                consistency_weight=args.consistency_weight,
                cbi_weight=current_cbi_weight,
                necessity_weight=args.necessity_weight,
                stability_weight=args.stability_weight,
                cbi_margin=args.cbi_margin,
                cbi_min_weight=args.cbi_min_weight,
                cbi_uncertainty_weight=args.cbi_uncertainty_weight,
                cbi_disagreement_weight=args.cbi_disagreement_weight,
                necessity_margin=args.necessity_margin,
                hard_similarity_weight=args.hard_similarity_weight,
                overlap_weight=current_overlap_weight,
                overlap_margin=args.overlap_margin,
                overlap_topk_pairs=args.overlap_topk_pairs,
                overlap_max_positive_lines=args.overlap_max_positive_lines,
                overlap_max_negative_lines=args.overlap_max_negative_lines,
            )

            loss = (
                out["loss"]
                / args.gradient_accumulation_steps
            )
            loss.backward()

            running += float(
                out["loss"].item()
            )

            if (
                (step + 1)
                % args.gradient_accumulation_steps
                == 0
            ):
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.max_grad_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            bar.set_postfix(
                loss=f"{running/(step+1):.4f}",
                cbi=f"{out['cbi_loss'].item():.3f}",
                gap=f"{out['evidence_gap'].item():.3f}",
                hos=f"{out['overlap_loss'].item():.3f}",
                refresh=False,
            )

        # IMPORTANT: validate EVERY epoch and compare against the best score
        # from ALL previous epochs.
        metrics = evaluate(
            args,
            model,
            eval_loader,
            prefix="val",
        )

        line_f1_for_selection = float(metrics["line_f1_raw"])

        record = {
            "epoch": epoch + 1,
            "func_f1": float(
                metrics["func_f1"]
            ),
            "line_f1_raw": float(
                metrics["line_f1_raw"]
            ),
            "line_f1_cond": float(
                metrics["line_f1_cond"]
            ),
            "joint_f1": float(
                metrics["func_f1"] + metrics["line_f1_raw"]
            ),
            "func_recall": float(
                metrics["func_recall"]
            ),
            "line_recall_raw": float(
                metrics["line_recall_raw"]
            ),
            "func_threshold": float(
                metrics["func_threshold_used"]
            ),
            "line_threshold": float(
                metrics["line_threshold_used"]
            ),
            "cbi_weight": float(
                current_cbi_weight
            ),
            "overlap_weight": float(
                current_overlap_weight
            ),
        }
        history.append(record)

        os.makedirs(
            args.output_dir,
            exist_ok=True,
        )
        history_path = os.path.join(
            args.output_dir,
            "validation_history.json",
        )
        with open(
            history_path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                history,
                f,
                indent=2,
            )

        logger.info(
            "Epoch %d/%d: func_f1=%.6f line_f1_raw=%.6f (checkpoint metric=line_f1_raw)",
            epoch + 1,
            args.epochs,
            metrics["func_f1"],
            metrics["line_f1_raw"],
        )

        if line_f1_for_selection > best_line_f1:
            best_line_f1 = line_f1_for_selection
            best_epoch = epoch + 1

            save_dir = os.path.join(
                args.output_dir,
                "checkpoint-best",
            )
            os.makedirs(
                save_dir,
                exist_ok=True,
            )

            checkpoint_path = os.path.join(
                save_dir,
                args.model_name,
            )
            torch.save(
                model.state_dict(),
                checkpoint_path,
            )

            threshold_path = os.path.join(
                save_dir,
                "thresholds.json",
            )
            with open(
                threshold_path,
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(
                    {
                        "best_epoch": int(
                            best_epoch
                        ),
                        "selection_metric": "line_f1_raw",
                        "best_line_f1_raw": float(
                            best_line_f1
                        ),
                        "func_f1": float(
                            metrics["func_f1"]
                        ),
                        "line_f1_raw": float(
                            metrics["line_f1_raw"]
                        ),
                        "func_threshold": float(
                            metrics["func_threshold_used"]
                        ),
                        "line_threshold": float(
                            metrics["line_threshold_used"]
                        ),
                    },
                    f,
                    indent=2,
                )

            logger.info(
                "NEW GLOBAL BEST across all evaluated epochs: "
                "epoch=%d line_f1_raw=%.6f checkpoint=%s",
                best_epoch,
                best_line_f1,
                checkpoint_path,
            )

    logger.info(
        "Training finished. Best epoch=%d, best line_f1_raw=%.6f",
        best_epoch,
        best_line_f1,
    )


@torch.no_grad()
def evaluate(
    args,
    model,
    loader,
    prefix: str = "test",
):
    model.eval()

    func_true = []
    func_prob_all = []
    func_features_all = []

    sample_line_true = []
    sample_line_prob = []
    top10_hits = []

    for batch in compact_tqdm(
        loader,
        desc=prefix,
    ):
        (
            input_ids,
            statement_mask,
            labels,
            func_labels,
            num_statements,
        ) = batch_to_device(
            batch,
            args.device,
        )

        out = model(
            input_ids=input_ids,
            statement_mask=statement_mask,
        )

        line_prob = out[
            "line_probs"
        ]
        func_prob = out[
            "func_probs"
        ][:, 1]

        func_features_all.append(
            out["func_features"]
            .detach()
            .cpu()
            .numpy()
        )

        for b in range(
            input_ids.size(0)
        ):
            n = int(
                num_statements[b].item()
            )
            y = (
                labels[b, :n]
                .long()
                .cpu()
                .numpy()
            )
            p = (
                line_prob[b, :n]
                .detach()
                .cpu()
                .numpy()
            )

            sample_line_true.append(y)
            sample_line_prob.append(p)
            func_true.append(
                int(
                    func_labels[b].item()
                )
            )
            func_prob_all.append(
                float(
                    func_prob[b].item()
                )
            )

            if (
                int(
                    func_labels[b].item()
                ) == 1
                and bool(
                    np.any(y == 1)
                )
            ):
                k = min(10, n)
                rank = torch.topk(
                    line_prob[b, :n],
                    k=k,
                ).indices.cpu().tolist()
                top10_hits.append(
                    int(
                        any(
                            int(y[j]) == 1
                            for j in rank
                        )
                    )
                )

    flat_line_true = np.concatenate(
        sample_line_true
    ).astype(np.int64)
    flat_line_prob = np.concatenate(
        sample_line_prob
    ).astype(np.float64)
    func_true_np = np.asarray(
        func_true,
        dtype=np.int64,
    )
    func_prob_np = np.asarray(
        func_prob_all,
        dtype=np.float64,
    )

    if (
        prefix == "val"
        and args.auto_tune_thresholds
    ):
        func_threshold = best_f1_threshold(
            func_true_np,
            func_prob_np,
            args.func_threshold,
        )
        line_threshold = best_f1_threshold(
            flat_line_true,
            flat_line_prob,
            args.line_threshold,
        )
    else:
        func_threshold = float(
            args.func_threshold
        )
        line_threshold = float(
            args.line_threshold
        )

        if args.threshold_file:
            with open(
                args.threshold_file,
                "r",
                encoding="utf-8",
            ) as f:
                saved = json.load(f)
            func_threshold = float(
                saved.get(
                    "func_threshold",
                    func_threshold,
                )
            )
            line_threshold = float(
                saved.get(
                    "line_threshold",
                    line_threshold,
                )
            )

    func_pred = (
        func_prob_np
        >= func_threshold
    ).astype(np.int64)

    line_pred_raw = (
        flat_line_prob
        >= line_threshold
    ).astype(np.int64)

    # DeepVulMatch-style conditional line prediction.
    line_pred_cond = []
    line_prob_cond = []
    offset = 0
    for i, probs in enumerate(
        sample_line_prob
    ):
        n = len(probs)
        raw = line_pred_raw[
            offset:offset+n
        ]

        if func_pred[i] == 1:
            line_pred_cond.extend(
                raw.tolist()
            )
            line_prob_cond.extend(
                probs.tolist()
            )
        else:
            line_pred_cond.extend(
                [0] * n
            )
            line_prob_cond.extend(
                [0.0] * n
            )
        offset += n

    line_pred_cond = np.asarray(
        line_pred_cond,
        dtype=np.int64,
    )
    line_prob_cond = np.asarray(
        line_prob_cond,
        dtype=np.float64,
    )

    def safe_auc(y, prob):
        if (
            len(y) == 0
            or np.unique(y).size < 2
        ):
            return float("nan")
        return float(
            roc_auc_score(
                y,
                prob,
            )
        )

    metrics = {
        "func_acc": float(
            accuracy_score(
                func_true_np,
                func_pred,
            )
        ),
        "func_precision": float(
            precision_score(
                func_true_np,
                func_pred,
                zero_division=0,
            )
        ),
        "func_recall": float(
            recall_score(
                func_true_np,
                func_pred,
                zero_division=0,
            )
        ),
        "func_f1": float(
            f1_score(
                func_true_np,
                func_pred,
                zero_division=0,
            )
        ),
        "func_mcc": float(
            matthews_corrcoef(
                func_true_np,
                func_pred,
            )
        ),
        "func_auc": safe_auc(
            func_true_np,
            func_prob_np,
        ),

        "line_precision_raw": float(
            precision_score(
                flat_line_true,
                line_pred_raw,
                zero_division=0,
            )
        ),
        "line_recall_raw": float(
            recall_score(
                flat_line_true,
                line_pred_raw,
                zero_division=0,
            )
        ),
        "line_f1_raw": float(
            f1_score(
                flat_line_true,
                line_pred_raw,
                zero_division=0,
            )
        ),
        "line_mcc_raw": float(
            matthews_corrcoef(
                flat_line_true,
                line_pred_raw,
            )
        ),
        "line_auc_raw": safe_auc(
            flat_line_true,
            flat_line_prob,
        ),

        "line_precision_cond": float(
            precision_score(
                flat_line_true,
                line_pred_cond,
                zero_division=0,
            )
        ),
        "line_recall_cond": float(
            recall_score(
                flat_line_true,
                line_pred_cond,
                zero_division=0,
            )
        ),
        "line_f1_cond": float(
            f1_score(
                flat_line_true,
                line_pred_cond,
                zero_division=0,
            )
        ),
        "line_mcc_cond": float(
            matthews_corrcoef(
                flat_line_true,
                line_pred_cond,
            )
        ),
        "line_auc_cond": safe_auc(
            flat_line_true,
            line_prob_cond,
        ),

        "top10_acc": (
            float(np.mean(top10_hits))
            if top10_hits
            else float("nan")
        ),
        "func_threshold_used": float(
            func_threshold
        ),
        "line_threshold_used": float(
            line_threshold
        ),
    }

    if args.tsne_npz_file:
        tsne_dir = os.path.dirname(
            args.tsne_npz_file
        )
        if tsne_dir:
            os.makedirs(
                tsne_dir,
                exist_ok=True,
            )
        features_np = np.concatenate(
            func_features_all,
            axis=0,
        )
        np.savez_compressed(
            args.tsne_npz_file,
            features=features_np.astype(
                np.float32
            ),
            labels=func_true_np,
            probabilities=func_prob_np.astype(
                np.float32
            ),
            predictions=func_pred,
            split=np.asarray(prefix),
        )

    logger.info(
        "***** %s results *****",
        prefix,
    )
    for k, v in metrics.items():
        logger.info(
            "%s = %.6f",
            k,
            v,
        )

    return metrics



def _balanced_subsample(features, labels, max_per_class, seed):
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.RandomState(seed)
    idx0 = np.where(labels == 0)[0]
    idx1 = np.where(labels == 1)[0]
    n = min(len(idx0), len(idx1), int(max_per_class))
    if n < 2:
        raise RuntimeError(
            "t-SNE needs at least two samples from each class; "
            f"got benign={len(idx0)}, vulnerable={len(idx1)}"
        )
    if len(idx0) > n:
        idx0 = rng.choice(idx0, size=n, replace=False)
    if len(idx1) > n:
        idx1 = rng.choice(idx1, size=n, replace=False)
    idx = np.concatenate([idx0, idx1])
    rng.shuffle(idx)
    return features[idx], labels[idx]


def _save_tsne_pdf(features, labels, output_pdf, title, seed, perplexity):
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if features.ndim != 2 or len(features) != len(labels):
        raise ValueError("Invalid t-SNE feature/label shapes")
    if len(features) < 4:
        raise RuntimeError("Too few samples for t-SNE")

    effective_perplexity = min(float(perplexity), float(len(features) - 1))
    effective_perplexity = max(2.0, effective_perplexity)
    tsne = TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        random_state=int(seed),
        init="pca",
        learning_rate=200.0,
    )
    coords = tsne.fit_transform(features)

    out_dir = os.path.dirname(output_pdf)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    class_names = {0: "Non-vulnerable", 1: "Vulnerable"}
    for cls in [0, 1]:
        sel = labels == cls
        ax.scatter(
            coords[sel, 0],
            coords[sel, 1],
            s=10,
            alpha=0.65,
            label=class_names[cls],
        )
    ax.set_title(title)
    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved t-SNE PDF: %s", output_pdf)


@torch.no_grad()
def export_training_tsne(args, model, train_dataset):
    """
    Export two t-SNE plots from the TRAINING SET using the best checkpoint:
      - fun_tsne.pdf: function-level classifier features
      - line_tsne.pdf: normalized large-margin line metric features

    The loader scans the training set, but keeps only a bounded number of
    examples per class in CPU memory.  Because the training dataset is already
    deterministically shuffled with args.seed, this gives a reproducible
    training-set subset without storing every source line representation.
    """
    model.eval()
    loader = DataLoader(
        train_dataset,
        sampler=SequentialSampler(train_dataset),
        batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
    )

    func_by_class = {0: [], 1: []}
    line_by_class = {0: [], 1: []}
    func_count = {0: 0, 1: 0}
    line_count = {0: 0, 1: 0}

    max_f = int(args.tsne_max_functions_per_class)
    max_l = int(args.tsne_max_lines_per_class)

    for batch in compact_tqdm(loader, desc="train-tsne-features"):
        input_ids, statement_mask, labels, func_y, _ = batch_to_device(
            batch, args.device
        )
        out = model(
            input_ids=input_ids,
            statement_mask=statement_mask,
        )

        ffeat = out["func_features"].detach().cpu()
        fy = func_y.detach().cpu().long()
        for cls in (0, 1):
            remaining = max_f - func_count[cls]
            if remaining <= 0:
                continue
            idx = torch.where(fy == cls)[0][:remaining]
            if idx.numel() > 0:
                func_by_class[cls].append(ffeat[idx].numpy())
                func_count[cls] += int(idx.numel())

        metric = out["line_metric_features"].detach().cpu()
        valid = statement_mask.detach().cpu().bool()
        ly = labels.detach().cpu().long()
        for cls in (0, 1):
            remaining = max_l - line_count[cls]
            if remaining <= 0:
                continue
            idx = torch.where(valid & (ly == cls))
            if idx[0].numel() > 0:
                take = min(remaining, int(idx[0].numel()))
                bi = idx[0][:take]
                li = idx[1][:take]
                line_by_class[cls].append(metric[bi, li].numpy())
                line_count[cls] += take

        if (
            func_count[0] >= max_f
            and func_count[1] >= max_f
            and line_count[0] >= max_l
            and line_count[1] >= max_l
        ):
            break

    def join_class(buf, dim):
        if not buf:
            return np.empty((0, dim), dtype=np.float32)
        return np.concatenate(buf, axis=0).astype(np.float32, copy=False)

    func_dim = int(model.func_head.dense.out_features)
    line_dim = int(model.hidden_dim)
    f0 = join_class(func_by_class[0], func_dim)
    f1 = join_class(func_by_class[1], func_dim)
    l0 = join_class(line_by_class[0], line_dim)
    l1 = join_class(line_by_class[1], line_dim)

    # Balance the final visualization to prevent the majority class from
    # visually dominating the embedding.
    nf = min(len(f0), len(f1))
    nl = min(len(l0), len(l1))
    if nf < 2:
        raise RuntimeError(
            f"Not enough function samples for t-SNE: benign={len(f0)}, vulnerable={len(f1)}"
        )
    if nl < 2:
        raise RuntimeError(
            f"Not enough line samples for t-SNE: benign={len(l0)}, vulnerable={len(l1)}"
        )

    func_features = np.concatenate([f0[:nf], f1[:nf]], axis=0)
    func_labels = np.concatenate([
        np.zeros(nf, dtype=np.int64),
        np.ones(nf, dtype=np.int64),
    ])
    line_features = np.concatenate([l0[:nl], l1[:nl]], axis=0)
    line_labels = np.concatenate([
        np.zeros(nl, dtype=np.int64),
        np.ones(nl, dtype=np.int64),
    ])

    # Deterministic shuffle before t-SNE.
    rng = np.random.RandomState(args.seed)
    fi = rng.permutation(len(func_labels))
    li = rng.permutation(len(line_labels))
    func_features, func_labels = func_features[fi], func_labels[fi]
    line_features, line_labels = line_features[li], line_labels[li]

    _save_tsne_pdf(
        func_features,
        func_labels,
        args.fun_tsne_pdf,
        "Training-set Function Representations",
        args.seed,
        args.tsne_perplexity,
    )
    _save_tsne_pdf(
        line_features,
        line_labels,
        args.line_tsne_pdf,
        "Training-set Line Representations",
        args.seed,
        args.tsne_perplexity,
    )


def build_model(args):
    local_pretrained_path = (
        "../Salesforce/codet5-base"
    )

    # Suppress the expected unused decoder.* warning while loading
    # encoder-only CodeT5 from a full T5 checkpoint.
    old_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            local_pretrained_path,
            local_files_only=True,
        )
        t5 = T5EncoderModel.from_pretrained(
            local_pretrained_path,
            local_files_only=True,
        )
    finally:
        hf_logging.set_verbosity(
            old_verbosity
        )

    model = E2ECBI(
        t5=t5,
        hidden_dim=t5.config.d_model,
        dropout=args.dropout,
        func_conv_dim=args.func_conv_dim,
        func_conv_kernel=args.func_conv_kernel,
        line_scale=args.line_scale,
        line_margin=args.line_margin,
    )
    return tokenizer, model


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--train_data_file",
        type=str,
    )
    p.add_argument(
        "--eval_data_file",
        type=str,
    )
    p.add_argument(
        "--test_data_file",
        type=str,
    )

    p.add_argument(
        "--output_dir",
        type=str,
        default="./saved_models_e2e_cbi",
    )
    p.add_argument(
        "--model_name",
        type=str,
        default="e2e_cbi.bin",
    )
    p.add_argument(
        "--do_train",
        action="store_true",
    )
    p.add_argument(
        "--do_test",
        action="store_true",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default="",
    )

    p.add_argument(
        "--max_num_statements",
        type=int,
        default=155,
    )
    p.add_argument(
        "--max_tokens_per_statement",
        type=int,
        default=20,
    )

    p.add_argument(
        "--epochs",
        type=int,
        default=20,
    )
    p.add_argument(
        "--train_batch_size",
        type=int,
        default=32,
    )
    p.add_argument(
        "--eval_batch_size",
        type=int,
        default=32,
    )
    p.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
    )
    p.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
    )
    p.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
    )
    p.add_argument(
        "--adam_epsilon",
        type=float,
        default=1e-8,
    )
    p.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
    )
    p.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.1,
    )
    p.add_argument(
        "--dropout",
        type=float,
        default=0.1,
    )

    # Conv version uses these; GRU version safely ignores them.
    p.add_argument(
        "--func_conv_dim",
        type=int,
        default=300,
    )
    p.add_argument(
        "--func_conv_kernel",
        type=int,
        default=3,
    )

    p.add_argument(
        "--line_scale",
        type=float,
        default=16.0,
        help="Scale s of the large-margin cosine line classifier.",
    )
    p.add_argument(
        "--line_margin",
        type=float,
        default=0.20,
        help="Additive cosine margin m for line-level class separation.",
    )

    p.add_argument(
        "--max_line_pos_weight",
        type=float,
        default=30.0,
    )
    p.add_argument(
        "--max_func_pos_weight",
        type=float,
        default=10.0,
    )

    p.add_argument(
        "--class_aware_sampling",
        action="store_true",
    )
    p.add_argument(
        "--sampler_power",
        type=float,
        default=0.25,
    )
    p.add_argument(
        "--max_sampler_pos_weight",
        type=float,
        default=4.0,
    )

    p.add_argument(
        "--consistency_weight",
        type=float,
        default=0.10,
    )
    p.add_argument(
        "--cbi_weight",
        type=float,
        default=0.20,
    )
    p.add_argument(
        "--necessity_weight",
        type=float,
        default=0.05,
    )
    p.add_argument(
        "--stability_weight",
        type=float,
        default=0.10,
    )
    p.add_argument(
        "--cbi_ramp_epochs",
        type=int,
        default=3,
    )
    p.add_argument(
        "--cbi_margin",
        type=float,
        default=0.50,
    )
    p.add_argument(
        "--necessity_margin",
        type=float,
        default=0.25,
    )
    p.add_argument(
        "--cbi_min_weight",
        type=float,
        default=0.10,
    )
    p.add_argument(
        "--cbi_uncertainty_weight",
        type=float,
        default=0.50,
    )
    p.add_argument(
        "--cbi_disagreement_weight",
        type=float,
        default=0.50,
    )
    p.add_argument(
        "--hard_similarity_weight",
        type=float,
        default=0.50,
    )

    # Training-only Hard-Overlap Separation (HOS).
    p.add_argument(
        "--overlap_weight",
        type=float,
        default=0.05,
        help="Maximum weight of cross-class hard-overlap separation loss.",
    )
    p.add_argument(
        "--overlap_ramp_epochs",
        type=int,
        default=5,
        help="Ramp HOS weight from a small value to overlap_weight from scratch.",
    )
    p.add_argument(
        "--overlap_margin",
        type=float,
        default=0.30,
        help="Maximum allowed cosine similarity for selected opposite-label line pairs.",
    )
    p.add_argument(
        "--overlap_topk_pairs",
        type=int,
        default=256,
    )
    p.add_argument(
        "--overlap_max_positive_lines",
        type=int,
        default=64,
    )
    p.add_argument(
        "--overlap_max_negative_lines",
        type=int,
        default=256,
    )

    p.add_argument(
        "--auto_tune_thresholds",
        action="store_true",
    )
    p.add_argument(
        "--threshold_file",
        type=str,
        default="",
    )
    p.add_argument(
        "--line_threshold",
        type=float,
        default=0.5,
    )
    p.add_argument(
        "--func_threshold",
        type=float,
        default=0.5,
    )

    p.add_argument(
        "--seed",
        type=int,
        default=123456,
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=0,
    )
    p.add_argument(
        "--device",
        type=str,
        default="",
    )
    p.add_argument(
        "--tsne_npz_file",
        type=str,
        default="",
    )

    p.add_argument(
        "--export_train_tsne",
        action="store_true",
        help="After training, load the best line-F1 checkpoint and export train-set t-SNE PDFs.",
    )
    p.add_argument(
        "--fun_tsne_pdf",
        type=str,
        default="fun_tsne.pdf",
    )
    p.add_argument(
        "--line_tsne_pdf",
        type=str,
        default="line_tsne.pdf",
    )
    p.add_argument(
        "--tsne_max_functions_per_class",
        type=int,
        default=3000,
    )
    p.add_argument(
        "--tsne_max_lines_per_class",
        type=int,
        default=5000,
    )
    p.add_argument(
        "--tsne_perplexity",
        type=float,
        default=30.0,
    )

    args = p.parse_args()

    logging.basicConfig(
        format=(
            "%(asctime)s - %(levelname)s - "
            "%(name)s - %(message)s"
        ),
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    set_seed(args.seed)

    args.device = torch.device(
        args.device
        if args.device
        else (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    )

    logger.info(
        "device=%s",
        args.device,
    )
    if args.do_train and not args.checkpoint:
        logger.info(
            "Training starts from scratch (no E2E_V2 best checkpoint is loaded)."
        )

    tokenizer, model = build_model(
        args
    )
    model.to(args.device)

    if args.checkpoint:
        state = torch.load(
            args.checkpoint,
            map_location=args.device,
        )
        model.load_state_dict(
            state,
            strict=True,
        )
        logger.info(
            "Loaded checkpoint %s",
            args.checkpoint,
        )

    if args.do_train:
        if (
            not args.train_data_file
            or not args.eval_data_file
        ):
            raise ValueError(
                "--train_data_file and --eval_data_file are required."
            )

        train_ds = DeepVulMatchCSV(
            tokenizer,
            args,
            args.train_data_file,
            shuffle=True,
        )
        eval_ds = DeepVulMatchCSV(
            tokenizer,
            args,
            args.eval_data_file,
            shuffle=False,
        )
        train(
            args,
            model,
            train_ds,
            eval_ds,
        )

        if args.export_train_tsne:
            best_checkpoint = os.path.join(
                args.output_dir,
                "checkpoint-best",
                args.model_name,
            )
            if not os.path.isfile(best_checkpoint):
                raise FileNotFoundError(
                    f"Best checkpoint not found: {best_checkpoint}"
                )
            best_state = torch.load(
                best_checkpoint,
                map_location=args.device,
            )
            model.load_state_dict(best_state, strict=True)
            logger.info(
                "Loaded best line-F1 checkpoint for training-set t-SNE: %s",
                best_checkpoint,
            )
            export_training_tsne(
                args,
                model,
                train_ds,
            )

    if args.do_test:
        if not args.test_data_file:
            raise ValueError(
                "--test_data_file is required."
            )

        test_ds = DeepVulMatchCSV(
            tokenizer,
            args,
            args.test_data_file,
            shuffle=False,
        )
        loader = DataLoader(
            test_ds,
            sampler=SequentialSampler(
                test_ds
            ),
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
        )
        evaluate(
            args,
            model,
            loader,
            prefix="test",
        )


if __name__ == "__main__":
    main()
