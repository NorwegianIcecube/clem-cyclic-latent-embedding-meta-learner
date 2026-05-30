"""
CLEM — training script for the Cyclic Latent Embedding Meta-learner.

Implements the architecture and training procedure described in
Chapter 3 of the thesis:
    - The four components: encoder, decoder, classifier, Learning block,
      tied together by a single latent embedding vector z (Chapter 2 §2.9).
    - The dual-stream per-step model (§3.2): one stream feeds the
      classifier, the other (with random masking) feeds the decoder.
    - The cyclic training loop (§3.3): zero-shot baseline, then the
      support-sequence loop, then the final inference with both streams.
    - The composite loss (§3.4): image reconstruction + latent-embedding
      reconstruction + clipped learning-improvement term, weighted 1:1:5.
    - The disjoint-classes evaluation protocol (§3.5.1).
    - The anomaly-detection + secondary-test-set protocol (§3.7).

The script sweeps a hyperparameter grid over latent dimension hd, total
class count nc, and sequence multiplier sm, with 20 independent runs per
configuration, and writes per-run accuracies and per-condition summaries
to CSV.
"""

import os
import csv
import math
import random
import sys
import json
import numpy as np
from collections import Counter
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets
from torchvision.utils import save_image

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


# ============================================================
# UTILITY
# ============================================================

def format_time(seconds):
    """Format a duration in seconds as a human-readable string (e.g. '2d 14h 32m 10s')."""
    days = int(seconds // 86400)
    hours = int((seconds % 86400) // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if days > 0:
        return f"{days}d {hours:02d}h {minutes:02d}m {secs:02d}s"
    elif hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    elif minutes > 0:
        return f"{minutes}m {secs:02d}s"
    else:
        return f"{secs}s"


# ============================================================
# MODEL DEFINITION
# ============================================================

class CLEM(nn.Module):
    """
    CLEM — Cyclic Latent Embedding Meta-learner.

    The four components defined in Chapter 3:
        - encoder (ViT-style stack)              §3.2.4
        - decoder (lightweight ViT stack)        §3.2.6
        - classifier head (small MLP)            §3.2.5
        - learning_block (small MLP)             §3.2.7

    They are tied together by a single latent embedding z in R^d that is
    updated once per support-sequence step. At training time the encoder
    is run in two streams (one unmasked for the classifier, one masked
    for the decoder); at inference time only the unmasked stream runs.
    """

    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=128, num_classes=10,
                 decoder_embed_dim=64, depth=6, num_heads=4, decoder_depth=2,
                 decoder_num_heads=4, mask_ratio=0.50):
        """
        Args:
            embed_dim:         latent dimension d.
            num_classes:       size of the classifier output (number of training classes
                               for the current configuration). Test-class evaluation uses
                               only the first |test classes| columns of the output.
            decoder_embed_dim: smaller width of the decoder stack (§3.2.6).
            depth:             number of Transformer blocks in the encoder stack (§3.2.4).
            decoder_depth:     number of Transformer blocks in the decoder stack (§3.2.6).
            mask_ratio:        fraction of patch tokens dropped on the masked stream.
                               Set to 0.50 in all experiments; see §3.2.3 for the
                               departure from MAE's standard 0.75.
        """
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.mask_ratio = mask_ratio
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_dim = in_channels * patch_size * patch_size

        # --- Patch and latent-embedding token machinery (§3.2.1, §3.2.2) -----
        self.patch_embed = nn.Linear(self.patch_dim, embed_dim)
        # z_proj: linear projection of the prior latent embedding before it
        # enters the encoder as a designated token (§3.2.2).
        self.z_proj = nn.Linear(embed_dim, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.z_pos_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))

        # --- Encoder stack: depth blocks, num_heads heads (§3.2.4) ----------
        enc_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads,
                                               dim_feedforward=embed_dim * 4,
                                               batch_first=True, norm_first=True, dropout=0.1)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.enc_norm = nn.LayerNorm(embed_dim)

        # --- Decoder stack: lighter than the encoder (§3.2.6) ---------------
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 2, decoder_embed_dim))
        dec_layer = nn.TransformerEncoderLayer(d_model=decoder_embed_dim, nhead=decoder_num_heads,
                                               batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=decoder_depth)
        self.dec_norm = nn.LayerNorm(decoder_embed_dim)

        # --- Decoder prediction heads (§3.2.6) ------------------------------
        # Two heads: one reconstructs the input pixel patches, the other
        # reconstructs the latent embedding (§3.4 L_img and L_z).
        self.image_pred_head = nn.Linear(decoder_embed_dim, self.patch_dim)
        self.z_pred_head = nn.Linear(decoder_embed_dim, embed_dim)

        # --- Classifier head (§3.2.5) ---------------------------------------
        self.classifier_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(), nn.Dropout(0.1),
            nn.Linear(embed_dim, num_classes)
        )

        # --- Learning block (§3.2.7) ----------------------------------------
        # MLP that consumes [Z[0], softmax(logits), one_hot(label)] and
        # produces the next latent embedding z_{t+1}. Weights are shared
        # across all support-sequence steps; the BPTT argument of §2.4.2
        # applies.
        self.learning_block = nn.Sequential(
            nn.LayerNorm(embed_dim + num_classes * 2),
            nn.Linear(embed_dim + num_classes * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim)
        )
        self._init_weights()

    def _init_weights(self):
        """Xavier-uniform initialization for all tensors with dim > 1 (§3.6.1)."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def patchify(self, img):
        """
        Split an image of shape (B, C, H, W) into a sequence of flattened
        patches of shape (B, num_patches, patch_dim).
        """
        p = self.patch_size
        h = w = img.shape[2] // p
        x = img.reshape(shape=(img.shape[0], self.in_channels, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        return x.reshape(img.shape[0], h * w, p ** 2 * self.in_channels)

    def random_masking(self, x, mask_ratio):
        """
        Drop a random fraction of patch tokens (§3.2.3).

        Returns the surviving tokens, a binary mask indicating which positions
        were dropped (1 = dropped), and the index map needed by the decoder to
        reinsert mask tokens at the dropped positions later.
        """
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))
        noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore

    def forward_encoder(self, x, z, mask_ratio):
        """
        Run the encoder on patch embeddings plus the latent-embedding token.

        Builds the token sequence U_0 of Equation 3.1: [CLS, z-token, patches],
        applies random masking when mask_ratio > 0 (masked stream), and runs
        the Transformer stack. Returns the encoder's output token sequence
        plus the bookkeeping needed to reinsert mask tokens in the decoder.

        Args:
            x:          patch embeddings with positional info added,
                        shape (B, num_patches, embed_dim).
            z:          prior latent embedding (B, embed_dim).
            mask_ratio: 0.0 for the classification stream, 0.5 for the
                        reconstruction stream.

        Returns:
            tokens:      encoder output sequence,
                         shape (B, 2 + num_kept_patches, embed_dim).
                         Position 0 is [CLS]; position 1 is the latent-
                         embedding token; positions 2: are patches.
            mask:        per-patch binary mask (1 = dropped).
            ids_restore: index map for the decoder to reinsert mask tokens.
        """
        if mask_ratio > 0:
            x_masked, mask, ids_restore = self.random_masking(x, mask_ratio)
        else:
            x_masked, mask = x, torch.zeros(x.shape[0], x.shape[1], device=x.device)
            ids_restore = torch.argsort(
                torch.arange(x.shape[1], device=x.device).unsqueeze(0).repeat(x.shape[0], 1),
                dim=1)

        z_token = self.z_proj(z).unsqueeze(1) + self.z_pos_embed
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x_concat = torch.cat((cls_token, z_token, x_masked), dim=1)
        return self.enc_norm(self.encoder(x_concat)), mask, ids_restore

    def forward_decoder(self, tokens_masked, ids_restore):
        """
        Reconstruct image patches and the latent embedding from the masked-
        stream encoder output (§3.2.6, §3.4).

        Returns the predicted latent embedding (from the z-token position)
        and the predicted pixel patches (from the patch positions, with
        mask tokens reinserted at dropped positions).
        """
        tokens_dec = self.decoder_embed(tokens_masked)
        img_tokens_dec = tokens_dec[:, 2:]  # patch positions only
        # Reinsert mask tokens at dropped positions to restore the original
        # spatial layout before running the decoder stack.
        mask_tokens = self.mask_token.repeat(
            tokens_masked.shape[0],
            self.num_patches - img_tokens_dec.shape[1],
            1)
        x_full = torch.gather(
            torch.cat([img_tokens_dec, mask_tokens], dim=1),
            dim=1,
            index=ids_restore.unsqueeze(-1).repeat(1, 1, tokens_dec.shape[2]))

        x_dec = self.dec_norm(self.decoder(
            torch.cat([tokens_dec[:, 0:1], tokens_dec[:, 1:2], x_full], dim=1)
            + self.decoder_pos_embed))

        pred_z = self.z_pred_head(x_dec[:, 1, :])
        pred_img = self.image_pred_head(x_dec[:, 2:, :])
        return pred_z, pred_img

    def forward_classifier(self, tokens_full):
        """
        Classifier head reads a 50/50 mixture of the [CLS] token output and a
        mean-pool of the patch token outputs (§3.2.5, Equation 3.2).

        The latent-embedding token at position 1 is deliberately excluded
        from the readout, so all information from the prior latent reaches
        the classifier only indirectly, through the encoder's transformation
        of the patch and [CLS] tokens.
        """
        readout = (tokens_full[:, 2:, :].mean(dim=1) + tokens_full[:, 0, :]) / 2
        return self.classifier_head(readout)

    def forward(self, img_seqs, z, labels=None, inference=False):
        """
        Run the three-step cyclic training loop of §3.3.

        Step 1: classify the test image with z = 0 -> no-learn loss.
        Step 2: re-initialize z = 0 and consume the support sequence one
                image at a time, updating z through the Learning block at
                every step. No loss is computed in this phase; the unrolled
                forward passes exist only to build the BPTT graph.
        Step 3: classify the test image again with the post-sequence z;
                also run the masked stream through the decoder to produce
                image and latent reconstructions.

        Args:
            img_seqs: shape (B, T, C, H, W). The last image (index T-1) is
                      the test image (§3.3 Step 1 + Step 3); the rest form
                      the support sequence (§3.3 Step 2).
            z:        initial latent embedding, shape (B, embed_dim).
                      Always zero in current usage; the model itself
                      re-zeroes it before the support loop.
            labels:   class labels for every position in img_seqs, including
                      the test image at position T-1.
            inference: if True, return logits and reconstructions without
                       computing losses (used at evaluation time).

        Returns:
            inference=True : (nl_logits, wl_logits, pred_img, pred_z, mask, z)
            inference=False: (total_loss, L_img, L_z, L_cls, L_nl, L_imp)
        """
        # --- Step 1: zero-shot baseline ------------------------------------
        # Classify the test image with z = 0 to get the no-learn loss that
        # becomes the denominator of the clipped improvement ratio (§3.4).
        test_img = img_seqs[:, -1, :, :, :]
        learning_imgs = img_seqs[:, :-1, :, :, :]
        test_patches = self.patchify(test_img)
        test_x_embed = self.patch_embed(test_patches) + self.pos_embed
        tokens_full, _, _ = self.forward_encoder(test_x_embed, z, mask_ratio=0.0)
        class_logits = self.forward_classifier(tokens_full)
        nl_logits = class_logits.detach()
        no_learn_loss = F.cross_entropy(class_logits, labels[:, -1])

        # --- Step 2: support-sequence loop ---------------------------------
        # No loss is computed here; the forward passes exist only to build
        # the unrolled computation graph that BPTT will walk through.
        for i in range(learning_imgs.shape[1]):
            img = learning_imgs[:, i, :, :, :]
            patches = self.patchify(img)
            x_embed = self.patch_embed(patches) + self.pos_embed
            tokens_full, _, _ = self.forward_encoder(x_embed, z, mask_ratio=0.0)
            class_logits = self.forward_classifier(tokens_full)
            # Learning-block input [Z[0]; softmax(logits); one_hot(label)],
            # Equation 3.5 in §3.2.7. The block sees the encoder's response
            # to z at the [CLS] position, the classifier's current confidence,
            # and the true label.
            learning_block_input = torch.cat([
                tokens_full[:, 0, :],
                F.softmax(class_logits, dim=-1),
                F.one_hot(labels[:, i], num_classes=class_logits.shape[1]).float()
            ], dim=-1)
            z = self.learning_block(learning_block_input)

        # --- Step 3: final inference + dual stream -------------------------
        # The masked stream produces reconstructions for L_img and L_z;
        # the unmasked stream produces the learn-loss classifier logits.
        tokens_masked, mask, ids_restore = self.forward_encoder(test_x_embed, z, self.mask_ratio)
        pred_z, pred_img = self.forward_decoder(tokens_masked, ids_restore)
        tokens_full, _, _ = self.forward_encoder(test_x_embed, z, mask_ratio=0.0)
        class_logits = self.forward_classifier(tokens_full)

        if inference:
            return nl_logits, class_logits, pred_img, pred_z, mask, z

        # --- Composite loss (§3.4) -----------------------------------------
        # Image reconstruction: MSE on masked patches only (Equation 3.7),
        # following MAE's masked-only convention to prevent trivial copy-
        # through learning.
        loss_img = (pred_img - test_patches) ** 2
        loss_img = (loss_img.mean(dim=-1) * mask).sum() / mask.sum()

        # Latent reconstruction: MSE on the z-token output (Equation 3.8).
        loss_z = F.mse_loss(pred_z, z)

        # Learn-loss numerator: cross-entropy of the post-sequence classifier
        # prediction on the test image (Equation 3.9).
        loss_cls = F.cross_entropy(class_logits, labels[:, -1])

        # Clipped improvement loss (Equation 3.10).
        # The upper bound at log(K) prevents the optimizer from gaming the
        # ratio by inflating no_learn_loss above the random-guess level
        # (i.e. learning to perform *worse* than chance with z = 0 so that
        # the post-sequence prediction looks better by comparison).
        # The lower floor at 1e-4 prevents division-by-zero pathology.
        clipped_no_learn_loss = torch.clamp(
            no_learn_loss, min=1e-4, max=math.log(class_logits.shape[1] + 1e-5))
        learn_loss = loss_cls / clipped_no_learn_loss

        # Total loss with the heuristic 5x scaling on learn_loss. The value 5
        # puts learn_loss on a similar order of magnitude to the two
        # reconstruction terms during early training; it was not tuned
        # exhaustively (§3.4, total-loss paragraph).
        total_loss = loss_img + loss_z + learn_loss * 5
        return total_loss, loss_img, loss_z, loss_cls, no_learn_loss, learn_loss


# ============================================================
# DATA HELPERS & ANOMALY LOGGING
# ============================================================

def log_anomaly(anomaly_types_str, hd, nc, sm, run, test_data_full, test_targets_full,
                test_classes, train_classes, debug_stats, rank):
    """
    Persist an anomaly's debug info (the run's accuracies, prediction
    distribution, class mappings, optional secondary-test results) to a
    JSON file plus a handful of sample images per class.

    No-op on ranks other than 0 (only rank 0 writes to disk).
    """
    if rank != 0:
        return

    safe_anomaly_name = anomaly_types_str.replace(" ", "").replace("+", "_")
    anomaly_dir = f"runs/anomalies/run_{run}_{safe_anomaly_name}_hd{hd}_nc{nc}_sm{sm}"
    os.makedirs(anomaly_dir, exist_ok=True)

    with open(os.path.join(anomaly_dir, "debug_info.json"), "w") as f:
        json.dump({"anomaly_type": anomaly_types_str, "stats": debug_stats}, f, indent=4)

    classes_to_log = train_classes + test_classes
    if "secondary_test" in debug_stats:
        classes_to_log += debug_stats["secondary_test"]["classes"]

    for cls in classes_to_log:
        idx = (test_targets_full == cls).nonzero(as_tuple=True)[0]
        if len(idx) > 0:
            imgs = test_data_full[idx[:4]].cpu()
            save_image(imgs, f"{anomaly_dir}/class_{cls}.png", nrow=2)


def prepare_data_on_gpu(dataset, device):
    """
    Convert a torchvision dataset to (data, targets) float32 tensors in
    [0, 1], pre-loaded on the given device. Pre-loading avoids paying
    per-batch host->device transfer cost during training.
    """
    if isinstance(dataset.data, np.ndarray):
        data = torch.as_tensor(dataset.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    else:
        data = torch.as_tensor(dataset.data, dtype=torch.float32)
        if data.dim() == 3:
            data = data.unsqueeze(1)
        data = data / 255.0
    targets = torch.as_tensor(dataset.targets, dtype=torch.long)
    return data.to(device), targets.to(device)


def filter_and_relabel(data, targets, keep_classes):
    """
    Select only the images whose target is in keep_classes, and remap those
    targets to contiguous integers [0, len(keep_classes)). Required by the
    disjoint-classes evaluation protocol (§3.5.1), where train and test
    class sets are different and each gets its own contiguous label space.
    """
    keep_classes_tensor = torch.tensor(keep_classes, device=targets.device)
    mask = torch.isin(targets, keep_classes_tensor)
    filtered_data = data[mask]
    filtered_targets = targets[mask]
    mapping = torch.zeros(256, dtype=torch.long, device=targets.device)
    for new_cls, old_cls in enumerate(sorted(keep_classes)):
        mapping[old_cls] = new_cls
    return filtered_data, mapping[filtered_targets]


# ============================================================
# DISTRIBUTED TRAINING LOGIC
# ============================================================

def train_dual_stream(train_data_full, train_targets_full, test_data_full, test_targets_full,
                      device, hd, nc, sm, rank, world_size, run_idx):
    """
    Train one CLEM instance with the given (hd, nc, sm) hyperparameters
    and evaluate it on the disjoint test-class pool. Returns the final
    no-learn and with-learn accuracies, the class assignments, a debug-
    stats dict, and a list of flagged anomaly types (if any).

    Implements:
        - The disjoint train/test class split (§3.5.1).
        - The hyperparameter assignment d=hd, T=sm*nc (§3.6.2).
        - 5-epoch AdamW training with weight decay 0.05 (§3.6.1).
        - The NaN-loss failsafe that aborts the run cleanly if any
          replica hits a non-finite loss (§3.6.3).
        - The 4-sigma binomial anomaly thresholds (§3.7).
        - The secondary-test-set protocol (§3.7).

    Returns:
        (nl_acc, wl_acc, train_classes, test_classes, debug_stats,
         anomaly_types). If a NaN loss is encountered, nl_acc and wl_acc
        are both None and anomaly_types is ["NaN Loss"].
    """
    BATCH_SIZE = 24
    EPOCHS = 5
    LR = 1e-3

    # Deterministic class shuffle keyed on the run index ensures every
    # replica agrees on which classes are train vs. test within a run,
    # but different runs see different splits.
    random.seed(42 + run_idx)
    all_classes = list(range(100))
    random.shuffle(all_classes)

    selected_classes = all_classes[:nc]
    num_train_classes = nc // 2
    num_test_classes = nc - num_train_classes
    train_classes = selected_classes[:num_train_classes]
    test_classes = selected_classes[num_train_classes:]

    SEQ_LEN = sm * nc
    # Classifier is built with max(|train|, |test|) output columns; only
    # the first |test classes| columns are used at evaluation (§3.5.3).
    model_num_classes = max(num_train_classes, num_test_classes)

    train_data, train_targets = filter_and_relabel(train_data_full, train_targets_full, train_classes)
    test_data, test_targets = filter_and_relabel(test_data_full, test_targets_full, test_classes)

    num_train_batches = math.ceil(len(train_data) / (BATCH_SIZE * world_size))
    num_test_batches = math.ceil(len(test_data) / (BATCH_SIZE * world_size))

    model = CLEM(img_size=32, patch_size=4, in_channels=3,
                 embed_dim=hd, num_classes=model_num_classes).to(device)

    model = DDP(model, device_ids=[0])
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)

    # --- Training loop -----------------------------------------------------
    for epoch in range(EPOCHS):
        model.train()
        # Per-rank seed offset so each replica samples a different sub-stream
        # of the training pool while sharing the global epoch index.
        torch.manual_seed(100 + epoch + rank)
        for batch_idx in range(num_train_batches):
            indices = torch.randint(0, len(train_data), (BATCH_SIZE, SEQ_LEN), device=device)
            seq_imgs, labels = train_data[indices], train_targets[indices]
            z = torch.zeros(seq_imgs.size(0), hd, device=device)

            optimizer.zero_grad()
            loss, _, _, _, _, _ = model(seq_imgs, z, labels)

            # NaN-loss failsafe (§3.6.3): if any replica produced a NaN
            # loss, abort the run before backward to keep the all-reduce
            # step from contaminating other replicas with a non-finite
            # gradient.
            nan_tensor = torch.tensor([1.0 if torch.isnan(loss) else 0.0], device=device)
            dist.all_reduce(nan_tensor, op=dist.ReduceOp.SUM)
            if nan_tensor.item() > 0:
                return None, None, train_classes, test_classes, {"error": "NaN Loss"}, ["NaN Loss"]

            loss.backward()
            optimizer.step()

    # --- Inference on disjoint test-class pool ----------------------------
    model.eval()
    nl_correct, wl_correct, total = 0, 0, 0
    nl_preds_local, wl_preds_local = [], []

    with torch.no_grad():
        for _ in range(num_test_batches):
            indices = torch.randint(0, len(test_data), (BATCH_SIZE, SEQ_LEN), device=device)
            seq_imgs, labels = test_data[indices], test_targets[indices]
            nl_logits, wl_logits, _, _, _, _ = model(
                seq_imgs, torch.zeros(BATCH_SIZE, hd, device=device), labels, inference=True)

            # Slice logits to the first |test classes| columns since the
            # remapped test labels live in [0, num_test_classes) (§3.5.3).
            _, nl_predicted = torch.max(nl_logits[:, :num_test_classes], 1)
            _, wl_predicted = torch.max(wl_logits[:, :num_test_classes], 1)

            total += labels.size(0)
            nl_correct += (nl_predicted == labels[:, -1]).sum().item()
            wl_correct += (wl_predicted == labels[:, -1]).sum().item()
            nl_preds_local.extend(nl_predicted.cpu().tolist())
            wl_preds_local.extend(wl_predicted.cpu().tolist())

    metrics = torch.tensor([nl_correct, wl_correct, total], dtype=torch.float32, device=device)
    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)

    # Gather wl predictions to rank 0 for the mode-collapse check below.
    all_wl_preds = [None] * world_size if rank == 0 else None
    dist.gather_object(wl_preds_local, all_wl_preds, dst=0)

    debug_stats = {}
    anomaly_types = []
    is_anomaly = 0
    nl_acc_val = None
    wl_acc_val = None

    if rank == 0:
        n = metrics[2].item()
        p_nl = metrics[0].item() / n
        p_wl = metrics[1].item() / n
        nl_acc_val = 100 * p_nl
        wl_acc_val = 100 * p_wl
        delta_val = wl_acc_val - nl_acc_val

        nl_ci = 100 * 1.96 * math.sqrt(p_nl * (1 - p_nl) / n)
        wl_ci = 100 * 1.96 * math.sqrt(p_wl * (1 - p_wl) / n)

        flat_wl_preds = [p for sublist in all_wl_preds for p in sublist]

        train_mapping_info = [{"original_class": int(c), "mapped_label": int(lbl)}
                              for lbl, c in enumerate(sorted(train_classes))]
        test_mapping_info = [{"original_class": int(c), "mapped_label": int(lbl)}
                             for lbl, c in enumerate(sorted(test_classes))]

        debug_stats = {
            "expected_acc": 100.0 / num_test_classes,
            "nl_acc": nl_acc_val,
            "wl_acc": wl_acc_val,
            "nl_ci": nl_ci,
            "wl_ci": wl_ci,
            "total_test_samples": n,
            "wl_prediction_distribution": dict(Counter(flat_wl_preds)),
            "class_mappings": {"train": train_mapping_info, "test": test_mapping_info}
        }

        # --- Anomaly checks (§3.7) ----------------------------------------
        # Dynamic margin: 4 binomial-sigma above the chance baseline, with
        # a 3-percentage-point floor for the case where n is small enough
        # that 4*sigma < 3.
        p = 1.0 / num_test_classes
        sigma = 100.0 * math.sqrt(p * (1 - p) / n)
        margin = max(3.0, 4 * sigma)

        if abs(nl_acc_val - (p * 100)) > margin:
            is_anomaly = 1; anomaly_types.append("Divergent Baseline")
        if delta_val < -margin:
            is_anomaly = 1; anomaly_types.append("Negative Learning")
        if delta_val > margin:
            is_anomaly = 1; anomaly_types.append("Positive Learning")

        # Mode-collapse threshold: a single class dominating beyond
        # max(50%, 3x chance) is far past anything a non-degenerate
        # classifier would produce.
        max_freq = max(debug_stats["wl_prediction_distribution"].values()) / n if n > 0 else 0
        if max_freq > max(0.50, p * 3):
            is_anomaly = 1; anomaly_types.append("Mode Collapse")

    # Broadcast the anomaly decision from rank 0 so the secondary-test
    # block below runs synchronously on every replica or not at all.
    anomaly_tensor = torch.tensor([is_anomaly], dtype=torch.long, device=device)
    dist.broadcast(anomaly_tensor, src=0)

    # --- Secondary test set on previously-unused classes (§3.7) -----------
    # Only triggered when an anomaly was flagged AND there are enough
    # leftover classes to construct a same-size test pool.
    if anomaly_tensor.item() == 1 and (100 - nc) >= num_test_classes:
        unused_classes = all_classes[nc:]
        sec_test_classes = unused_classes[:num_test_classes]

        sec_test_data, sec_test_targets = filter_and_relabel(
            test_data_full, test_targets_full, sec_test_classes)
        num_sec_batches = math.ceil(len(sec_test_data) / (BATCH_SIZE * world_size))

        sec_nl_correct, sec_wl_correct, sec_total = 0, 0, 0

        with torch.no_grad():
            for _ in range(num_sec_batches):
                indices = torch.randint(0, len(sec_test_data), (BATCH_SIZE, SEQ_LEN), device=device)
                seq_imgs, labels = sec_test_data[indices], sec_test_targets[indices]
                nl_logits, wl_logits, _, _, _, _ = model(
                    seq_imgs, torch.zeros(BATCH_SIZE, hd, device=device), labels, inference=True)

                _, nl_predicted = torch.max(nl_logits[:, :num_test_classes], 1)
                _, wl_predicted = torch.max(wl_logits[:, :num_test_classes], 1)

                sec_total += labels.size(0)
                sec_nl_correct += (nl_predicted == labels[:, -1]).sum().item()
                sec_wl_correct += (wl_predicted == labels[:, -1]).sum().item()

        sec_metrics = torch.tensor([sec_nl_correct, sec_wl_correct, sec_total],
                                   dtype=torch.float32, device=device)
        dist.all_reduce(sec_metrics, op=dist.ReduceOp.SUM)

        if rank == 0:
            sec_n = sec_metrics[2].item()
            sec_nl_val = 100 * sec_metrics[0].item() / sec_n if sec_n > 0 else 0
            sec_wl_val = 100 * sec_metrics[1].item() / sec_n if sec_n > 0 else 0

            sec_mapping_info = [{"original_class": int(c), "mapped_label": int(lbl)}
                                for lbl, c in enumerate(sorted(sec_test_classes))]

            debug_stats["secondary_test"] = {
                "classes": sec_test_classes,
                "mapping": sec_mapping_info,
                "nl_acc": sec_nl_val,
                "wl_acc": sec_wl_val,
                "delta": sec_wl_val - sec_nl_val
            }

    return nl_acc_val, wl_acc_val, train_classes, test_classes, debug_stats, anomaly_types


def run_experiment_grid():
    """
    Sweep the (hd, nc, sm) hyperparameter grid (§3.6.2) with 20 independent
    runs per configuration. Supports resumption from a partial CSV: any
    (hd, nc, sm, run) tuple already present in experiment_results.csv is
    skipped, so the script can be re-launched after an interruption
    without redoing completed work.
    """
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda:0")

    csv_path = "runs/experiment_results.csv"
    summary_csv_path = "runs/experiment_summary.csv"

    # --- CSV / state-resumption logic --------------------------------------
    # Load any completed runs from a previous session so we don't redo them.
    completed_runs = {}
    completed_summaries = set()

    if rank == 0:
        os.makedirs("runs/anomalies", exist_ok=True)
        if not os.path.exists(csv_path):
            with open(csv_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["hd", "nc", "sm", "run", "nl_acc", "wl_acc", "delta", "nl_ci", "wl_ci"])
        else:
            with open(csv_path, "r") as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if len(row) >= 7:
                        completed_runs[(int(row[1]), int(row[0]), int(row[2]), int(row[3]))] = (
                            float(row[4]), float(row[5]), float(row[6]))

        if not os.path.exists(summary_csv_path):
            with open(summary_csv_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["hd", "nc", "sm", "mean_nl", "ci_nl", "mean_wl", "ci_wl", "mean_delta", "ci_delta"])
        else:
            with open(summary_csv_path, "r") as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if len(row) >= 3:
                        completed_summaries.add((int(row[0]), int(row[1]), int(row[2])))

    # Broadcast the completed-runs table from rank 0 so every replica
    # makes the same skip decisions; otherwise replicas would desync on
    # the all-reduce inside train_dual_stream.
    if rank == 0:
        cr_list = [[k[0], k[1], k[2], k[3], v[0], v[1], v[2]]
                   for k, v in completed_runs.items()]
        num_completed = torch.tensor([len(cr_list)], dtype=torch.long, device=device)
    else:
        num_completed = torch.tensor([0], dtype=torch.long, device=device)

    dist.broadcast(num_completed, src=0)

    if num_completed.item() > 0:
        if rank == 0:
            cr_tensor = torch.tensor(cr_list, dtype=torch.float32, device=device)
        else:
            cr_tensor = torch.zeros((num_completed.item(), 7), dtype=torch.float32, device=device)
        dist.broadcast(cr_tensor, src=0)

        if rank != 0:
            completed_runs = {(int(r[0]), int(r[1]), int(r[2]), int(r[3])): (r[4], r[5], r[6])
                              for r in cr_tensor.tolist()}

    # --- Data load ---------------------------------------------------------
    base_train = datasets.CIFAR100(root='./data', train=True, download=(rank == 0))
    base_test = datasets.CIFAR100(root='./data', train=False, download=(rank == 0))
    if world_size > 1:
        dist.barrier()

    train_data_full, train_targets_full = prepare_data_on_gpu(base_train, device)
    test_data_full, test_targets_full = prepare_data_on_gpu(base_test, device)

    # --- Grid config (§3.6.2) ---------------------------------------------
    hidden_sizes = [32, 64, 128, 256]
    num_classes_list = [10, 20, 40, 70, 100]
    seq_multipliers = [2, 3, 4]
    num_runs = 20

    total_runs_global = len(hidden_sizes) * len(num_classes_list) * len(seq_multipliers) * num_runs
    global_counter = 0
    runs_computed_this_session = 0

    run_nl_accs = []
    run_wl_accs = []
    run_deltas = []

    if rank == 0:
        global_start_time = time.time()

    for nc in num_classes_list:
        for hd in hidden_sizes:
            for sm in seq_multipliers:

                run_nl_accs.clear()
                run_wl_accs.clear()
                run_deltas.clear()

                for run in range(num_runs):
                    if (nc, hd, sm, run) in completed_runs:
                        global_counter += 1
                        nl_acc, wl_acc, delta = completed_runs[(nc, hd, sm, run)]
                        run_nl_accs.append(nl_acc)
                        run_wl_accs.append(wl_acc)
                        run_deltas.append(delta)

                        if rank == 0:
                            print(f"[{global_counter:4}/{total_runs_global}] HD:{hd:<3} NC:{nc:<3} "
                                  f"SM:{sm} Run:{run+1:<2} | Skipped (Loaded from checkpoint)",
                                  flush=True)
                        continue

                    if rank == 0:
                        run_start_time = time.time()

                    nl_acc, wl_acc, train_cls, test_cls, stats, anomaly_types = train_dual_stream(
                        train_data_full, train_targets_full, test_data_full, test_targets_full,
                        device, hd, nc, sm, rank, world_size, run
                    )

                    if rank == 0:
                        run_end_time = time.time()
                        global_counter += 1
                        runs_computed_this_session += 1

                        run_duration = run_end_time - run_start_time
                        time_str = f"Time: {format_time(run_duration)}"

                        if nl_acc is None:
                            log_anomaly("NaN Loss", hd, nc, sm, run, test_data_full,
                                        test_targets_full, test_cls, train_cls, stats, rank)
                            print(f"[{global_counter:4}/{total_runs_global}] HD:{hd:<3} NC:{nc:<3} "
                                  f"SM:{sm} Run:{run+1:<2} | {time_str} | [!] NaN Loss Detected",
                                  flush=True)
                            continue

                        delta = wl_acc - nl_acc
                        run_nl_accs.append(nl_acc)
                        run_wl_accs.append(wl_acc)
                        run_deltas.append(delta)

                        nl_ci = stats.get("nl_ci", 0.0)
                        wl_ci = stats.get("wl_ci", 0.0)

                        with open(csv_path, "a", newline="") as f:
                            csv.writer(f).writerow([hd, nc, sm, run, nl_acc, wl_acc, delta, nl_ci, wl_ci])

                        if anomaly_types:
                            anomaly_str = " + ".join(anomaly_types)
                            log_anomaly(anomaly_str, hd, nc, sm, run, test_data_full,
                                        test_targets_full, test_cls, train_cls, stats, rank)

                            flag = ("[+++]" if "Positive Learning" in anomaly_str
                                    else "[---]" if "Negative Learning" in anomaly_str
                                    else "[!]")
                            print(f"[{global_counter:4}/{total_runs_global}] HD:{hd:<3} NC:{nc:<3} "
                                  f"SM:{sm} Run:{run+1:<2} | {time_str} | "
                                  f"NL: {nl_acc:5.2f}% ±{nl_ci:4.2f}% | "
                                  f"WL: {wl_acc:5.2f}% ±{wl_ci:4.2f}% | "
                                  f"Delta: {delta:6.2f}% {flag} {anomaly_str}", flush=True)
                        else:
                            print(f"[{global_counter:4}/{total_runs_global}] HD:{hd:<3} NC:{nc:<3} "
                                  f"SM:{sm} Run:{run+1:<2} | {time_str} | "
                                  f"NL: {nl_acc:5.2f}% ±{nl_ci:4.2f}% | "
                                  f"WL: {wl_acc:5.2f}% ±{wl_ci:4.2f}% | "
                                  f"Delta: {delta:6.2f}%", flush=True)

                # --- Per-condition summary, written once all 20 runs done --
                if rank == 0 and len(run_nl_accs) == num_runs and (hd, nc, sm) not in completed_summaries:
                    mean_nl = np.mean(run_nl_accs)
                    mean_wl = np.mean(run_wl_accs)
                    mean_delta = np.mean(run_deltas)

                    ci_nl = 1.96 * np.std(run_nl_accs) / math.sqrt(len(run_nl_accs))
                    ci_wl = 1.96 * np.std(run_wl_accs) / math.sqrt(len(run_wl_accs))
                    ci_delta = 1.96 * np.std(run_deltas) / math.sqrt(len(run_deltas))

                    with open(summary_csv_path, "a", newline="") as f:
                        csv.writer(f).writerow([hd, nc, sm, mean_nl, ci_nl, mean_wl, ci_wl,
                                                mean_delta, ci_delta])
                    completed_summaries.add((hd, nc, sm))

                    print(f"\n=======================================================")
                    print(f"=== SET SUMMARY | HD:{hd:3} | NC:{nc:3} | SM:{sm} ===")
                    print(f"  Mean No-Learn Acc : {mean_nl:6.2f}% ±{ci_nl:4.2f}%")
                    print(f"  Mean With-Learn   : {mean_wl:6.2f}% ±{ci_wl:4.2f}%")
                    print(f"  Mean Delta        : {mean_delta:6.2f}% ±{ci_delta:4.2f}%")
                    print(f"=======================================================\n", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    run_experiment_grid()
