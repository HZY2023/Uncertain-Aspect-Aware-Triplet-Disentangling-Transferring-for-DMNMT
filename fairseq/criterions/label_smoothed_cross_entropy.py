# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import os
import csv
import atexit
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.distributions import Categorical
from fairseq import metrics, utils
from fairseq.criterions import FairseqCriterion, register_criterion
import numpy as np
# from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from torchprofile import profile_macs
import logging
from thop import profile
from typing import List, Optional

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('vae_kl_loss.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
kl_logger = logging.getLogger('vae_kl_log')

# =========================
# KL记录相关全局变量
# =========================
kl_loss_epoch_log = []      # 记录原始KL（用于分析是否posterior collapse）
kl_loss_used_log = []       # 记录应用free-bits后的KL（真正用于训练）
kl_step_log = []            # 记录step
global_kl_step = 0          # 全局step计数器


def label_smoothed_nll_loss(lprobs, target, epsilon, ignore_index=None, reduce=True):
    if target.dim() == lprobs.dim() - 1:
        target = target.unsqueeze(-1)
    nll_loss = -lprobs.gather(dim=-1, index=target)
    smooth_loss = -lprobs.sum(dim=-1, keepdim=True)
    if ignore_index is not None:
        pad_mask = target.eq(ignore_index)
        if pad_mask.any():
            nll_loss.masked_fill_(pad_mask, 0.)
            smooth_loss.masked_fill_(pad_mask, 0.)
    else:
        nll_loss = nll_loss.squeeze(-1)
        smooth_loss = smooth_loss.squeeze(-1)
    if reduce:
        nll_loss = nll_loss.sum()
        smooth_loss = smooth_loss.sum()
    eps_i = epsilon / lprobs.size(-1)
    loss = (1. - epsilon) * nll_loss + eps_i * smooth_loss
    return loss, nll_loss


def safe_exp(x):
    return torch.exp(torch.clamp(x, max=10))


def save_kl_to_csv(csv_path='kl_curve.csv'):
    """
    保存KL记录到CSV，便于后续分析。
    """
    if len(kl_loss_epoch_log) == 0:
        print("No KL data recorded, skip saving CSV.")
        return

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'kl_raw', 'kl_used'])
        for step, kl_raw, kl_used in zip(kl_step_log, kl_loss_epoch_log, kl_loss_used_log):
            writer.writerow([step, kl_raw, kl_used])

    print("KL records saved to {}".format(csv_path))


def plot_kl_curve(save_path='kl_curve_raw.png', use_used_kl=False):
    """
    绘制KL曲线。
    use_used_kl=False: 画原始KL（推荐给reviewer看）
    use_used_kl=True : 画应用free-bits后的KL
    """
    if len(kl_loss_epoch_log) == 0:
        print("No KL data recorded, skip plotting.")
        return

    values = kl_loss_used_log if use_used_kl else kl_loss_epoch_log
    title = 'KL Divergence during Training (Used KL)' if use_used_kl else 'KL Divergence during Training (Raw KL)'
    ylabel = 'KL Value'
    label = 'KL Used' if use_used_kl else 'KL Raw'

    plt.figure(figsize=(8, 5))

    if len(kl_step_log) == len(values):
        plt.plot(kl_step_log, values, linewidth=1.5, label=label)
        plt.xlabel('Training Step')
    else:
        plt.plot(values, linewidth=1.5, label=label)
        plt.xlabel('Record Index')

    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print("KL curve saved to {}".format(save_path))


def save_all_kl_artifacts():
    """
    训练结束时自动保存：
    1. CSV
    2. 原始KL曲线
    3. free-bits后KL曲线
    """
    if len(kl_loss_epoch_log) == 0:
        return
    try:
        save_kl_to_csv('kl_curve.csv')
        plot_kl_curve('kl_curve_raw.png', use_used_kl=False)
        plot_kl_curve('kl_curve_used.png', use_used_kl=True)
    except Exception as e:
        print("Failed to save KL artifacts: {}".format(str(e)))


# 进程退出时自动保存图像和csv
atexit.register(save_all_kl_artifacts)


def vae_loss(
    x,
    x_hat,
    mu,
    logvar,
    current_epoch=0,
    current_step=0,
    record_kl=True,
    free_bits=0.0,
    kl_weight=1.0
):
    device = x.device
    x_hat = x_hat.to(device)
    mu = mu.to(device)
    logvar = logvar.to(device)

    assert x.shape == x_hat.shape, "x and x_hat size: {} vs {}".format(x.shape, x_hat.shape)
    recon_loss = F.mse_loss(x_hat, x, reduction='mean')

    # [B, L, D]
    kl_term = -0.5 * (1 + logvar - mu.pow(2) - torch.exp(logvar))

    # 标准做法：先在序列维平均，得到每个 latent dim 的 KL
    kl_per_dim_raw = kl_term.mean(dim=1)   # [B, D]

    # raw KL（与 used KL 统计口径一致）
    kl_loss_raw = kl_per_dim_raw.sum(dim=1).mean()

    if free_bits > 0:
        kl_per_dim_used = torch.clamp(kl_per_dim_raw, min=free_bits)
    else:
        kl_per_dim_used = kl_per_dim_raw

    kl_loss = kl_per_dim_used.sum(dim=1).mean()

    total_loss = recon_loss + kl_weight * kl_loss

    if record_kl:
        kl_raw_value = kl_loss_raw.detach().cpu().item()
        kl_used_value = kl_loss.detach().cpu().item()

        kl_loss_epoch_log.append(kl_raw_value)
        kl_loss_used_log.append(kl_used_value)
        kl_step_log.append(current_step)

        kl_logger.info(
            "Epoch {} | Step {} | KL Raw: {:.6f} | KL Used: {:.6f} | free_bits: {:.6f}".format(
                current_epoch, current_step, kl_raw_value, kl_used_value, free_bits
            )
        )

    return total_loss


def kl_divergence(rep1, rep2):
    # visual_linear = Model(int(rep1.size(-1)))
    # rep2 = torch.mean(rep2,dim=0,keepdim=True).repeat(rep1.size(0),1,1)
    # rep1 = visual_linear(rep1)
    if rep1.size(-1) == rep2.size(-1):
        rep1 = rep1
        rep2 = rep2
    else:
        linear = nn.Linear(rep1.size(-1), rep2.size(-1)).cuda()
        rep1 = linear(rep1)
    p = F.softmax(rep1, dim=-1)
    q = F.softmax(rep2, dim=-1)

    epsilon = 1e-10
    p = p + epsilon
    q = q + epsilon

    kl_div = torch.sum(p.cuda() * torch.log(p.cuda() / q.cuda()), dim=-1)
    return torch.mean(kl_div)


def kl_divergence_text_test(rep1, rep2):
    p = F.softmax(rep1, dim=-1)
    q = F.softmax(rep2, dim=-1)

    epsilon = 1e-10
    p = p + epsilon
    q = q + epsilon

    kl_div = torch.sum(p.cuda() * torch.log(p.cuda() / q.cuda()), dim=-1)
    return torch.mean(kl_div)


def contrastive_loss(domain_rep, nondomain_rep, margin=1.0):
    distances = torch.norm(torch.tensor(domain_rep) - torch.tensor(nondomain_rep), p=2, dim=-1)
    loss = torch.mean(F.relu(distances - margin))
    return loss


class Model(nn.Module):
    def __init__(self, input_dim):
        super(Model, self).__init__()
        self.vision_representation = nn.Linear(input_dim, int(input_dim / 2)).cuda()
        self.activation = nn.ReLU()

    def forward(self, visual_rep):
        return self.vision_representation(visual_rep.float())


def cross_modal_contrastive(text_rep, visual_rep):
    text_rep = text_rep.transpose(0, 1)
    visual_rep = visual_rep.transpose(0, 1)
    visual_linear = Model(int(visual_rep.size(-1)))
    # Step 1: Mean pooling across the specific dimensions
    visual_rep = visual_linear(visual_rep)
    text_features = torch.mean(text_rep, dim=1)  # Assuming text_rep is of shape [batch, length, dim]
    visual_features = torch.mean(visual_rep, dim=1)  # Assuming visual_rep is of shape [batch, 49, dim]

    # Step 2: Normalize the pooled features
    text_features = F.normalize(text_features, p=2, dim=1)
    visual_features = F.normalize(visual_features, p=2, dim=1)

    # Step 3: Calculate cosine similarity
    cosine_sim = torch.sum(text_features.cuda() * visual_features.cuda(), dim=1)

    # Step 4: Calculate contrastive loss (maximizing cosine similarity, minimizing cosine distance)
    loss = 1.0 - cosine_sim  # As we want to maximize the cosine similarity, minimize its negative
    return loss.mean()


@register_criterion('label_smoothed_cross_entropy')
class LabelSmoothedCrossEntropyCriterion(FairseqCriterion):
    def __init__(self, args, task):
        super().__init__(args, task)
        self.eps = args.label_smoothing
        self.dim1 = args.img_feature_dim
        self.dim2 = args.encoder_ffn_embed_dim
        self.loss_history = []

        self.coeff_specific_common = nn.Parameter(torch.tensor(10.0))
        self.coeff_cross_modal = nn.Parameter(torch.tensor(10.0))
        self.coeff_dependency = nn.Parameter(torch.tensor(10.0))

        # FLOPs统计变量
        # self.total_flops = 0.0
        # self.total_samples = 0

    @staticmethod
    def add_args(parser):
        """Add criterion-specific arguments to the parser."""
        parser.add_argument(
            '--label-smoothing',
            default=0.,
            type=float,
            metavar='D',
            help='epsilon for label smoothing, 0 means no label smoothing'
        )

    def forward(self, model, sample, reduce=True):
        global global_kl_step

        # 1. 统计FLOPs（使用thop.profile）
        inputs = (
            sample['net_input']['src_tokens'],
            sample['net_input']['src_lengths'],
            sample['net_input']['src_img_features'],
            sample['net_input']['split'],
            sample['net_input']['prev_output_tokens']
        )
        # macs, params = profile(model, inputs=inputs)

        # 2. 清除thop添加的冗余缓冲区（避免写入state_dict）
        # self._clear_flops_buffers(model)

        # 3. 计算并累加FLOPs
        # input_ids = sample['id']
        # flops = 2 * macs  # MACs转FLOPs（通常1 MAC = 2 FLOPs）
        # batch_size = input_ids.size(0)
        # self.total_flops += flops
        # self.total_samples += batch_size

        # 4. 模型前向传播及损失计算
        net_output = model(**sample['net_input'])
        decoder = net_output[0]
        encoder_out = net_output[1]

        loss, nll_loss = self.compute_loss(model, decoder, sample, reduce=reduce)

        loss_specific_common = contrastive_loss(
            encoder_out[4][0]['src_img_features_specific'],
            encoder_out[4][0]['src_img_features_common']
        )

        # 全局step递增
        global_kl_step += 1

        # 这里启用free-bits，可自行调节，例如 0.01 / 0.05 / 0.1
        dispenedency_aware_loss = vae_loss(
            encoder_out.feature_bank[0]['src_img_features_specific'],
            encoder_out.feature_bank['vae_generator'],
            encoder_out.feature_bank['mu'],
            encoder_out.feature_bank['var'],
            current_epoch=getattr(self, 'current_epoch', 0),
            current_step=global_kl_step,
            record_kl=True,
            free_bits=0.02
        )

        batch_size = decoder[1]['x_decoder'].size(1)
        negative_indices = torch.randperm(batch_size)
        multi_view_loss = MultiViewContrastiveModel(
            decoder[1]['x_decoder'].size(-1),
            encoder_out[4][0]['src_img_features_specific'].size(-1)
        )
        src_text, tgt_text, img = multi_view_loss(
            encoder_out.encoder_out.float(),
            decoder[1]['x_decoder'],
            encoder_out[4][0]['src_img_features_specific'].float()
        )
        loss_src_img = multi_view_loss.calculate_info_nce_loss(src_text, img, src_text[negative_indices])
        loss_tgt_img = multi_view_loss.calculate_info_nce_loss(tgt_text, img, tgt_text[negative_indices])
        cross_modal_contrastive_loss = loss_src_img + loss_tgt_img

        loss = (
            loss
            + self.coeff_specific_common * loss_specific_common
            + self.coeff_cross_modal * cross_modal_contrastive_loss
            + self.coeff_dependency * dispenedency_aware_loss
        )

        sample_size = sample['target'].size(0) if self.args.sentence_avg else sample['ntokens']
        logging_output = {
            'loss': utils.item(loss.data) if reduce else loss.data,
            'nll_loss': utils.item(nll_loss.data) if reduce else nll_loss.data,
            'ntokens': sample['ntokens'],
            'nsentences': sample['target'].size(0),
            'sample_size': sample_size,
            'coeff_specific_common': utils.item(self.coeff_specific_common.data),
            'coeff_cross_modal': utils.item(self.coeff_cross_modal.data),
            'coeff_dependency': utils.item(self.coeff_dependency.data),
        }

        # 打印平均FLOPs
        # avg_flops = self.total_flops / self.total_samples if self.total_samples > 0 else 0
        # print("\n[Final] Average FLOPs per sample: {:.2f} G".format(avg_flops / 1e9))

        return loss, sample_size, logging_output

    def _clear_flops_buffers(self, module):
        """递归删除模型中所有包含'total_ops'或'total_params'的缓冲区"""
        for name in list(module._buffers.keys()):
            if "total_ops" in name or "total_params" in name:
                del module._buffers[name]
        for child in module.children():
            self._clear_flops_buffers(child)

    def compute_loss(self, model, net_output, sample, reduce=True):
        lprobs = model.get_normalized_probs(net_output, log_probs=True)
        lprobs = lprobs.view(-1, lprobs.size(-1))

        target = model.get_targets(sample, net_output).view(-1, 1)
        loss, nll_loss = label_smoothed_nll_loss(
            lprobs, target, self.eps, ignore_index=self.padding_idx, reduce=reduce,
        )

        return loss, nll_loss

    @staticmethod
    def reduce_metrics(logging_outputs):
        """Aggregate logging outputs from data parallel training."""
        loss_sum = sum(log.get('loss', 0) for log in logging_outputs)
        nll_loss_sum = sum(log.get('nll_loss', 0) for log in logging_outputs)
        ntokens = sum(log.get('ntokens', 0) for log in logging_outputs)
        sample_size = sum(log.get('sample_size', 0) for log in logging_outputs)

        metrics.log_scalar('loss', loss_sum / sample_size / math.log(2), sample_size, round=3)
        metrics.log_scalar('nll_loss', nll_loss_sum / ntokens / math.log(2), ntokens, round=3)
        metrics.log_derived('ppl', lambda meters: round(2 ** meters['nll_loss'].avg, 3))

    @staticmethod
    def logging_outputs_can_be_summed():
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`.
        Setting this to True will improves distributed training speed.
        """
        return True


class MultiViewContrastiveModel(nn.Module):
    def __init__(self, text_dim, img_dim):
        super().__init__()
        self.text_projection = nn.Linear(text_dim, img_dim).cuda()
        self.img_projection = nn.Linear(img_dim, img_dim).cuda()
        self.temperature = 0.07  # Temperature hyperparameter for InfoNCE loss

    def forward(self, src_text, tgt_text, img):
        # src_text, tgt_text dimensions: batch_size x length x dim
        # img dimensions: batch_size x 49 x dim

        # Pooling over length and spatial dimensions
        src_text = src_text.mean(dim=0)  # batch_size x dim
        tgt_text = tgt_text.mean(dim=0)  # batch_size x dim
        if img.size(0) == 49:
            img = img.mean(dim=0)  # batch_size x dim
        else:
            img = img.mean(dim=1)

        # Project all representations to the same dimension
        src_text = self.text_projection(src_text)
        tgt_text = self.text_projection(tgt_text.float())
        img = self.img_projection(img.float())

        return src_text, tgt_text, img

    def calculate_info_nce_loss(self, anchor, positive, negatives):
        """
        Calculates the InfoNCE loss for a given anchor, positive sample, and negatives.
        """
        # Normalize embeddings
        anchor = F.normalize(anchor, dim=1)
        positive = F.normalize(positive, dim=1)
        negatives = F.normalize(negatives, dim=1)

        # Compute similarities
        positive_sim = torch.exp(torch.sum(anchor * positive, dim=1) / self.temperature)
        negative_sims = torch.exp(torch.mm(anchor, negatives.t()) / self.temperature)

        # Loss calculation
        denominator = positive_sim + negative_sims.sum(dim=1)
        loss = -torch.log(positive_sim / denominator)
        return loss.mean()