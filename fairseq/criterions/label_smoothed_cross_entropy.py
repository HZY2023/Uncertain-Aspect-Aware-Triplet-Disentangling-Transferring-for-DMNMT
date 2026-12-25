# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import torch
import torch.nn.functional as F
from fairseq import metrics, utils
from fairseq.criterions import FairseqCriterion, register_criterion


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


def masked_mean(x, keep):
    weights = keep.float().unsqueeze(-1)
    return (x.float() * weights).sum(0) / weights.sum(0).clamp_min(1)


def contrastive_loss(specific, common, margin=1.0):
    # Enforce a minimum distance, following the prose accompanying Eq. 7.
    distance = (specific.float() - common.float()).norm(dim=-1)
    return F.relu(margin - distance).mean()


def auxiliary_losses(encoder, decoder, target, padding_idx, margin, temperature):
    bank = encoder.feature_bank
    keep = ~encoder.encoder_padding_mask.t()
    generated = bank["generated"].float()
    specific = bank["specific"].float()
    mu, logvar = bank["mu"].float(), bank["logvar"].float()
    latent = 0.5 * (mu.square() + logvar.exp() - 1 - logvar)
    intra = (bank["text"].float() - generated).square()
    pooled = masked_mean(generated, keep)
    # Eq. 13: KL(generated || specific), with channels as the probability axis.
    log_p = F.log_softmax(pooled, dim=-1).unsqueeze(0).expand_as(specific)
    log_q = F.log_softmax(specific, dim=-1)
    inter = F.kl_div(log_q, log_p, log_target=True, reduction="none").sum(-1).mean()
    source = masked_mean(encoder.encoder_out, keep)
    translated = masked_mean(decoder[1]["x_decoder"], target.ne(padding_idx).t())
    image = F.normalize(specific.mean(0), dim=-1)
    labels = torch.arange(image.size(0), device=image.device)

    def nce(text):
        # Each image's own text is the single positive on the diagonal.
        logits = image @ F.normalize(text, dim=-1).t() / temperature
        return F.cross_entropy(logits, labels)

    return {
        "ld": contrastive_loss(specific, bank["common"], margin),
        "lccs": (nce(source) + nce(translated)) / 2,
        "latent": masked_mean(latent, keep).sum(-1).mean(),
        "intra": masked_mean(intra, keep).mean(),
        "inter": inter,
    }


WEIGHTS = ("ld", "lccs", "latent", "intra", "inter")


@register_criterion("label_smoothed_cross_entropy")
class LabelSmoothedCrossEntropyCriterion(FairseqCriterion):
    def __init__(self, args, task):
        super().__init__(args, task)
        self.eps = args.label_smoothing
        self.weights = {k: getattr(args, k + "_weight", 1.0) for k in WEIGHTS}
        self.margin = getattr(args, "disentangle_margin", None)
        if self.margin is None:
            self.margin = math.sqrt(args.encoder_embed_dim)
        self.temperature = getattr(args, "ccs_temperature", 0.07)
        if not all(math.isfinite(x) and x >= 0 for x in [*self.weights.values(), self.margin]):
            raise ValueError("Invalid weight or margin")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid temperature")

    @staticmethod
    def add_args(parser):
        parser.add_argument("--label-smoothing", default=0., type=float)
        for key in WEIGHTS:
            parser.add_argument("--" + key + "-weight", type=float, default=1.0,
                                help="Set to zero to remove this loss")
        parser.add_argument("--disentangle-margin", type=float,
                            help="Minimum L2 distance per region (default: sqrt(encoder_embed_dim))")
        parser.add_argument("--ccs-temperature", type=float, default=0.07)

    def forward(self, model, sample, reduce=True):
        decoder, encoder = model(**sample["net_input"])
        loss, nll_loss = self.compute_loss(model, decoder, sample, reduce=reduce)
        sample_size = sample["target"].size(0) if self.args.sentence_avg else sample["ntokens"]
        terms = {}
        if "generated" in encoder.feature_bank and reduce:
            terms = auxiliary_losses(encoder, decoder, sample["target"], self.padding_idx,
                                     self.margin, self.temperature)
            # Fairseq divides the batch loss by sample_size at optimization time.
            for key, term in terms.items():
                if self.weights[key]:
                    loss = loss + sample_size * self.weights[key] * term
        logging_output = {
            "loss": loss.detach(),
            "nll_loss": nll_loss.detach(),
            "ntokens": sample["ntokens"],
            "nsentences": sample["target"].size(0),
            "sample_size": sample_size,
        }
        for key, value in terms.items():
            logging_output[key] = value.detach() * sample_size
        return loss, sample_size, logging_output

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

        for key in WEIGHTS:
            if any(key in log for log in logging_outputs):
                metrics.log_scalar(key, sum(log.get(key, 0) for log in logging_outputs) / sample_size,
                                   sample_size, round=6)
        metrics.log_scalar('loss', loss_sum / sample_size / math.log(2), sample_size, round=3)
        metrics.log_scalar('nll_loss', nll_loss_sum / ntokens / math.log(2), ntokens, round=3)
        metrics.log_derived('ppl', lambda meters: utils.get_perplexity(meters['nll_loss'].avg))

    @staticmethod
    def logging_outputs_can_be_summed():
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`.
        Setting this to True will improves distributed training speed.
        """
        return True
