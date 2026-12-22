"""SwinBERT re-implementation (Lin et al., "SwinBERT: End-to-End Transformers
with Sparse Attention for Video Captioning", CVPR 2022) in current PyTorch /
torchvision / transformers.

Architecture (as in the paper)
  * Video Swin Transformer (Swin3D-B by default, Kinetics initialisation) encodes T
    raw frames into T/2 x H/32 x W/32 spatio-temporal tokens (32 x 224^2 ->
    16 x 7 x 7 = 784 tokens of width 768).
  * A linear layer maps video tokens to the BERT width; the multimodal
    transformer is BERT-base. Input sequence = [text tokens ; video tokens].
  * Attention: text tokens attend causally to earlier text tokens and to all
    video tokens (seq2seq mask); video tokens attend only to video tokens,
    through a *learnable sparse attention mask* (sigmoid of a V x V parameter),
    regularised with an L1 sparsity loss.
  * Training objective: masked language modelling on the caption tokens
    (+ lambda * sparsity loss). Inference: autoregressive generation by
    appending a [MASK] token and predicting it, one token at a time.

Differences from the official code are listed in docs/SWINBERT_REIMPLEMENTATION.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -10000.0


@dataclass
class SwinBertConfig:
    bert_name: str = "bert-base-uncased"
    backbone: str = "swin3d_b"     # swin3d_t | swin3d_s | swin3d_b (paper: Video Swin-Base)
    pretrained_bert: bool = True
    pretrained_video: bool = True
    num_frames: int = 32
    img_size: int = 224
    max_text_len: int = 50
    sparse_mask: bool = True
    sparse_lambda: float = 0.5     # weight of the L1 sparsity loss
    mask_prob: float = 0.5         # MLM masking probability during training
    max_masked: int = 25
    freeze_video: bool = False     # constrained reproduction option
    video_token_pool: int = 1      # spatial average-pool factor on video tokens (1 = none)
    tiny: bool = False             # tiny random config for CPU smoke tests


class VideoEncoder(nn.Module):
    def __init__(self, cfg: SwinBertConfig):
        super().__init__()
        import torchvision.models.video as tvv
        name = "swin3d_t" if cfg.tiny else cfg.backbone
        weights = "DEFAULT" if (cfg.pretrained_video and not cfg.tiny) else None
        m = getattr(tvv, name)(weights=weights)
        self.patch_embed, self.pos_drop, self.features, self.norm = m.patch_embed, m.pos_drop, m.features, m.norm
        self.out_dim = m.norm.normalized_shape[0]
        self.pool = cfg.video_token_pool

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """video: (B, 3, T, H, W) normalised -> tokens (B, N, C)."""
        x = self.pos_drop(self.patch_embed(video))   # (B, T', H', W', C)
        x = self.norm(self.features(x))
        if self.pool > 1:
            x = x.permute(0, 1, 4, 2, 3)                   # B T C H W
            B, Tt, C, H, W = x.shape
            x = F.avg_pool2d(x.reshape(B * Tt, C, H, W), self.pool, ceil_mode=True)
            x = x.reshape(B, Tt, C, x.shape[-2], x.shape[-1]).permute(0, 1, 3, 4, 2)
        return x.flatten(1, 3)


class SwinBERT(nn.Module):
    def __init__(self, cfg: SwinBertConfig, tokenizer=None):
        super().__init__()
        from transformers import BertConfig, BertForMaskedLM
        self.cfg = cfg
        if cfg.tiny:
            bcfg = BertConfig(vocab_size=tokenizer.vocab_size if tokenizer else 30522, hidden_size=64,
                              num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                              max_position_embeddings=128)
            self.bert = BertForMaskedLM(bcfg)
        elif cfg.pretrained_bert:
            self.bert = BertForMaskedLM.from_pretrained(cfg.bert_name)
        else:
            self.bert = BertForMaskedLM(BertConfig.from_pretrained(cfg.bert_name))
        hid = self.bert.config.hidden_size
        self.video = VideoEncoder(cfg)
        if cfg.freeze_video:
            for p in self.video.parameters():
                p.requires_grad_(False)
        self.v_proj = nn.Sequential(nn.Linear(self.video.out_dim, hid), nn.LayerNorm(hid))
        self.v_type = nn.Parameter(torch.zeros(1, 1, hid))
        with torch.no_grad():
            n_tok = self.video(torch.zeros(1, 3, cfg.num_frames, cfg.img_size, cfg.img_size)).shape[1]
        self.n_vid = n_tok
        self.v_pos = nn.Parameter(torch.zeros(1, n_tok, hid))
        nn.init.normal_(self.v_pos, std=0.02)
        # learnable sparse attention among video tokens; init so sigmoid ~ 0.98 (dense start)
        self.sparse_logits = nn.Parameter(torch.full((n_tok, n_tok), 4.0)) if cfg.sparse_mask else None

    def train(self, mode: bool = True):
        """A frozen backbone stays in eval mode, otherwise its stochastic depth
        and dropout keep perturbing the (fixed) video features."""
        super().train(mode)
        if self.cfg.freeze_video:
            self.video.eval()
        return self

    # ------------------------------------------------------------------ masks
    def attention_bias(self, text_valid: torch.Tensor) -> torch.Tensor:
        """Additive (B, 1, L, L) bias. text_valid: (B, Lt) 1 for real tokens."""
        B, Lt = text_valid.shape
        V = self.n_vid
        L = Lt + V
        dev = text_valid.device
        m = torch.zeros(B, L, L, device=dev)
        causal = torch.tril(torch.ones(Lt, Lt, device=dev))
        m[:, :Lt, :Lt] = causal * text_valid[:, None, :] * text_valid[:, :, None] + torch.eye(Lt, device=dev)
        m[:, :Lt, :Lt] = m[:, :Lt, :Lt].clamp(max=1)
        m[:, :Lt, Lt:] = 1.0                                   # text -> video
        if self.sparse_logits is not None:
            m[:, Lt:, Lt:] = torch.sigmoid(self.sparse_logits)[None]
        else:
            m[:, Lt:, Lt:] = 1.0                               # video -> video (dense)
        return ((1.0 - m) * NEG)[:, None]

    def sparsity_loss(self) -> torch.Tensor:
        if self.sparse_logits is None:
            return torch.zeros((), device=self.v_pos.device)
        return torch.sigmoid(self.sparse_logits).mean()

    # ---------------------------------------------------------------- forward
    def encode_video(self, video: torch.Tensor | None = None, video_tokens: torch.Tensor | None = None):
        if video_tokens is None:
            ctx = torch.no_grad() if self.cfg.freeze_video else torch.enable_grad()
            with ctx:
                video_tokens = self.video(video)
        return self.v_proj(video_tokens) + self.v_pos + self.v_type

    def forward_hidden(self, input_ids, text_valid, vid_emb):
        emb = self.bert.bert.embeddings(input_ids=input_ids)
        h = torch.cat([emb, vid_emb.to(emb.dtype)], dim=1)
        bias = self.attention_bias(text_valid.float()).to(h.dtype)
        h = self.bert.bert.encoder(h, attention_mask=bias).last_hidden_state
        return h[:, : input_ids.shape[1]]

    def forward(self, input_ids, text_valid, labels, video=None, video_tokens=None):
        """labels: -100 except at masked positions. Returns dict of losses."""
        vid = self.encode_video(video, video_tokens)
        h = self.forward_hidden(input_ids, text_valid, vid)
        logits = self.bert.cls(h)
        mlm = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
        sp = self.sparsity_loss()
        return {"loss": mlm + self.cfg.sparse_lambda * sp, "mlm": mlm.detach(), "sparsity": sp.detach()}

    @torch.no_grad()
    def generate(self, tokenizer, video=None, video_tokens=None, max_len: int | None = None,
                 beams: int = 1, no_repeat_ngram: int = 0, length_penalty: float = 1.0,
                 return_scores: bool = False):
        """Autoregressive decoding with the [MASK]-append scheme.

        beams=1, no_repeat_ngram=0 is plain greedy decoding (used during training).
        no_repeat_ngram=n forbids any n-gram from appearing twice in a caption;
        beams>1 keeps the `beams` best partial captions, ranked at the end by
        log-probability / length**length_penalty.
        return_scores=True returns (caption, mean log-probability per word) pairs."""
        max_len = max_len or self.cfg.max_text_len
        vid = self.encode_video(video, video_tokens)
        B, dev = vid.shape[0], vid.device
        cls_id, sep_id, mask_id, pad_id = (tokenizer.cls_token_id, tokenizer.sep_token_id,
                                           tokenizer.mask_token_id, tokenizer.pad_token_id)
        never = [i for i in (cls_id, mask_id, pad_id, tokenizer.unk_token_id) if i is not None]
        K = max(1, beams)
        vid = vid.repeat_interleave(K, 0)
        seq = torch.full((B * K, 1), cls_id, device=dev, dtype=torch.long)
        done = torch.zeros(B * K, dtype=torch.bool, device=dev)
        score = torch.zeros(B, K, device=dev)
        score[:, 1:] = float("-inf")                       # all beams start identical: keep one
        for _ in range(max_len - 1):
            inp = torch.cat([seq, torch.full((B * K, 1), mask_id, device=dev, dtype=torch.long)], 1)
            h = self.forward_hidden(inp, torch.ones_like(inp), vid)
            logp = self.bert.cls(h[:, -1]).float().log_softmax(-1)
            if K > 1 or no_repeat_ngram:
                logp[:, never] = float("-inf")
            if no_repeat_ngram and seq.shape[1] >= no_repeat_ngram:
                _ban_repeats(logp, seq, no_repeat_ngram)
            # finished captions only continue with [PAD] at no cost
            logp[done] = float("-inf")
            logp[done, pad_id] = 0.0
            V = logp.shape[-1]
            cand = (score.view(B, K, 1) + logp.view(B, K, V)).view(B, K * V)
            score, idx = cand.topk(K, dim=-1)
            beam, tok = idx // V, idx % V
            rows = (torch.arange(B, device=dev)[:, None] * K + beam).view(-1)
            seq = torch.cat([seq[rows], tok.view(-1, 1)], 1)
            done = done[rows] | (tok.view(-1) == sep_id)
            if done.all():
                break
        length = ((seq != pad_id) & (seq != cls_id)).sum(1).clamp(min=1).float().view(B, K)
        best = (score / length.pow(length_penalty)).argmax(-1) if K > 1 else torch.zeros(B, dtype=torch.long, device=dev)
        ar = torch.arange(B, device=dev)
        seq = seq.view(B, K, -1)[ar, best]
        caps = [tokenizer.decode(s[1:], skip_special_tokens=True).strip() for s in seq]
        if return_scores:
            mean_lp = (score[ar, best] / length[ar, best]).tolist()
            return list(zip(caps, mean_lp))
        return caps


def _ban_repeats(logp: torch.Tensor, seq: torch.Tensor, n: int) -> None:
    """In place: forbid the next token where it would complete an n-gram already in the sequence."""
    rows = seq[:, 1:].tolist()                        # skip [CLS]
    for r, toks in enumerate(rows):
        if len(toks) < n - 1:
            continue
        prefix = tuple(toks[len(toks) - (n - 1):]) if n > 1 else ()
        banned = [toks[i + n - 1] for i in range(len(toks) - n + 1) if tuple(toks[i:i + n - 1]) == prefix]
        if banned:
            logp[r, banned] = float("-inf")


def mask_tokens(input_ids: torch.Tensor, text_valid: torch.Tensor, tokenizer, prob: float, max_masked: int,
                generator: torch.Generator | None = None):
    """SwinBERT-style MLM masking over caption tokens (never [CLS]/[PAD]).
    80% -> [MASK], 10% -> random token, 10% unchanged."""
    ids = input_ids.clone()
    labels = torch.full_like(ids, -100)
    special = (ids == tokenizer.cls_token_id) | (ids == tokenizer.pad_token_id) | (text_valid == 0)
    for b in range(ids.shape[0]):
        cand = (~special[b]).nonzero().flatten()
        if len(cand) == 0:
            continue
        n = max(1, min(max_masked, int(round(prob * len(cand)))))
        pick = cand[torch.randperm(len(cand), generator=generator)[:n]]
        labels[b, pick] = ids[b, pick]
        r = torch.rand(n, generator=generator)
        ids[b, pick[r < 0.8]] = tokenizer.mask_token_id
        rnd = pick[(r >= 0.8) & (r < 0.9)]
        ids[b, rnd] = torch.randint(min(1000, tokenizer.vocab_size - 1), tokenizer.vocab_size, (len(rnd),), generator=generator)
    return ids, labels
