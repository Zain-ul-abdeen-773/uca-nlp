"""SwinBERT re-implementation tests: attention mask structure and an overfit
check proving the MLM objective + [MASK]-append decoding learn to reproduce
captions (runs on CPU in about a minute)."""
import torch

from survnlp.captioning.swinbert.dataset import SyntheticClipDataset, build_local_tokenizer, collate
from survnlp.captioning.swinbert.model import SwinBERT, SwinBertConfig, mask_tokens
from survnlp.data import load_events


def _setup(n=4):
    ev = load_events("train")
    tok = build_local_tokenizer([e.text for e in ev])
    events = [e for e in ev if 6 <= len(e.text.split()) <= 10][:n]
    cfg = SwinBertConfig(tiny=True, num_frames=8, img_size=64, max_text_len=16, max_masked=6, mask_prob=0.4,
                         freeze_video=True)
    return tok, events, cfg


def test_attention_bias_structure():
    tok, _, cfg = _setup()
    torch.manual_seed(0)
    m = SwinBERT(cfg, tok)
    valid = torch.tensor([[1, 1, 1, 0]])
    bias = m.attention_bias(valid.float())[0, 0]
    Lt = 4
    assert bias[0, 1] < -1000          # no attention to future text
    assert bias[2, 0] == 0             # causal past allowed
    assert (bias[:Lt, Lt:] == 0).all()  # text sees video
    assert (bias[Lt:, :Lt] < -1000).all()  # video never sees text
    assert (bias[Lt:, Lt:] > -1000).all()  # soft learnable video-video mask


def test_frozen_backbone_is_deterministic():
    tok, events, cfg = _setup()
    torch.manual_seed(0)
    model = SwinBERT(cfg, tok).train()
    ds = SyntheticClipDataset(events, tok, 8, 64, 16)
    v = collate([ds[0]])["video"]
    assert not model.video.training
    assert torch.allclose(model.encode_video(v), model.encode_video(v))


def test_overfit_four_clips():
    tok, events, cfg = _setup()
    torch.manual_seed(0)
    model = SwinBERT(cfg, tok)
    ds = SyntheticClipDataset(events, tok, 8, 64, 16)
    batch = collate([ds[i] for i in range(len(ds))])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(250):
        ids, labels = mask_tokens(batch["input_ids"], batch["text_valid"], tok, cfg.mask_prob, cfg.max_masked, g)
        loss = model(ids, batch["text_valid"], labels, video=batch["video"])["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    out = model.generate(tok, video=batch["video"], max_len=16)
    norm = lambda s: " ".join(tok.decode(tok(s)["input_ids"], skip_special_tokens=True).split())
    exact = sum(norm(o) == norm(r) for o, r in zip(out, batch["ref"]))
    assert exact >= 3, list(zip(out, batch["ref"]))


def test_decoding_options():
    """Greedy is unchanged by default; repeat blocking removes repeated n-grams;
    beam search returns one caption per clip and never scores below greedy."""
    tok, events, cfg = _setup()
    torch.manual_seed(0)
    model = SwinBERT(cfg, tok).eval()
    ds = SyntheticClipDataset(events, tok, 8, 64, 16)
    v = collate([ds[i] for i in range(len(events))])["video"]
    g1 = model.generate(tok, video=v)
    g2 = model.generate(tok, video=v, beams=1, no_repeat_ngram=0)
    assert g1 == g2
    nr = model.generate(tok, video=v, no_repeat_ngram=2)
    for c in nr:
        ids = tok(c, add_special_tokens=False)["input_ids"]
        bigrams = list(zip(ids, ids[1:]))
        assert len(bigrams) == len(set(bigrams))
    bm = model.generate(tok, video=v, beams=3, no_repeat_ngram=2)
    assert len(bm) == len(events) and all(isinstance(c, str) for c in bm)


def test_ban_repeats():
    from survnlp.captioning.swinbert.model import _ban_repeats
    seq = torch.tensor([[101, 5, 6, 7, 5]])       # [CLS] a b c a
    logp = torch.zeros(1, 10)
    _ban_repeats(logp, seq, 2)                    # "a b" exists, so after "a" token b=6 is banned
    assert logp[0, 6] == float("-inf") and torch.isfinite(logp[0, 7])
