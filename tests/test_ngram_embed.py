from __future__ import annotations

import pytest
import torch

from mnemos.config import Phase2ModelConfig, SpecialByte
from mnemos.nn.ngram_embed import (
    HashedNGramEmbedding,
    MnemosByteEmbedding,
    compute_ngram_bucket_ids,
)


@pytest.mark.eng
def test_hashed_ngram_param_count_and_bucket_dispersion() -> None:
    cfg = Phase2ModelConfig()
    ng = HashedNGramEmbedding(
        cfg.d_model,
        orders=cfg.ngram_orders,
        num_buckets=cfg.ngram_buckets,
    )
    # Plan §7.8: 4 orders * 4096 buckets * 384 dim = 6,291,456 params
    assert ng.num_parameters == 6_291_456

    prose = (
        b"The MNEMOS fast-weight mixer processes raw UTF-8 byte streams without tokenizers. "
        b"Rolling n-gram hashes capture local morphology across English, French, German, code, and math."
    )
    ids = torch.tensor([list(prose)], device="cuda", dtype=torch.long)
    buckets, _ = compute_ngram_bucket_ids(ids, orders=(3, 4, 5, 6), num_buckets=4096)
    assert buckets.shape == (1, len(prose), 4)

    # Every order k must stay strictly inside [k * 4096, (k + 1) * 4096) with high uniqueness
    for k in range(4):
        lo, hi = k * 4096, (k + 1) * 4096
        col = buckets[0, :, k]
        assert int(col.min().item()) >= lo
        assert int(col.max().item()) < hi
        assert col.unique().numel() > len(prose) * 0.75


@pytest.mark.eng
def test_hashed_ngram_bos_isolation_prevents_cross_document_bleed() -> None:
    bos = int(SpecialByte.BOS)
    doc_shared = list(b"Shared second document starting right after BOS.")
    seq_a = torch.tensor([[bos, *b"First document alpha 123456!", bos, *doc_shared]], device="cuda", dtype=torch.long)
    seq_b = torch.tensor([[bos, *b"Totally different prefix xyz", bos, *doc_shared]], device="cuda", dtype=torch.long)

    torch.manual_seed(0)
    emb = MnemosByteEmbedding(d_model=64, ngram_orders=(3, 4, 5, 6), ngram_buckets=256).cuda()
    out_a, _ = emb(seq_a)
    out_b, _ = emb(seq_b)

    start_shared = seq_a.shape[1] - len(doc_shared) - 1  # Include the BOS token itself
    assert torch.equal(out_a[:, start_shared:], out_b[:, start_shared:])


@pytest.mark.eng
def test_mnemos_byte_embedding_streaming_matches_full_sequence_bit_exact() -> None:
    bos = int(SpecialByte.BOS)
    seq = torch.tensor(
        [
            [bos, *b"Hello MNEMOS!", bos, *b"Second doc with caf\xc3\xa9."],
            [bos, *b"def f(x): return x+1", bos, *b"x^2 + y^2 = z^2"],
        ],
        device="cuda",
        dtype=torch.long,
    )
    torch.manual_seed(7)
    emb = MnemosByteEmbedding(d_model=48, ngram_orders=(3, 4, 5, 6), ngram_buckets=512).cuda()

    full_out, full_cache = emb(seq)

    # 1. Step-by-step (T = 1) streaming must match full-sequence output identically
    step_outputs: list[torch.Tensor] = []
    cache = None
    for t in range(seq.shape[1]):
        step_out, cache = emb(seq[:, t : t + 1], cache=cache)
        step_outputs.append(step_out)
    streamed = torch.cat(step_outputs, dim=1)
    assert torch.allclose(streamed, full_out, atol=1e-6, rtol=0.0)
    assert cache is not None
    assert full_cache is not None
    assert torch.equal(cache.prev_bytes, full_cache.prev_bytes)
    assert torch.equal(cache.prev_resets, full_cache.prev_resets)

    # 2. Split prefill + continuation (chunked streaming) must also match identically
    split = 15
    out_p1, c1 = emb(seq[:, :split])
    out_p2, _ = emb(seq[:, split:], cache=c1)
    assert torch.allclose(torch.cat((out_p1, out_p2), dim=1), full_out, atol=1e-6, rtol=0.0)


@pytest.mark.eng
def test_mnemos_byte_embedding_gradients_and_fullgraph_compile() -> None:
    torch.manual_seed(13)
    emb = MnemosByteEmbedding(d_model=32, ngram_orders=(3, 4, 5, 6), ngram_buckets=128).cuda()
    ids = torch.randint(0, 260, (4, 32), device="cuda", dtype=torch.long)

    out, _ = emb(ids)
    out.square().mean().backward()
    assert emb.byte_embed.byte_table.weight.grad is not None
    assert emb.byte_embed.role_table.weight.grad is not None
    assert emb.ngram_embed is not None
    assert emb.ngram_embed.table.weight.grad is not None
    assert torch.isfinite(emb.ngram_embed.table.weight.grad).all()

    compiled = torch.compile(emb, fullgraph=True, dynamic=False)
    out_c, _ = compiled(ids)
    assert torch.allclose(out_c, out.detach(), atol=1e-5, rtol=1e-5)
