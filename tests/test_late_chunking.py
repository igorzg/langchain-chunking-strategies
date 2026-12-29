"""Regression test for late-chunking encoding of documents longer than the
model's position limit (the guide PDF overflows all-MiniLM-L6-v2's 512 tokens)."""

import re
import types

import numpy as np

from strategy_08_late_chunking.strategy import LateChunkingStrategy


class _Tensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr)

    def __getitem__(self, index):
        return _Tensor(self.arr[index])

    def numpy(self):
        return self.arr


class FakeTokenizer:
    """Word-level tokenizer: one token per whitespace-separated word."""

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True,
                 truncation=False, max_length=None, return_tensors=None):
        spans = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
        if add_special_tokens:
            spans = [(0, 0)] + spans + [(0, 0)]
        if truncation and max_length is not None:
            spans = spans[:max_length]
        out = {"input_ids": _Tensor([[0] * len(spans)])}
        if return_offsets_mapping:
            out["offset_mapping"] = _Tensor([spans]) if return_tensors == "pt" else spans
        return out


class FakeModel:
    def __init__(self, max_position_embeddings=8, dim=3):
        self.config = types.SimpleNamespace(max_position_embeddings=max_position_embeddings)
        self.dim = dim
        self.calls = 0

    def __call__(self, input_ids, **kwargs):
        self.calls += 1
        n_tokens = input_ids.arr.shape[-1]
        vectors = np.ones((1, n_tokens, self.dim), dtype=np.float32)
        return types.SimpleNamespace(last_hidden_state=_Tensor(vectors))


def test_encode_with_offsets_windows_documents_longer_than_the_position_limit():
    strategy = LateChunkingStrategy.__new__(LateChunkingStrategy)
    text = " ".join(f"word{i}" for i in range(40))
    tokenizer = FakeTokenizer()
    model = FakeModel(max_position_embeddings=8)

    offsets, vectors = strategy.encode_with_offsets(model, tokenizer, text)

    assert len(offsets) == 40
    assert vectors.shape == (40, 3)
    assert model.calls > 1  # one call per window
    assert offsets[0][0] == 0 and offsets[-1][1] == len(text)
    assert np.all(offsets[:, 1] > offsets[:, 0])  # special tokens dropped
    # offsets are in document coordinates, not window-local
    assert np.all(np.diff(offsets[:, 0]) > 0)


def test_encode_with_offsets_empty_text():
    strategy = LateChunkingStrategy.__new__(LateChunkingStrategy)
    offsets, vectors = strategy.encode_with_offsets(FakeModel(), FakeTokenizer(), "")
    assert offsets.shape == (0, 2)
    assert vectors.shape == (0, 0)
