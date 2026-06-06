# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for BOSEOSFilter.

Regression tests for:
    https://github.com/vllm-project/vllm/issues/33873
    BGE-M3 /pooling with task=token_classify fails for short inputs
    because BOSEOSFilter.forward() called squeeze(-1) on the output,
    collapsing [n_tokens, 1] -> [n_tokens] and causing Pydantic to
    receive a flat list instead of list[list[float]].
"""

from collections.abc import Set

import torch

from vllm.model_executor.layers.pooler import PoolingParamsUpdate
from vllm.model_executor.layers.pooler.abstract import Pooler, PoolerOutput
from vllm.model_executor.layers.pooler.special import BOSEOSFilter
from vllm.pooling_params import PoolingParams
from vllm.tasks import PoolingTask
from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates

_BOS = 0
_EOS = 2
_HIDDEN = 8


class _FixedPooler(Pooler):
    def __init__(self, outputs: list[torch.Tensor]) -> None:
        super().__init__()
        self._outputs = outputs

    def get_supported_tasks(self) -> Set[PoolingTask]:
        return {"token_classify", "token_embed"}

    def get_pooling_updates(self, task: PoolingTask) -> PoolingParamsUpdate:
        return PoolingParamsUpdate()

    def forward(self, hidden_states, pooling_metadata) -> PoolerOutput:
        return list(self._outputs)


def _meta(token_ids_list: list[list[int]]) -> PoolingMetadata:
    prompt_lens = torch.tensor([len(ids) for ids in token_ids_list], dtype=torch.long)
    max_len = max(len(ids) for ids in token_ids_list)
    padded = [ids + [0] * (max_len - len(ids)) for ids in token_ids_list]
    token_ids_cpu = torch.tensor(padded, dtype=torch.long)
    params = [PoolingParams(task="token_classify") for _ in token_ids_list]
    states = [PoolingStates() for _ in token_ids_list]
    return PoolingMetadata(
        prompt_lens=prompt_lens,
        prompt_token_ids=None,
        prompt_token_ids_cpu=token_ids_cpu,
        pooling_params=params,
        pooling_states=states,
    )


def _run(
    token_ids_list: list[list[int]],
    raw_outputs: list[torch.Tensor],
) -> list[torch.Tensor]:
    filt = BOSEOSFilter(
        pooler=_FixedPooler(raw_outputs),
        bos_token_id=_BOS,
        eos_token_id=_EOS,
    )
    return filt(torch.zeros(1), _meta(token_ids_list))


class TestBOSEOSFilterTokenClassify:
    """Regression tests for issue #33873."""

    def test_short_input_shape_is_2d(self):
        ids = [_BOS, 1274, _EOS]
        raw = torch.tensor([[0.1], [0.28], [0.05]])
        result = _run([ids], [raw])
        assert result[0].dim() == 2, f"expected 2-D, got {result[0].shape}"
        assert result[0].shape == (1, 1)

    def test_short_input_tolist_is_nested(self):
        ids = [_BOS, 1274, _EOS]
        raw = torch.tensor([[0.1], [0.28], [0.05]])
        result = _run([ids], [raw])
        data = result[0].tolist()
        assert isinstance(data, list)
        assert isinstance(data[0], list), "inner must be list, not scalar"

    def test_normal_input_shape(self):
        ids = [_BOS, 100, 200, _EOS]
        raw = torch.tensor([[0.1], [0.28], [0.31], [0.05]])
        result = _run([ids], [raw])
        assert result[0].shape == (2, 1)

    def test_multi_label_shape_preserved(self):
        ids = [_BOS, 10, 20, 30, _EOS]
        raw = torch.randn(5, 9)
        result = _run([ids], [raw])
        assert result[0].shape == (3, 9)

    def test_batch_of_two_sequences(self):
        ids_a = [_BOS, 1274, _EOS]
        ids_b = [_BOS, 100, 200, _EOS]
        raw_a = torch.tensor([[0.1], [0.28], [0.05]])
        raw_b = torch.tensor([[0.1], [0.28], [0.31], [0.05]])
        result = _run([ids_a, ids_b], [raw_a, raw_b])
        assert result[0].shape == (1, 1)
        assert result[1].shape == (2, 1)


class TestBOSEOSFilterTokenEmbed:
    def test_embed_shape_preserved(self):
        ids = [_BOS, 10, 20, 30, _EOS]
        raw = torch.randn(5, _HIDDEN)
        result = _run([ids], [raw])
        assert result[0].shape == (3, _HIDDEN)

    def test_embed_values_match_slice(self):
        ids = [_BOS, 10, 20, _EOS]
        raw = torch.randn(4, _HIDDEN)
        result = _run([ids], [raw])
        assert torch.allclose(result[0], raw[1:-1])
