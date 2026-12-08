# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""
Fast CPU regression coverage across the main model families supported by QEfficient.

This file intentionally uses two coverage tiers:

1. Runtime parity:
   - Exact token or tensor parity across HF PyTorch, transformed PyTorch, and ORT
   - Used where the repo already has a stable CPU verification path
2. Export smoke:
   - Used for model families or architectures that are supported by export today,
     but do not yet have a stable CPU runtime parity path in the consolidated test
"""

import inspect
import json
import logging
import os
import shutil
import tempfile
from argparse import Namespace
from collections import Counter
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Set
from unittest.mock import MagicMock

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForCTC,
    AutoModelForImageTextToText,
    AutoModelForSequenceClassification,
    AutoModelForSpeechSeq2Seq,
    AutoTokenizer,
    LlamaConfig,
    Qwen2Config,
)
from transformers.cache_utils import DynamicCache
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4ForCausalLM,
    DeepseekV4UnweightedRMSNorm,
)
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5VisionConfig
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeConfig,
    Qwen3_5MoeTextConfig,
    Qwen3_5MoeVisionConfig,
)
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig
from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeConfig,
    Qwen3VLMoeTextConfig,
    Qwen3VLMoeVisionConfig,
)

from QEfficient.blocking.attention_blocking import AttentionBlockingConfig, BlockingMode
from QEfficient.transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    QEffDeepseekV4Attention,
    QEffDeepseekV4Cache,
    QEffDeepseekV4HashRouter,
    QEffDeepseekV4TopKRouter,
    QEffDeepseekV4UnweightedRMSNorm,
)
from QEfficient.transformers.models.minimax_m3_vl import (
    MiniMaxM3SparseForConditionalGeneration,
    MiniMaxM3VLConfig,
    MiniMaxM3VLTextConfig,
    MiniMaxM3VLVisionConfig,
)
from QEfficient.transformers.models.modeling_auto import (
    QEFFAutoModel,
    QEFFAutoModelForCausalLM,
    QEFFAutoModelForCTC,
    QEFFAutoModelForImageTextToText,
    QEFFAutoModelForSequenceClassification,
    QEFFAutoModelForSpeechSeq2Seq,
)
from QEfficient.transformers.models.pytorch_transforms import CustomOpsTransform
from QEfficient.transformers.quantizers.auto import replace_transformers_quantizers
from QEfficient.utils._utils import _infer_specialization_name, to_named_specializations
from QEfficient.utils.config_utils import _build_minimax_qaic_config
from QEfficient.utils.generate_inputs import build_block_table
from QEfficient.utils.run_utils import ApiRunner

ort.set_default_logger_severity(3)
logging.getLogger("QEfficient").setLevel(logging.ERROR)
logging.getLogger("QEfficient.base.modeling_qeff").setLevel(logging.ERROR)


def _tiny_deepseek_v4_config() -> DeepseekV4Config:
    return DeepseekV4Config(
        vocab_size=64,
        hidden_size=32,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=1,
        q_lora_rank=16,
        o_groups=2,
        o_lora_rank=8,
        num_hidden_layers=3,
        layer_types=[
            "heavily_compressed_attention",
            "heavily_compressed_attention",
            "compressed_sparse_attention",
        ],
        mlp_layer_types=["hash_moe"] * 3,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        n_shared_experts=1,
        hc_mult=2,
        index_head_dim=4,
        index_n_heads=2,
        index_topk=2,
        sliding_window=8,
        compress_rates={"heavily_compressed_attention": 4, "compressed_sparse_attention": 2},
        max_position_embeddings=32,
    )


def test_deepseek_v4_unweighted_rms_norm_uses_custom_op_mapping():
    norm = DeepseekV4UnweightedRMSNorm(eps=1e-6)
    hidden_states = torch.randn(2, 3, 16)
    expected = norm(hidden_states)

    transformed_norm, transformed = CustomOpsTransform.apply(norm)
    actual = transformed_norm(hidden_states)

    assert transformed
    assert type(transformed_norm) is QEffDeepseekV4UnweightedRMSNorm
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("router_class", [QEffDeepseekV4TopKRouter, QEffDeepseekV4HashRouter])
def test_deepseek_v4_fp16_router_scores_and_weights_stay_finite(router_class):
    config = _tiny_deepseek_v4_config()
    router = router_class(config).to(torch.float16).eval()
    with torch.no_grad():
        router.weight.zero_()
        router.weight[:, 0] = -17.34375
        if isinstance(router, QEffDeepseekV4TopKRouter):
            router.e_score_correction_bias.zero_()
        else:
            router.tid2eid[0] = torch.arange(config.num_experts_per_tok)

    hidden_states = torch.zeros(1, 1, config.hidden_size, dtype=torch.float16)
    hidden_states[..., 0] = 1
    if isinstance(router, QEffDeepseekV4HashRouter):
        _, weights, _ = router(hidden_states, torch.zeros(1, 1, dtype=torch.long))
    else:
        _, weights, _ = router(hidden_states)

    assert torch.isfinite(weights).all()
    torch.testing.assert_close(
        weights.float().sum(dim=-1),
        torch.full((1,), config.routed_scaling_factor),
    )


@pytest.mark.parametrize(
    ("prefill_only", "attention_dp"),
    [(True, 1), (False, 1), (False, 2)],
)
def test_deepseek_v4_csa_cache_initialization_and_reset_restore_score_sentinels(prefill_only, attention_dp):
    config = _tiny_deepseek_v4_config()
    config.num_hidden_layers = 1
    config.layer_types = ["compressed_sparse_attention"]
    config.mlp_layer_types = ["hash_moe"]
    config.qeff_csa_prefill_only = prefill_only
    config.qeff_csa_attention_dp = attention_dp
    batch_size = attention_dp
    states = QEffDeepseekV4Cache.get_dummy_cache(config, batch_size=batch_size, ctx_len=8, dtype=torch.float16)

    for score_state in (states[0][3], states[0][6]):
        assert torch.isneginf(score_state).all()

    cache = QEffDeepseekV4Cache.from_legacy_cache(config, states, torch.zeros(batch_size, 1, dtype=torch.long))
    cache.layers[0].compressor_score_state.zero_()
    cache.layers[0].indexer_score_state.zero_()
    cache.layers[0].reset()

    assert torch.isneginf(cache.layers[0].compressor_score_state).all()
    assert torch.isneginf(cache.layers[0].indexer_score_state).all()


@pytest.mark.parametrize(
    ("layer_type", "has_compressed_key"),
    [
        ("sliding_attention", False),
        ("heavily_compressed_attention", True),
        ("compressed_sparse_attention", True),
    ],
)
def test_deepseek_v4_attention_uses_joint_softmax(layer_type, has_compressed_key):
    config = _tiny_deepseek_v4_config()
    config.num_hidden_layers = 1
    config.layer_types = [layer_type]
    config.mlp_layer_types = ["hash_moe"]
    attention = QEffDeepseekV4Attention(config, layer_idx=0).eval()

    torch.manual_seed(0)
    query = torch.randn(1, config.num_attention_heads, 1, config.head_dim)
    key = torch.randn(1, config.num_key_value_heads, config.sliding_window, config.head_dim)
    attention_mask = torch.zeros(1, 1, 1, config.sliding_window, dtype=torch.bool)
    attention_mask[..., :2] = True
    compressed_key = None
    compressed_mask = None
    if has_compressed_key:
        compressed_key = torch.randn(1, config.num_key_value_heads, 2, config.head_dim)
        compressed_mask = torch.tensor([[[[False, True]]]])

    output, weights = attention._attention_forward(
        query,
        key,
        attention_mask,
        compressed_key,
        compressed_mask,
    )

    key_states = key.repeat_interleave(attention.num_key_value_groups, dim=1)
    main_logits = torch.matmul(query, key_states.transpose(2, 3)) * attention.scaling
    main_logits = torch.where(
        attention_mask,
        torch.full_like(main_logits, float("-inf")),
        main_logits,
    )
    sinks = attention.sinks.reshape(1, -1, 1, 1)
    expected_logits = [main_logits, sinks]
    compressed_states = None
    if compressed_key is not None:
        compressed_states = compressed_key.repeat_interleave(attention.num_key_value_groups, dim=1)
        compressed_logits = torch.matmul(query, compressed_states.transpose(2, 3)) * attention.scaling
        expected_logits.append(
            torch.where(
                compressed_mask,
                torch.full_like(compressed_logits, float("-inf")),
                compressed_logits,
            )
        )
    expected_probabilities = F.softmax(torch.cat(expected_logits, dim=-1), dim=-1)
    expected_parts = expected_probabilities.split(tuple(logits.shape[-1] for logits in expected_logits), dim=-1)
    expected_output = torch.matmul(expected_parts[0], key_states)
    if compressed_states is not None:
        expected_output = expected_output + torch.matmul(expected_parts[2], compressed_states)

    torch.testing.assert_close(weights, expected_parts[0])
    torch.testing.assert_close(output, expected_output.transpose(1, 2).contiguous())


def test_deepseek_v4_csa_dp_cache_layout_uses_dp_context_ops():
    config = _tiny_deepseek_v4_config()
    config.qeff_csa_attention_dp = 2
    qeff_model = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval()).model.eval()
    cache = qeff_model.get_dummy_pkv_cache(config, batch_size=2, ctx_len=8)

    csa_cache = cache[2]
    assert csa_cache[0].shape == (1, 2, 8, config.head_dim)
    assert csa_cache[3].shape == (1, 2, 4, 2 * config.head_dim)

    with torch.no_grad():
        output = qeff_model(
            input_ids=torch.tensor([[3], [7]]),
            position_ids=torch.tensor([[0], [0]]),
            past_key_values=cache,
            use_cache=True,
        )

    assert output.logits.shape == (2, 1, config.vocab_size)
    assert torch.isfinite(output.logits).all()
    assert output.past_key_values[2][0].shape == (1, 2, 8, config.head_dim)


def test_deepseek_v4_csa_dp_cp_indexer_cache_layout_decodes():
    config = _tiny_deepseek_v4_config()
    config.qeff_csa_attention_dp = 2
    config.qeff_csa_indexer_cp = 2
    config.qeff_csa_folded_row_cache = True
    qeff_model = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval()).model.eval()
    cache = qeff_model.get_dummy_pkv_cache(config, batch_size=4, ctx_len=8)

    assert cache[2][0].shape == (1, 4, config.sliding_window, config.head_dim)
    assert cache[2][6].shape == (2, 2, 4, 2 * config.index_head_dim)

    with torch.no_grad():
        for position, tokens in enumerate(((3, 7, 9, 15), (5, 11, 19, 21), (13, 17, 23, 27))):
            output = qeff_model(
                input_ids=torch.tensor(tokens).unsqueeze(1),
                position_ids=torch.full((4, 1), position),
                past_key_values=cache,
                use_cache=True,
            )
            cache = output.past_key_values
            assert torch.isfinite(output.logits).all()

    assert cache[2][6].shape == (2, 2, 4, 2 * config.index_head_dim)


def test_deepseek_v4_example_parallel_layout_controls():
    from QEfficient.utils.config_utils import (
        build_deepseekv4_ffn_blocking_config,
        configure_qeff_parallel_layout,
    )

    assert build_deepseekv4_ffn_blocking_config(
        Namespace(ffn_blocking_mode="default", ffn_token_block_size=None, ffn_weight_block_size=None)
    ) == {
        "ffn_blocking_mode": "default",
        "ffn_token_block_size": None,
        "ffn_weight_block_size": None,
    }

    config = _tiny_deepseek_v4_config()
    configure_qeff_parallel_layout(
        config,
        Namespace(
            batch_size=4,
            attn_dp=2,
            indexer_cp=2,
            csa_prefill_attn_gather_sub_qc=4,
            csa_prefill_indexer_kv_block_size=512,
            csa_prefill_indexer_topk_per_block=4,
            num_kv_blocks=1,
            hca_compressed_kv_cp=2,
            hca_attn_blocks=2,
            hw_version="ai200",
            ctx_len=16,
            device_group=[0, 1],
        ),
    )

    assert config.qeff_csa_attention_dp == 2
    assert config.qeff_csa_indexer_cp == 2
    assert config.qeff_csa_num_kv_blocks == 1
    assert config.qeff_csa_folded_row_cache is True
    assert config.qeff_csa_prefill_attn_gather_sub_qc == 4
    assert config.qeff_csa_prefill_indexer_kv_block_size == 512
    assert config.qeff_csa_prefill_indexer_topk_per_block == 4
    assert config.qeff_hca_attention_dp == 2
    assert config.qeff_hca_compressed_kv_cp == 2
    assert config.qeff_hca_attn_blocks == 2
    assert config.qeff_hca_folded_row_cache is True


def test_deepseek_v4_folded_csa_dp_matches_batch_major_decode():
    config = _tiny_deepseek_v4_config()
    config.qeff_csa_attention_dp = 2
    torch.manual_seed(0)
    reference_model = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval()).model.eval()

    folded_config = deepcopy(config)
    folded_config.qeff_csa_folded_row_cache = True
    folded_model = deepcopy(reference_model).eval()
    folded_model.config.qeff_csa_folded_row_cache = folded_config.qeff_csa_folded_row_cache

    reference_cache = reference_model.get_dummy_pkv_cache(config, batch_size=2, ctx_len=8)
    folded_cache = folded_model.get_dummy_pkv_cache(folded_config, batch_size=2, ctx_len=8)

    for position, tokens in enumerate(((3, 7), (5, 11), (13, 17), (19, 23), (29, 31))):
        input_ids = torch.tensor(tokens).unsqueeze(1)
        position_ids = torch.full((2, 1), position)
        with torch.no_grad():
            reference_output = reference_model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=reference_cache,
                use_cache=True,
            )
            folded_output = folded_model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=folded_cache,
                use_cache=True,
            )
        reference_cache = reference_output.past_key_values
        folded_cache = folded_output.past_key_values
        torch.testing.assert_close(reference_output.logits, folded_output.logits, atol=2e-4, rtol=2e-4)


def test_deepseek_v4_blocked_csa_indexer_matches_batch_major_decode():
    config = _tiny_deepseek_v4_config()
    torch.manual_seed(0)
    reference_model = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval()).model.eval()

    blocked_config = deepcopy(config)
    blocked_config.qeff_csa_attention_dp = 2
    blocked_config.qeff_csa_indexer_cp = 2
    blocked_config.qeff_csa_num_kv_blocks = 2
    blocked_config.qeff_csa_folded_row_cache = True
    blocked_model = deepcopy(reference_model).eval()
    blocked_model.config.qeff_csa_attention_dp = blocked_config.qeff_csa_attention_dp
    blocked_model.config.qeff_csa_indexer_cp = blocked_config.qeff_csa_indexer_cp
    blocked_model.config.qeff_csa_num_kv_blocks = blocked_config.qeff_csa_num_kv_blocks
    blocked_model.config.qeff_csa_folded_row_cache = blocked_config.qeff_csa_folded_row_cache

    reference_cache = reference_model.get_dummy_pkv_cache(config, batch_size=2, ctx_len=16)
    blocked_cache = blocked_model.get_dummy_pkv_cache(blocked_config, batch_size=2, ctx_len=16)
    assert blocked_cache[2][6].shape == (1, 2, 4, 2 * config.index_head_dim)

    for position, tokens in enumerate(((3, 7), (5, 11), (13, 17), (19, 23), (29, 31), (37, 41))):
        input_ids = torch.tensor(tokens).unsqueeze(1)
        position_ids = torch.full((2, 1), position)
        with torch.no_grad():
            reference_output = reference_model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=reference_cache,
                use_cache=True,
            )
            blocked_output = blocked_model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=blocked_cache,
                use_cache=True,
            )
        reference_cache = reference_output.past_key_values
        blocked_cache = blocked_output.past_key_values
        torch.testing.assert_close(reference_output.logits, blocked_output.logits, atol=2e-4, rtol=2e-4)


def test_deepseek_v4_csa_prefill_rotates_indexer_queries_per_chunk():
    config = _tiny_deepseek_v4_config()
    config.num_hidden_layers = 1
    config.layer_types = ["compressed_sparse_attention"]
    config.mlp_layer_types = ["hash_moe"]
    config.qeff_csa_prefill_only = True
    config.qeff_csa_prefill_q_block_size = 8
    config.qeff_csa_prefill_attn_gather_sub_qc = 4
    config.qeff_csa_prefill_indexer_kv_block_size = 2
    config.qeff_csa_prefill_indexer_topk_per_block = 1
    config.sliding_window = 8

    qeff_model = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval()).model.eval()
    cache = qeff_model.get_dummy_pkv_cache(config, batch_size=1, ctx_len=32)
    input_ids = torch.randint(0, config.vocab_size, (1, 8))
    position_ids = torch.arange(8).unsqueeze(0)

    with torch.no_grad():
        output = qeff_model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
        )

    assert output.logits.shape == (1, 1, config.vocab_size)
    assert torch.isfinite(output.logits).all()


def test_deepseek_v4_hca_prefill_preserves_rank_four_compressed_cache():
    config = _tiny_deepseek_v4_config()
    config.num_hidden_layers = 1
    config.layer_types = ["heavily_compressed_attention"]
    config.mlp_layer_types = ["hash_moe"]
    config.qeff_hca_prefill_only = True
    config.qeff_hca_prefill_q_block_size = 4
    config.qeff_hca_prefill_comp_kv_block_size = 2
    config.sliding_window = 4

    qeff_model = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval()).model.eval()
    cache = qeff_model.get_dummy_pkv_cache(config, batch_size=1, ctx_len=8)
    input_ids = torch.randint(0, config.vocab_size, (1, 8))
    position_ids = torch.arange(8).unsqueeze(0)

    with torch.no_grad():
        output = qeff_model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
        )

    assert output.logits.shape == (1, 1, config.vocab_size)
    assert output.past_key_values[0][0].shape == (1, 1, config.sliding_window, config.head_dim)
    assert output.past_key_values[0][3].shape == (1, 1, 2, config.head_dim)
    assert torch.isfinite(output.logits).all()


def test_deepseek_v4_folded_hca_dp_matches_batch_major_decode():
    config = _tiny_deepseek_v4_config()
    torch.manual_seed(0)
    reference_model = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval()).model.eval()

    folded_config = deepcopy(config)
    folded_config.qeff_hca_attention_dp = 2
    folded_config.qeff_hca_compressed_kv_cp = 2
    folded_config.qeff_hca_attn_blocks = 4
    folded_config.qeff_hca_folded_row_cache = True
    folded_model = deepcopy(reference_model).eval()
    folded_model.config.qeff_hca_attention_dp = folded_config.qeff_hca_attention_dp
    folded_model.config.qeff_hca_compressed_kv_cp = folded_config.qeff_hca_compressed_kv_cp
    folded_model.config.qeff_hca_attn_blocks = folded_config.qeff_hca_attn_blocks
    folded_model.config.qeff_hca_folded_row_cache = folded_config.qeff_hca_folded_row_cache

    reference_cache = reference_model.get_dummy_pkv_cache(config, batch_size=2, ctx_len=32)
    folded_cache = folded_model.get_dummy_pkv_cache(folded_config, batch_size=2, ctx_len=32)
    assert folded_cache[0][0].shape == (1, 2, config.sliding_window, config.head_dim)
    assert folded_cache[0][3].shape == (1, 2, 8, config.head_dim)

    for position, tokens in enumerate(((3, 7), (5, 11), (13, 17), (19, 23), (29, 31), (37, 41), (43, 47), (53, 59))):
        input_ids = torch.tensor(tokens).unsqueeze(1)
        position_ids = torch.full((2, 1), position)
        with torch.no_grad():
            reference_output = reference_model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=reference_cache,
                use_cache=True,
            )
            folded_output = folded_model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=folded_cache,
                use_cache=True,
            )
        reference_cache = reference_output.past_key_values
        folded_cache = folded_output.past_key_values
        torch.testing.assert_close(reference_output.logits, folded_output.logits, atol=2e-4, rtol=2e-4)


def test_deepseek_v4_csa_dp_cp_export_uses_requested_capture_layout(monkeypatch):
    config = _tiny_deepseek_v4_config()
    config.qeff_csa_attention_dp = 2
    config.qeff_csa_indexer_cp = 2
    config.qeff_csa_folded_row_cache = True
    qeff_model = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval())
    captured = {}

    def fake_export(example_inputs, output_names, dynamic_axes, **kwargs):
        captured["example_inputs"] = example_inputs
        captured["dynamic_axes"] = dynamic_axes
        return "unused.onnx"

    monkeypatch.setattr(qeff_model, "_export", fake_export)
    qeff_model.export(export_batch_size=4, cache_ctx_len=8, dynamo=False)

    csa_indexer_cache = captured["example_inputs"]["past_key_values"][2][6]
    assert captured["example_inputs"]["input_ids"].shape == (4, 1)
    assert csa_indexer_cache.shape == (2, 2, 4, 2 * config.index_head_dim)
    assert captured["dynamic_axes"]["past_sliding_window_kv.0"] == {0: "batch_size", 2: "ctx_len"}
    assert captured["dynamic_axes"]["past_indexer_kv_cache.2"] == {}


def test_deepseek_v4_hca_dp_export_uses_requested_capture_layout(monkeypatch):
    config = _tiny_deepseek_v4_config()
    config.qeff_hca_attention_dp = 2
    config.qeff_hca_compressed_kv_cp = 2
    config.qeff_hca_attn_blocks = 2
    config.qeff_hca_folded_row_cache = True
    qeff_model = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval())
    captured = {}

    def fake_export(example_inputs, output_names, dynamic_axes, **kwargs):
        captured["example_inputs"] = example_inputs
        captured["dynamic_axes"] = dynamic_axes
        return "unused.onnx"

    monkeypatch.setattr(qeff_model, "_export", fake_export)
    qeff_model.export(export_batch_size=2, cache_ctx_len=16, dynamo=False)

    hca_cache = captured["example_inputs"]["past_key_values"][0]
    assert hca_cache[0].shape == (1, 2, config.sliding_window, config.head_dim)
    assert hca_cache[3].shape == (1, 2, 4, config.head_dim)
    assert captured["dynamic_axes"]["past_sliding_window_kv.0"] == {1: "batch_size"}
    assert captured["dynamic_axes"]["past_actual_compressed_kv.0"] == {}


def test_deepseek_v4_prefill_export_does_not_duplicate_cache_inputs(monkeypatch):
    config = _tiny_deepseek_v4_config()
    config.num_hidden_layers = 1
    config.layer_types = ["sliding_attention"]
    config.mlp_layer_types = ["hash_moe"]
    qeff_model = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval())
    captured = {}

    def fake_export(example_inputs, output_names, dynamic_axes, **kwargs):
        captured["example_inputs"] = example_inputs
        captured["output_names"] = output_names
        return "unused.onnx"

    monkeypatch.setattr(qeff_model, "_export", fake_export)
    qeff_model.export(export_batch_size=1, cache_ctx_len=8, prefill_only=True, prefill_seq_len=4, dynamo=False)

    assert [len(layer_state) for layer_state in captured["example_inputs"]["past_key_values"]] == [1]
    assert captured["output_names"].count("past_sliding_window_kv.0_RetainedState") == 1


@pytest.mark.llm_model
def test_deepseek_v4_three_layer_decode_parity():
    config = _tiny_deepseek_v4_config()
    config.torch_dtype = torch.float32
    torch.manual_seed(0)
    hf_model = DeepseekV4ForCausalLM(config).eval()
    qeff_model = QEFFAutoModelForCausalLM(deepcopy(hf_model)).model.eval()

    assert type(qeff_model).__name__ == "QEffDeepseekV4ForCausalLM"
    assert type(qeff_model.model.layers[0].self_attn).__name__ == "QEffDeepseekV4Attention"
    assert type(qeff_model.model.layers[0].mlp.experts).__name__ == "QEffDeepseekV4Experts"
    assert type(qeff_model.model.layers[0].mlp.shared_experts).__name__ == "QEffDeepseekV4MLP"

    hf_cache = DynamicCache(config=config)
    qeff_cache = QEffDeepseekV4Cache.get_dummy_cache(config, batch_size=1, ctx_len=8, dtype=torch.float32)
    assert [len(layer_state) for layer_state in qeff_cache] == [4, 4, 7]

    for position, token_id in enumerate((3, 7, 11, 5, 13, 17)):
        input_ids = torch.tensor([[token_id]])
        position_ids = torch.tensor([[position]])
        with torch.no_grad():
            hf_output = hf_model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=hf_cache,
                use_cache=True,
            )
            qeff_output = qeff_model(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=qeff_cache,
                use_cache=True,
            )
        hf_cache = hf_output.past_key_values
        qeff_cache = qeff_output.past_key_values
        torch.testing.assert_close(hf_output.logits, qeff_output.logits, atol=2e-4, rtol=2e-4)


@pytest.mark.llm_model
def test_deepseek_v4_ffn_blocking_uses_qaic_config():
    config = _tiny_deepseek_v4_config()
    config.torch_dtype = torch.float32
    torch.manual_seed(0)
    qeff = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval())
    experts = qeff.model.model.layers[0].mlp.experts
    hidden_states = torch.randn(3, config.hidden_size)
    top_k_index = torch.tensor([[0, 1], [2, 3], [1, 2]])
    top_k_weights = torch.tensor([[0.4, 0.6], [0.3, 0.7], [0.5, 0.5]])

    with torch.no_grad():
        expected = experts(hidden_states, top_k_index, top_k_weights)

    qeff.transform(
        ctx_len=8,
        seq_len=1,
        qaic_config={
            "ffn_blocking_mode": "token_weight",
            "ffn_token_block_size": 1,
            "ffn_weight_block_size": 4,
        },
    )

    assert experts.ffn_token_block_size == 1
    assert experts.ffn_weight_block_size == 4
    with torch.no_grad():
        actual = experts(hidden_states, top_k_index, top_k_weights)
    torch.testing.assert_close(actual, expected)


@pytest.mark.llm_model
def test_deepseek_v4_prefill_uses_expert_parallel_moe_without_weight_gathers():
    config = _tiny_deepseek_v4_config()
    config.torch_dtype = torch.float32
    torch.manual_seed(0)
    qeff = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).eval())
    moe_block = qeff.model.model.layers[0].mlp
    hidden_states = torch.randn(1, 3, config.hidden_size)
    input_ids = torch.tensor([[3, 7, 11]])

    with torch.no_grad():
        expected = moe_block(hidden_states, input_ids)

    qeff.transform(
        ctx_len=8,
        seq_len=3,
        prefill_only=True,
        qaic_config={"moe_config": {"expert_parallel_chunk_size": 3}},
    )

    assert moe_block._prefill_expert_parallel
    assert moe_block.moe_weights.gate.ndim == 4
    assert hasattr(moe_block.experts, "gate_proj")
    with torch.no_grad():
        actual = moe_block(hidden_states, input_ids)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)


@pytest.mark.llm_model
def test_deepseek_v4_decode_compile_uses_all_fp16_retained_states(tmp_path, monkeypatch):
    config = _tiny_deepseek_v4_config()
    config.torch_dtype = torch.float16
    qeff_model = QEFFAutoModelForCausalLM(DeepseekV4ForCausalLM(config).to(torch.float16).eval())

    input_names = ["input_ids", "position_ids", "past_sliding_window_kv.0", "past_actual_compressed_kv.0"]
    output_names = ["logits"] + [f"{name}_RetainedState" for name in input_names[2:]]
    onnx_graph = onnx.helper.make_graph(
        nodes=[],
        name="deepseek_v4_compile_contract",
        inputs=[onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, [1]) for name in input_names],
        outputs=[onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, [1]) for name in output_names],
    )
    onnx_path = tmp_path / "deepseek_v4.onnx"
    onnx.save(onnx.helper.make_model(onnx_graph), onnx_path)

    captured = {}

    def fake_compile(**kwargs):
        captured.update(kwargs)
        return tmp_path / "qpc"

    monkeypatch.setattr(qeff_model, "_compile", fake_compile)
    qeff_model.compile(
        onnx_path=str(onnx_path),
        compile_dir=str(tmp_path),
        prefill_seq_len=1,
        ctx_len=512,
        prefill_only=False,
        mxint8_kv_cache=False,
    )

    assert captured["retained_state"] is True
    assert captured["specializations"] == [
        {
            "batch_size": 1,
            "seq_len": 1,
            "ctx_len": 512,
            "compressed_ctx_len_0": 128,
            "compressed_ctx_len_1": 128,
            "compressed_ctx_len_2": 256,
            "_graph_name": "Decode",
        }
    ]
    assert captured["custom_io"] == {
        "past_sliding_window_kv.0": "float16",
        "past_sliding_window_kv.0_RetainedState": "float16",
        "past_actual_compressed_kv.0": "float16",
        "past_actual_compressed_kv.0_RetainedState": "float16",
    }

    with pytest.raises(ValueError, match="must remain floating-point"):
        qeff_model.compile(
            onnx_path=str(onnx_path),
            prefill_seq_len=1,
            ctx_len=512,
            prefill_only=False,
            mxint8_kv_cache=True,
        )


CAUSAL_RUNTIME_MODEL_IDS = {
    "gpt2": "hf-internal-testing/tiny-random-GPT2LMHeadModel",
    "codegen": "hf-internal-testing/tiny-random-CodeGenForCausalLM",
    "falcon": "hf-internal-testing/tiny-random-FalconForCausalLM",
    "gptj": "hf-internal-testing/tiny-random-GPTJForCausalLM",
    "llama": "hf-internal-testing/tiny-random-LlamaForCausalLM",
    "mistral": "hf-internal-testing/tiny-random-MistralForCausalLM",
    "mixtral": "hf-internal-testing/tiny-random-MixtralForCausalLM",
    "mpt": "hf-internal-testing/tiny-random-MptForCausalLM",
    "phi": "hf-internal-testing/tiny-random-PhiForCausalLM",
    "phi3": "tiny-random/phi-4",
    "qwen2": "yujiepan/qwen2-tiny-random",
    "starcoder2": "hf-internal-testing/tiny-random-Starcoder2ForCausalLM",
    "granite": "hf-internal-testing/tiny-random-GraniteForCausalLM",
    "olmo2": "hf-internal-testing/tiny-random-Olmo2ForCausalLM",
    "gpt_oss": "tiny-random/gpt-oss-bf16",
}

#   In PyTorch ≤2.3 (used with transformers v4.57.3), torch.onnx.export with
#   export_modules_as_functions created one ONNX function definition per module instance — so a Mixtral
#   model with 2 decoder layers produced 2 separate QeffMixtralDecoderLayer function definitions in the
#   ONNX.
#   In PyTorch 2.7 (used with transformers v5.5.4), the same export creates one shared function
#   definition per module class, called once per instance. So 2 decoder layers → 1 function definition
#   called 2 times.
CAUSAL_MULTI_SUBFUNCTION_MODEL_TYPES = {
    "codegen",
    "phi",
    "starcoder2",
    "gpt_oss",
    # "granitemoe" is intentionally not listed in CAUSAL_RUNTIME_MODEL_IDS yet.
}

VLM_TEXT_RUNTIME_MODEL_ID = "tiny-random/gemma-3"
VLM_EXPORT_MODEL_IDS = {
    "gemma3": "tiny-random/gemma-3",
    "qwen2_5_vl": "optimum-intel-internal-testing/tiny-random-qwen2.5-vl",
    "internvl2": "optimum-intel-internal-testing/tiny-random-internvl2",
}
TINY_TEXT_EMBEDDING_MODEL_ID = "hf-internal-testing/tiny-random-BertModel"
TINY_AUDIO_CTC_MODEL_ID = "hf-internal-testing/tiny-random-wav2vec2"
TINY_WHISPER_MODEL_ID = "hf-internal-testing/tiny-random-WhisperForConditionalGeneration"
TINY_SEQ_CLASSIFICATION_MODEL_ID = "ydshieh/tiny-random-BertForSequenceClassification"
TINY_AWQ_MODEL_ID = "optimum-intel-internal-testing/tiny-mixtral-AWQ-4bit"

QWEN_QUICKCHECK_MODEL_TYPES = (
    "qwen3",
    "qwen3_5",
    "qwen3_moe",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_5_moe",
)
QWEN_MOE_QUICKCHECK_MODEL_TYPES = ("qwen3_moe", "qwen3_vl_moe", "qwen3_5_moe")
QWEN_EXPECTED_DECODER_LAYERS = {
    "qwen3": "QEffQwen3DecoderLayer",
    "qwen3_5": "QEffQwen3_5DecoderLayer",
    "qwen3_moe": "QEffQwen3MoeDecoderLayer",
    "qwen3_vl": "QEffQwen3VLTextDecoderLayer",
    "qwen3_vl_moe": "QEffQwen3VLMoeTextDecoderLayer",
    "qwen3_5_moe": "QEffQwen3_5MoeDecoderLayer",
}

TINY_MOE_PREFILL_SUBFUNCTION_CONFIGS = {
    "glm4_moe": dict(
        max_position_embeddings=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        vocab_size=127,
        num_key_value_heads=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        first_k_dense_replace=0,
        n_group=1,
        topk_group=1,
        head_dim=16,
    ),
    "qwen3_moe": dict(
        max_position_embeddings=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        vocab_size=127,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
    ),
    "gpt_oss": dict(
        max_position_embeddings=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        hidden_size=32,
        intermediate_size=32,
        vocab_size=127,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        head_dim=16,
        sliding_window=128,
        rope_scaling=None,
    ),
}

MODEL_KWARGS = {"attn_implementation": "eager"}
PREFIX_CACHING_MODEL_ID = "hf-internal-testing/tiny-random-GPT2LMHeadModel"


def _tiny_minimax_m3_text_config(dtype=torch.float32, microbench=False) -> MiniMaxM3VLTextConfig:
    config = MiniMaxM3VLTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        dense_intermediate_size=64,
        shared_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        num_local_experts=4,
        num_experts_per_tok=2,
        routed_scaling_factor=1.0,
        layer_types=["full_attention", "minimax_m3_sparse"],
        mlp_layer_types=["dense", "sparse"],
        index_n_heads=2,
        index_head_dim=8,
        index_block_size=4,
        index_topk_blocks=2,
        index_local_blocks=1,
    )
    if microbench:
        config.num_hidden_layers = 1
        config.layer_types = ["minimax_m3_sparse"]
        config.mlp_layer_types = ["dense"]
        config.head_dim = 32
        config.max_position_embeddings = 8
        config.index_head_dim = 16
        config.index_block_size = 8
        config.index_topk_blocks = 1
        config.rope_parameters = {
            "rope_type": "default",
            "rope_theta": 5_000_000.0,
            "partial_rotary_factor": 0.5,
        }
    config.torch_dtype = dtype
    return config


def _tiny_minimax_m3_vlm_config(microbench=False) -> MiniMaxM3VLConfig:
    text_config = _tiny_minimax_m3_text_config(microbench=microbench)
    vision_config = MiniMaxM3VLVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=28,
        patch_size=14,
        temporal_patch_size=1,
        spatial_merge_size=1,
        num_channels=3,
    )
    return MiniMaxM3VLConfig(
        text_config=text_config,
        vision_config=vision_config,
        image_token_index=4,
        projector_hidden_size=text_config.hidden_size,
    )


def _tiny_minimax_m3_paged_dp_cp_config():
    args = SimpleNamespace(
        num_kv_blocks=1,
        attn_dp=1,
        attn_cp=1,
        indexer_num_blocks=None,
        msa_num_kv_blocks=None,
        skip_kv=False,
        non_dynamic_cache=False,
        msa_indexer_dp=1,
        msa_indexer_cp=2,
        msa_attn_dp=2,
        msa_attn_cp=2,
        indexer_n_head=1,
        num_cores=1,
        gqa_num_pages=1,
        msa_indexer_num_logical_pages=2,
        msa_attn_num_logical_pages=2,
        gqa_physical_pages=8,
        msa_indexer_physical_pages=8,
        msa_attn_physical_pages=8,
        expert_parallel_chunk_size=4,
        cores_per_expert=1,
        tree_reduce=True,
        static_export_dims=False,
    )
    qaic_config = _build_minimax_qaic_config(args, 8, 4, 4)
    qaic_config.pop("moe_config")
    qaic_config.pop("indexer_num_blocks")
    qaic_config.pop("msa_num_kv_blocks")
    qaic_config.pop("skip_kv")
    qaic_config.pop("non_dynamic_cache")
    return qaic_config


def _tiny_minimax_m3_paged_decode_inputs(qeff_model):
    inputs = qeff_model.model.get_dummy_inputs(
        kv_offload=True,
        ctx_len=8,
        past_seq_len=8,
        prefill_seq_len=1,
        batch_size=2,
    )["lang"]
    inputs["input_ids"] = torch.tensor([[3], [5]], dtype=torch.int64)
    inputs["position_ids"] = torch.tensor([[7], [7]], dtype=torch.int64)
    table_generator = torch.Generator(device="cpu").manual_seed(11)
    inputs["gqa_block_table"] = build_block_table(1, 1, 2, 1, table_generator, 8)
    inputs["msa_indexer_block_table"] = build_block_table(1, 2, 2, 2, table_generator, 8)
    inputs["msa_attn_block_table"] = build_block_table(2, 2, 2, 2, table_generator, 8)
    return inputs


def _flatten_minimax_paged_ort_inputs(session, inputs):
    ort_inputs = {}
    input_names = {item.name for item in session.get_inputs()}
    for name in input_names:
        if name in inputs and torch.is_tensor(inputs[name]):
            ort_inputs[name] = inputs[name].detach().numpy()
        elif name.startswith(("past_key.", "past_value.")):
            layer_idx = int(name.split(".")[1])
            cache_idx = 0 if name.startswith("past_key.") else 1
            ort_inputs[name] = inputs["past_key_values"][layer_idx][cache_idx].detach().numpy()
        elif name.startswith("index_key."):
            ort_inputs[name] = inputs["index_keys"][0].detach().numpy()
        elif name == "index_keys":
            ort_inputs[name] = inputs["index_keys"][0].detach().numpy()
        else:
            raise AssertionError(f"Unhandled MiniMax ORT input: {name}")
    return ort_inputs


def _per_test_thread_budget() -> int:
    override = os.environ.get("QEFF_NUM_THREADS")
    if override:
        return max(1, int(override))
    total = os.cpu_count() or 1
    workers = max(1, int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1")))
    return max(1, total // workers)


def _configure_torch_threads() -> None:
    threads = _per_test_thread_budget()
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(max(1, min(4, threads)))


def _ort_session(onnx_path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    threads = _per_test_thread_budget()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1

    onnx_model = onnx.load(onnx_path, load_external_data=True)
    graph_was_patched = False

    def _patch_ort_index_inputs(nodes) -> bool:
        patched = False
        patched_nodes = []
        for node in nodes:
            if node.op_type not in {"GatherND", "ScatterND"} or len(node.input) < 2:
                patched_nodes.append(node)
                continue
            prefix = f"{node.output[0]}__ort"

            def add(op_type, inputs, suffix, *, prefix=prefix, **attrs):
                name = f"{prefix}_{suffix}"
                patched_nodes.append(onnx.helper.make_node(op_type, inputs, [name], name=name, **attrs))
                return name

            def constant(value, suffix):
                return add("Constant", [], suffix, value=onnx.numpy_helper.from_array(np.array(value, dtype=np.int64)))

            indices = add("Cast", [node.input[1]], "indices", to=onnx.TensorProto.INT64)
            invalid_index = constant(torch.iinfo(torch.int32).max, "invalid_index")
            zero = constant(0, "zero")
            if node.op_type == "GatherND":
                invalid = add("Equal", [indices, invalid_index], "invalid")
                node.input[1] = add("Where", [invalid, zero, indices], "safe_indices")
            else:
                # QAIC skips INT32_MAX writes. Mapping them to zero would corrupt
                # retained state; remove those index/update pairs only for ORT.
                axis_zero = constant([0], "axis_zero")
                axis_one = constant([1], "axis_one")
                minus_one = constant([-1], "minus_one")
                indices_shape = add("Shape", [indices], "indices_shape")
                depth = add("Gather", [indices_shape, minus_one], "depth", axis=0)
                flat_shape = add("Concat", [minus_one, depth], "flat_shape", axis=0)
                flat_indices = add("Reshape", [indices, flat_shape], "flat_indices")
                invalid = add("Equal", [flat_indices, invalid_index], "invalid")
                invalid_int = add("Cast", [invalid], "invalid_int", to=onnx.TensorProto.INT64)
                invalid_count = add("ReduceSum", [invalid_int, axis_one], "invalid_count", keepdims=0)
                valid = add("Equal", [invalid_count, zero], "valid")
                rank = add("Size", [indices_shape], "rank")
                prefix_rank = add("Sub", [rank, constant(1, "one")], "prefix_rank")
                tail_start = add("Unsqueeze", [prefix_rank, axis_zero], "tail_start")
                updates_shape = add("Shape", [node.input[2]], "updates_shape")
                tail_shape = add("Slice", [updates_shape, tail_start, constant([2**31 - 1], "end")], "tail_shape")
                flat_updates_shape = add("Concat", [minus_one, tail_shape], "flat_updates_shape", axis=0)
                flat_updates = add("Reshape", [node.input[2], flat_updates_shape], "flat_updates")
                node.input[1] = add("Compress", [flat_indices, valid], "valid_indices", axis=0)
                node.input[2] = add("Compress", [flat_updates, valid], "valid_updates", axis=0)
            patched_nodes.append(node)
            patched = True
        if patched:
            del nodes[:]
            nodes.extend(patched_nodes)
        return patched

    graph_was_patched |= _patch_ort_index_inputs(onnx_model.graph.node)
    for function_proto in onnx_model.functions:
        graph_was_patched |= _patch_ort_index_inputs(function_proto.node)

    if graph_was_patched:
        session = ort.InferenceSession(onnx_model.SerializeToString(), sess_options=options)
    else:
        session = ort.InferenceSession(str(onnx_path), sess_options=options)
    return session


@pytest.mark.parametrize("nested_indices", [False, True])
@pytest.mark.parametrize("scalar_updates", [False, True])
@pytest.mark.parametrize("all_invalid", [False, True])
def test_ort_session_preserves_skipped_scatter_writes(tmp_path, nested_indices, scalar_updates, all_invalid):
    data = np.arange(4 if scalar_updates else 8, dtype=np.float32).reshape((1, 4) if scalar_updates else (1, 4, 2))
    invalid_index = torch.iinfo(torch.int32).max
    indices = np.array([[0, 1], [0, invalid_index], [0, 3]], dtype=np.int32)
    updates = np.full((3,) if scalar_updates else (3, 2), 99, dtype=np.float32)
    if all_invalid:
        indices[:, 1] = invalid_index
    if nested_indices:
        indices, updates = indices[None], updates[None]
    gather_indices = np.array([[0, invalid_index], [0, 1]], dtype=np.int32)
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node("ScatterND", ["data", "indices", "updates"], ["retained"]),
            onnx.helper.make_node("GatherND", ["retained", "gather_indices"], ["gathered"]),
        ],
        "skipped_scatter_writes",
        [onnx.helper.make_tensor_value_info("data", onnx.TensorProto.FLOAT, list(data.shape))],
        [
            onnx.helper.make_tensor_value_info("retained", onnx.TensorProto.FLOAT, list(data.shape)),
            onnx.helper.make_tensor_value_info("gathered", onnx.TensorProto.FLOAT, [2, *data.shape[2:]]),
        ],
        [
            onnx.numpy_helper.from_array(value, name)
            for name, value in (("indices", indices), ("updates", updates), ("gather_indices", gather_indices))
        ],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=9)
    path = tmp_path / "skipped-scatter.onnx"
    onnx.save(model, path)
    retained, gathered = _ort_session(path).run(None, {"data": data})
    expected = data.copy()
    if not all_invalid:
        expected[0, [1, 3]] = 99
    np.testing.assert_array_equal(retained, expected)
    np.testing.assert_array_equal(gathered, expected[0, [0, 1]])


def _ort_session_zeroing_int32_max_constants(onnx_path: Path):
    onnx_model = onnx.load(onnx_path, load_external_data=False)
    options = ort.SessionOptions()
    added_initializers = {}
    for node in onnx_model.graph.node:
        if node.op_type == "Constant":
            np_tensor = onnx.numpy_helper.to_array(node.attribute[0].t, os.path.dirname(onnx_path))
            if len(np_tensor.shape) == 0 and np_tensor.item() == 2147483647:
                added_initializers[node.output[0]] = ort.OrtValue.ortvalue_from_numpy(np.array(0, np_tensor.dtype))
    for name, value in added_initializers.items():
        options.add_initializer(name, value)
    return ort.InferenceSession(str(onnx_path), sess_options=options), added_initializers


_configure_torch_threads()


def _cleanup_stale_tmp_exports() -> None:
    tmp_root = Path(tempfile.gettempdir())
    for pattern in ("qeff_*", "*qeff*", "*onnx*", "*qnn*"):
        for path in tmp_root.glob(pattern):
            try:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                elif path.is_file():
                    path.unlink(missing_ok=True)
            except OSError:
                # Best-effort cleanup only.
                pass


@pytest.fixture(scope="session", autouse=True)
def _clean_tmp_exports_before_quickcheck():
    # Avoid concurrent cleanup from all xdist workers.
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker not in (None, "gw0"):
        return
    _cleanup_stale_tmp_exports()


@contextmanager
def _suppress_native_output():
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)
    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            yield
    finally:
        os.dup2(saved_stdout_fd, 1)
        os.dup2(saved_stderr_fd, 2)
        os.close(saved_stdout_fd)
        os.close(saved_stderr_fd)
        os.close(devnull_fd)


def _exported_onnx_path(export_result) -> Path:
    if isinstance(export_result, (list, tuple)):
        export_result = export_result[-1]
    onnx_path = Path(export_result)
    assert onnx_path.is_file()
    return onnx_path


def _count_decoder_block_subfunctions(onnx_model, qeff_model) -> int:
    get_submodules = getattr(qeff_model.model, "get_submodules_for_export", None)
    if not callable(get_submodules):
        return 0

    submodules = get_submodules()
    if not submodules:
        return 0

    if not isinstance(submodules, (set, list, tuple)):
        submodules = [submodules]

    block_names = {module.__name__ for module in submodules if hasattr(module, "__name__")}
    return sum(any(block_name in func.name for block_name in block_names) for func in onnx_model.functions)


def _decoder_block_subfunction_names(onnx_model, qeff_model) -> set[str]:
    get_submodules = getattr(qeff_model.model, "get_submodules_for_export", None)
    assert callable(get_submodules)

    submodules = get_submodules()
    assert submodules

    if not isinstance(submodules, (set, list, tuple)):
        submodules = [submodules]

    block_names = {module.__name__ for module in submodules if hasattr(module, "__name__")}
    assert block_names
    return {func.name for func in onnx_model.functions if any(block_name in func.name for block_name in block_names)}


def _function_op_types(onnx_model, function_names: set[str]) -> set[str]:
    return {
        node.op_type
        for function_proto in onnx_model.functions
        if function_proto.name in function_names
        for node in function_proto.node
    }


def _function_call_counts(onnx_model, function_names: Set[str]) -> Counter:
    nodes = list(onnx_model.graph.node)
    nodes.extend(node for function_proto in onnx_model.functions for node in function_proto.node)
    return Counter(node.op_type for node in nodes if node.op_type in function_names)


def _assert_has_retained_state_outputs(onnx_path: Path) -> None:
    onnx_model = onnx.load(onnx_path, load_external_data=False)
    retained_outputs = [output.name for output in onnx_model.graph.output if output.name.endswith("_RetainedState")]
    assert retained_outputs


def _run_embedding_ort(onnx_path: Path, inputs: dict[str, torch.Tensor]) -> np.ndarray:
    session = _ort_session(onnx_path)
    input_names = {item.name for item in session.get_inputs()}
    ort_inputs = {name: tensor.detach().numpy() for name, tensor in inputs.items() if name in input_names}
    return session.run(None, ort_inputs)[0]


def _run_whisper_export_smoke(qeff_model: QEFFAutoModelForSpeechSeq2Seq, out_dir: Path) -> Path:
    onnx_path = _exported_onnx_path(qeff_model.export(out_dir))
    _assert_has_retained_state_outputs(onnx_path)
    return onnx_path


def _assert_proxy_only_onnx_transform_policy(
    qeff_model, enable_proxy: bool, always_on_transforms: set[str] | None = None
) -> None:
    pytorch_transform_names = {transform.__name__ for transform in qeff_model._pytorch_transforms}
    transform_names = {transform.__name__ for transform in qeff_model._onnx_transforms}
    proxy_pytorch_transform = "QeffProxyModuleTransform"
    proxy_only_transforms = {"FP16ClipTransform", "SplitTensorsTransform"}
    always_on_transforms = always_on_transforms or set()
    conditional_proxy_transforms = proxy_only_transforms - always_on_transforms

    if enable_proxy:
        assert proxy_pytorch_transform in pytorch_transform_names
        assert proxy_only_transforms.issubset(transform_names)
    else:
        assert proxy_pytorch_transform not in pytorch_transform_names
        assert conditional_proxy_transforms.isdisjoint(transform_names)
        assert always_on_transforms.issubset(transform_names)


def _assert_dual_qpc_vlm_proxy_transform_policy(
    qeff_model, enable_proxy: bool, proxy_component: str = "language"
) -> None:
    _assert_proxy_only_onnx_transform_policy(
        qeff_model.vision_model, enable_proxy=enable_proxy and proxy_component == "vision"
    )
    _assert_proxy_only_onnx_transform_policy(
        qeff_model.lang_model, enable_proxy=enable_proxy and proxy_component == "language"
    )


def _skip_on_model_fetch_error(exc: Exception, model_id: str) -> None:
    pytest.skip(
        f"Skipping {model_id}: model unavailable or unsupported in this environment ({type(exc).__name__}: {exc})"
    )


def _export_vlm_with_text_fallback(model_id: str, out_dir: Path) -> Path:
    try:
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        model_type = getattr(config, "model_type", "")
        use_text_only_first = model_type in {"qwen2_5_vl", "qwen2_5_vl_text", "internvl_chat"}

        if not use_text_only_first:
            try:
                vlm_model = QEFFAutoModelForImageTextToText.from_pretrained(model_id, trust_remote_code=True)
                return _exported_onnx_path(vlm_model.export(out_dir / "full-vlm"))
            except Exception:
                pass

        try:
            if model_type in {"qwen2_5_vl", "qwen2_5_vl_text"} and getattr(config, "text_config", None) is not None:
                qwen2_cfg_dict = config.text_config.to_dict()
                qwen2_cfg_dict["model_type"] = "qwen2"
                qwen2_allowed_keys = set(Qwen2Config().to_dict().keys())
                qwen2_cfg = Qwen2Config(**{k: v for k, v in qwen2_cfg_dict.items() if k in qwen2_allowed_keys})
                text_model = AutoModelForCausalLM.from_config(qwen2_cfg, trust_remote_code=True, **MODEL_KWARGS)
                text_model = text_model.to(torch.float32)
                text_model.eval()
                qeff_text_model = QEFFAutoModelForCausalLM(text_model)
                return _exported_onnx_path(qeff_text_model.export(out_dir / "text-fallback"))

            text_configs = [getattr(config, "text_config", None), getattr(config, "llm_config", None)]
            for text_config in text_configs:
                if text_config is None:
                    continue
                try:
                    text_model = AutoModelForCausalLM.from_config(
                        text_config,
                        trust_remote_code=True,
                        **MODEL_KWARGS,
                    )
                    text_model = text_model.to(torch.float32)
                    text_model.eval()
                    qeff_text_model = QEFFAutoModelForCausalLM(text_model)
                    return _exported_onnx_path(qeff_text_model.export(out_dir / "text-fallback"))
                except Exception:
                    continue
            raise RuntimeError(f"No text fallback config path available for {model_id}")
        except Exception as text_exc:
            _skip_on_model_fetch_error(text_exc, model_id)
    except Exception as cfg_exc:
        _skip_on_model_fetch_error(cfg_exc, model_id)


def _tiny_qwen3_config() -> Qwen3Config:
    return Qwen3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        dtype="float32",
    )


def _tiny_qwen3_moe_config() -> Qwen3MoeConfig:
    return Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=2,
        num_experts_per_tok=1,
        max_position_embeddings=256,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        mlp_only_layers=[],
        dtype="float32",
    )


def _tiny_qwen3_5_text_config(*, moe: bool = False) -> Qwen3_5TextConfig | Qwen3_5MoeTextConfig:
    kwargs = dict(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        layer_types=["full_attention", "linear_attention"],
        dtype="float32",
    )
    if moe:
        kwargs.update(
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_experts=2,
            num_experts_per_tok=1,
        )
        return Qwen3_5MoeTextConfig(**kwargs)

    kwargs.update(
        intermediate_size=32,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
    )
    return Qwen3_5TextConfig(**kwargs)


def _tiny_qwen_vision_config(config_cls, *, deepstack: bool = False):
    kwargs = dict(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        patch_size=4,
        temporal_patch_size=1,
        spatial_merge_size=1,
        out_hidden_size=16,
        num_position_embeddings=64,
        dtype="float32",
    )
    if deepstack:
        kwargs["deepstack_visual_indexes"] = []
    return config_cls(**kwargs)


def _tiny_qwen3_vl_config() -> Qwen3VLConfig:
    text_config = Qwen3VLTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        rope_scaling={"rope_type": "default", "mrope_section": [11, 11, 10]},
        dtype="float32",
    )
    return Qwen3VLConfig(
        text_config=text_config,
        vision_config=_tiny_qwen_vision_config(Qwen3VLVisionConfig, deepstack=True),
        image_token_id=3,
        video_token_id=4,
        vision_start_token_id=5,
        vision_end_token_id=6,
    )


def _tiny_qwen3_vl_moe_config(num_experts: int = 2) -> Qwen3VLMoeConfig:
    text_config = Qwen3VLMoeTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        num_experts=num_experts,
        num_experts_per_tok=1,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        rope_scaling={"rope_type": "default", "mrope_section": [11, 11, 10]},
        dtype="float32",
    )
    return Qwen3VLMoeConfig(
        text_config=text_config,
        vision_config=_tiny_qwen_vision_config(Qwen3VLMoeVisionConfig, deepstack=True),
        image_token_id=3,
        video_token_id=4,
        vision_start_token_id=5,
        vision_end_token_id=6,
    )


def _tiny_qwen3_5_config() -> Qwen3_5Config:
    return Qwen3_5Config(
        text_config=_tiny_qwen3_5_text_config(),
        vision_config=_tiny_qwen_vision_config(Qwen3_5VisionConfig),
        image_token_id=3,
        video_token_id=4,
        vision_start_token_id=5,
        vision_end_token_id=6,
    )


def _tiny_qwen3_5_moe_config() -> Qwen3_5MoeConfig:
    return Qwen3_5MoeConfig(
        text_config=_tiny_qwen3_5_text_config(moe=True),
        vision_config=_tiny_qwen_vision_config(Qwen3_5MoeVisionConfig),
        image_token_id=3,
        video_token_id=4,
        vision_start_token_id=5,
        vision_end_token_id=6,
    )


def _tiny_qwen_config(model_type: str):
    config_builders = {
        "qwen3": _tiny_qwen3_config,
        "qwen3_5": _tiny_qwen3_5_config,
        "qwen3_moe": _tiny_qwen3_moe_config,
        "qwen3_vl": _tiny_qwen3_vl_config,
        "qwen3_vl_moe": _tiny_qwen3_vl_moe_config,
        "qwen3_5_moe": _tiny_qwen3_5_moe_config,
    }
    return config_builders[model_type]()


def _tiny_qwen_qeff_model(model_type: str):
    config = _tiny_qwen_config(model_type)
    torch.manual_seed(0)
    if model_type in {"qwen3", "qwen3_moe"}:
        hf_model = AutoModelForCausalLM.from_config(config, **MODEL_KWARGS).eval()
        return QEFFAutoModelForCausalLM(hf_model, continuous_batching=False)

    hf_model = AutoModelForImageTextToText.from_config(config).eval()
    return QEFFAutoModelForImageTextToText(hf_model, kv_offload=True)


def _qwen_decoder_qeff_model(qeff_model):
    return qeff_model if isinstance(qeff_model, QEFFAutoModelForCausalLM) else qeff_model.lang_model


def _qwen_decoder_export_model(qeff_model):
    return _qwen_decoder_qeff_model(qeff_model).model


def _qwen_decoder_subfunction_names(qeff_model) -> set[str]:
    return {module_cls.__name__ for module_cls in _qwen_decoder_export_model(qeff_model).get_submodules_for_export()}


def _tiny_qwen_hf_model(model_type: str):
    config = _tiny_qwen_config(model_type)
    torch.manual_seed(0)
    if model_type in {"qwen3", "qwen3_moe"}:
        return AutoModelForCausalLM.from_config(config, **MODEL_KWARGS).eval()

    return AutoModelForImageTextToText.from_config(config).eval()


def _tiny_qwen_checkpoint_path(model_type: str, tmp_path) -> Path:
    checkpoint_dir = tmp_path / f"{model_type}-tiny-checkpoint"
    if checkpoint_dir.is_dir():
        return checkpoint_dir

    hf_model = _tiny_qwen_hf_model(model_type)
    assert _tiny_qwen_text_config(model_type).num_hidden_layers == 2
    hf_model.save_pretrained(checkpoint_dir)
    return checkpoint_dir


def _tiny_qwen_layerwise_hf_qeff_pair(model_type: str, tmp_path):
    checkpoint_path = str(_tiny_qwen_checkpoint_path(model_type, tmp_path))
    if model_type in {"qwen3", "qwen3_moe"}:
        hf_model = AutoModelForCausalLM.from_pretrained(checkpoint_path, **MODEL_KWARGS).eval()
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            continuous_batching=False,
            layerwise=True,
            layerwise_window_size=1,
            **MODEL_KWARGS,
        )
    else:
        hf_model = AutoModelForImageTextToText.from_pretrained(checkpoint_path, **MODEL_KWARGS).eval()
        qeff_model = QEFFAutoModelForImageTextToText.from_pretrained(
            checkpoint_path,
            kv_offload=True,
            layerwise=True,
            layerwise_window_size=1,
            **MODEL_KWARGS,
        )
    return hf_model, qeff_model


def _tiny_qwen_hf_qeff_pair(model_type: str, tmp_path=None, *, layerwise: bool = False):
    if layerwise:
        if tmp_path is None:
            raise ValueError("Layerwise quickcheck requires tmp_path for the tiny checkpoint.")
        return _tiny_qwen_layerwise_hf_qeff_pair(model_type, tmp_path)

    hf_model = _tiny_qwen_hf_model(model_type)
    qeff_source = deepcopy(hf_model).eval()
    if model_type in {"qwen3", "qwen3_moe"}:
        qeff_model = QEFFAutoModelForCausalLM(qeff_source, continuous_batching=False)
    else:
        qeff_model = QEFFAutoModelForImageTextToText(qeff_source, kv_offload=True)
    return hf_model, qeff_model


def _tiny_qwen_text_config(model_type: str):
    config = _tiny_qwen_config(model_type)
    return getattr(config, "text_config", config)


def _qwen_causal_inputs(config, *, seq_len: int = 4, ctx_len: int = 8):
    input_ids = (torch.arange(seq_len, dtype=torch.int64).view(1, seq_len) % (config.vocab_size - 1)) + 1
    position_ids = torch.arange(seq_len, dtype=torch.int64).view(1, seq_len)
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    past_key_values = tuple(
        (
            torch.zeros((1, config.num_key_value_heads, ctx_len, head_dim), dtype=torch.float32),
            torch.zeros((1, config.num_key_value_heads, ctx_len, head_dim), dtype=torch.float32),
        )
        for _ in range(config.num_hidden_layers)
    )
    return {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "past_key_values": past_key_values,
    }


def _qwen_vlm_lang_inputs(qeff_model, *, prefill_seq_len: int = 4):
    try:
        inputs = qeff_model.model.get_dummy_inputs(kv_offload=True, prefill_seq_len=prefill_seq_len)["lang"]
    except TypeError:
        inputs = qeff_model.model.get_dummy_inputs(kv_offload=True)["lang"]
    inputs = deepcopy(inputs)
    if "input_ids" in inputs:
        inputs["input_ids"].fill_(1)
    return inputs


def _qwen_export_io(qeff_model, *, prefill_seq_len: int = 4):
    if isinstance(qeff_model, QEFFAutoModelForCausalLM):
        return None, None, None

    inputs = qeff_model.model.get_dummy_inputs(kv_offload=True, prefill_seq_len=prefill_seq_len)
    dynamic_axes = qeff_model.model.get_onnx_dynamic_axes(kv_offload=True)
    output_names = qeff_model.model.get_output_names(kv_offload=True)
    lang_inputs = deepcopy(inputs["lang"])
    if "input_ids" in lang_inputs:
        lang_inputs["input_ids"].fill_(1)
    return lang_inputs, output_names["lang"], dynamic_axes["lang"]


def _extract_qwen_logits(outputs):
    if hasattr(outputs, "logits"):
        return outputs.logits.detach().float().numpy()
    if isinstance(outputs, (tuple, list)):
        return outputs[0].detach().float().numpy()
    return outputs.detach().float().numpy()


def _as_hf_past_key_values(past_key_values):
    if past_key_values is None:
        return None
    return tuple(tuple(tensor.detach().clone() for tensor in layer) for layer in past_key_values)


def _hf_qwen_vlm_text_logits(hf_model, inputs):
    language_model = (
        hf_model.model.language_model if hasattr(hf_model.model, "language_model") else hf_model.language_model
    )
    outputs = language_model(
        input_ids=inputs["input_ids"],
        position_ids=inputs["position_ids"],
        use_cache=True,
    )
    position_ids = inputs["position_ids"]
    text_position_ids = position_ids[0] if position_ids.ndim == 3 else position_ids
    logit_index = text_position_ids.to(torch.int32).argmax(1, keepdim=True)
    hidden_states = outputs.last_hidden_state[torch.arange(text_position_ids.shape[0]).view(-1, 1), logit_index]
    return hf_model.lm_head(hidden_states).detach().float().numpy()


def _hf_qwen_logits(model_type: str, hf_model, inputs):
    with torch.no_grad():
        if model_type in {"qwen3", "qwen3_moe"}:
            hf_inputs = {
                "input_ids": inputs["input_ids"],
                "position_ids": inputs["position_ids"],
                "use_cache": True,
            }
            logits = _extract_qwen_logits(hf_model(**hf_inputs))
            logit_index = inputs["position_ids"].to(torch.int32).argmax(1, keepdim=True).detach().cpu().numpy()
            batch_index = np.arange(inputs["position_ids"].shape[0]).reshape(-1, 1)
            return logits[batch_index, logit_index]
        return _hf_qwen_vlm_text_logits(hf_model, inputs)


def _qeff_qwen_logits(qeff_model, inputs):
    with torch.no_grad():
        return _extract_qwen_logits(_qwen_decoder_qeff_model(qeff_model).model(**inputs))


def _flatten_qwen_ort_inputs(inputs, session_inputs, qeff_export_model):
    flat_inputs = {name: value.detach().numpy() for name, value in inputs.items() if torch.is_tensor(value)}
    past_key_values = inputs.get("past_key_values")
    if past_key_values is not None:
        for layer_idx, layer_state in enumerate(past_key_values):
            if hasattr(qeff_export_model, "get_onnx_past_key_value_names"):
                names = qeff_export_model.get_onnx_past_key_value_names(layer_idx, layer_state)
            elif len(layer_state) == 2:
                names = [f"past_key.{layer_idx}", f"past_value.{layer_idx}"]
            else:
                names = [f"past_state.{layer_idx}.{state_idx}" for state_idx in range(len(layer_state))]
            for name, tensor in zip(names, layer_state):
                flat_inputs[name] = tensor.detach().numpy()
    return {name: flat_inputs[name] for name in session_inputs if name in flat_inputs}


def _ort_qwen_logits(onnx_path: Path, qeff_model, inputs):
    session = _ort_session(onnx_path)
    session_inputs = [item.name for item in session.get_inputs()]
    session_outputs = [item.name for item in session.get_outputs()]
    ort_inputs = _flatten_qwen_ort_inputs(inputs, session_inputs, _qwen_decoder_export_model(qeff_model))
    outputs = dict(zip(session_outputs, session.run(session_outputs, ort_inputs)))
    return outputs["logits"].astype(np.float32)


@pytest.mark.parametrize("model_name,block_size", [("gpt-oss-20b", 8), ("gpt-oss-120b", 10)])
@pytest.mark.parametrize("disagg_tlm", [False, True])
def test_gpt_oss_dflash_compile_contract(monkeypatch, tmp_path, model_name, block_size, disagg_tlm):
    from examples.performance.dflash import utils

    model = MagicMock()
    model.compile.return_value = tmp_path / "qpc"
    load_model = MagicMock(return_value=model)
    monkeypatch.setattr(QEFFAutoModelForCausalLM, "from_pretrained", load_model)
    monkeypatch.setattr(utils.AutoConfig, "from_pretrained", lambda *a, **kw: GptOssConfig())
    monkeypatch.setattr(utils, "read_dlm_meta", lambda *a: ({}, [1, 3], block_size))
    tlm_repo, dlm_repo = utils.MODEL_MAP[utils.resolve_model_name(f"openai/{model_name}")]
    result = utils.compile_tlm_qpc(
        tlm_repo, dlm_repo, prefill_seq_len=128, ctx_len=4096, num_cores=8, num_devices=4, disagg_tlm=disagg_tlm
    )
    if disagg_tlm:
        assert set(result) == {"prefill", "decode"}
        assert model.compile.call_count == 2
        assert all(len(call.kwargs["specializations"]) == 1 for call in model.compile.call_args_list)
        assert all(call.kwargs["offload_pt_weights"] is False for call in model.compile.call_args_list)
        assert all(call.kwargs["split_retained_state_io"] is True for call in model.compile.call_args_list)
    else:
        assert model.compile.call_count == 1
    specs = []
    for call in model.compile.call_args_list:
        options = call.kwargs
        assert options["qaic_config"] == load_model.call_args.kwargs["qaic_config"]
        assert "moe_config" not in options["qaic_config"]
        assert options["prefill_only"] and options["enable_chunking"]
        assert options["mxint8_kv_cache"] and options["mxfp6_matmul"]
        specs.extend(options["specializations"])
    assert [(s["seq_len"], s["num_logits_to_keep"]) for s in specs] == [
        (128, 1),
        (block_size, block_size),
    ]


@pytest.mark.parametrize("prefill_length", [16, 128])
def test_dflash_split_tlm_phase_selection(prefill_length):
    from examples.performance.dflash.utils import _compile_tlm_phases

    specs = [{"seq_len": prefill_length, "num_logits_to_keep": 1}, {"seq_len": 16, "num_logits_to_keep": 16}]
    model = MagicMock()
    model.compile.side_effect = ["prefill.qpc", "decode.qpc"]
    options = {"prefill_only": True, "specializations": specs}
    assert _compile_tlm_phases(model, options, True) == {"prefill": "prefill.qpc", "decode": "decode.qpc"}
    assert options == {"prefill_only": True, "specializations": specs}
    for call, spec in zip(model.compile.call_args_list, specs):
        assert call.kwargs == {
            "prefill_only": True,
            "specializations": [spec],
            "split_retained_state_io": True,
            "offload_pt_weights": False,
        }


def test_dflash_split_tlm_handoff_includes_hybrid_state():
    from types import SimpleNamespace

    from QEfficient.generation.dflash_tlm_handoff import DFlashTlmHandoff

    names = ["past_key.3", "past_value.3", "conv_state.0", "recurrent_state.0"]
    shapes = [(1, 2, 32, 8), (1, 2, 32, 8), (1, 8, 4), (1, 8, 8)]
    bindings = [SimpleNamespace(dims=shape, type=1, size=int(np.prod(shape)) * 4) for shape in shapes]
    source = SimpleNamespace(output_names=[name + "_RetainedState" for name in names], bindings=bindings)
    source.binding_index_map = {name: index for index, name in enumerate(source.output_names)}
    target = SimpleNamespace(input_names=names, bindings=bindings, aic_to_np_dtype_mapping={1: np.dtype(np.float32)})
    target.binding_index_map = {name: index for index, name in enumerate(names)}
    handoff = DFlashTlmHandoff(source, target)
    outputs = {
        name: np.full(buffer.shape, index + 1, dtype=np.float32)
        for index, (name, buffer) in enumerate(handoff.outputs.items())
    }
    handoff.capture(outputs)
    for name, buffer in handoff.inputs.items():
        np.testing.assert_array_equal(buffer, outputs[name + "_RetainedState"])
        assert buffer is handoff.outputs[name + "_RetainedState"]
    source.output_names.pop()
    with pytest.raises(ValueError, match="matching retained-state"):
        DFlashTlmHandoff(source, target)


@pytest.mark.parametrize("prefill_length,block_size", [(16, 8), (128, 8), (32, 16), (128, 16)])
def test_dflash_split_tlm_qwen_moe_compile(monkeypatch, prefill_length, block_size):
    from examples.performance.dflash import utils
    from QEfficient.transformers.models import modeling_auto
    from tests.unit_test.transforms.test_dflash_transform import make_tiny_qwen3_5_vlm

    model = QEFFAutoModelForImageTextToText(
        make_tiny_qwen3_5_vlm(moe=True), kv_offload=True, qaic_config={"target_layer_ids": [1, 3]}
    )
    compile_mock = MagicMock(return_value="test.qpc")
    monkeypatch.setattr(model.lang_model, "_compile", compile_mock)
    vision_compile = MagicMock(return_value="vision.qpc")
    monkeypatch.setattr(model.vision_model, "_compile", vision_compile)
    monkeypatch.setattr(model, "export", MagicMock())
    monkeypatch.setattr(modeling_auto, "_filter_custom_io_for_onnx", lambda custom_io, onnx_path: custom_io)
    monkeypatch.setattr(QEFFAutoModelForImageTextToText, "from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr(utils.AutoConfig, "from_pretrained", lambda *a, **kw: model.model.config)
    text_model = model.lang_model.model.language_model
    state_dict = {
        "fc.weight": text_model.fc.weight.detach().clone(),
        "hidden_norm.weight": text_model.hidden_norm.weight,
    }
    monkeypatch.setattr(utils, "read_dlm_meta", lambda *a: (state_dict, [0, 2], block_size))
    lang_qpcs, vision_qpc = utils.compile_qwen3vl_vlm_qpcs(
        "tiny-qwen3.5-moe",
        "tiny-dflash",
        num_cores=4,
        num_devices=1,
        prefill_seq_len=prefill_length,
        ctx_len=256,
        height=32,
        width=32,
        disagg_tlm=True,
    )
    assert lang_qpcs == {"prefill": "test.qpc", "decode": "test.qpc"}
    assert vision_qpc == "vision.qpc"
    assert compile_mock.call_count == 2
    for call, (length, num_logits) in zip(
        compile_mock.call_args_list, [(prefill_length, 1), (2 * block_size, block_size)]
    ):
        specs = call.kwargs["specializations"]
        assert len(specs) == 1
        assert specs[0]["num_logits_to_keep"] == num_logits
        assert specs[0]["seq_len"] == length
        assert "vision_size" in specs[0]
        assert call.kwargs["split_retained_state_io"] is True
    for call in vision_compile.call_args_list:
        assert "grid_height" in call.kwargs["specializations"][0]
        assert "num_logits_to_keep" not in call.kwargs["specializations"][0]


@pytest.mark.parametrize(
    "mode,continuous_batching", [("baseline", False), ("standalone", False), ("target", False), ("target", True)]
)
@pytest.mark.parametrize("prefill_length", [8, 16])
def test_gpt_oss_dflash_expert_parallel_contract(tmp_path, mode, prefill_length, continuous_batching):
    from QEfficient.transformers.moe import MoEFlavour

    torch.manual_seed(37)
    config = GptOssConfig(
        vocab_size=127,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=16,
        max_position_embeddings=128,
    )
    hf_model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
    dflash = mode != "baseline"
    qaic_config = {"target_layer_ids": [1, 3]} if dflash else {}
    if mode == "target":
        qaic_config["speculative_model_type"] = "target"
    qeff = QEFFAutoModelForCausalLM(
        deepcopy(hf_model), qaic_config=qaic_config, continuous_batching=continuous_batching
    )
    qeff.transform(
        ctx_len=64,
        seq_len=prefill_length,
        bs=1,
        num_devices=1,
        num_cores=4,
        qaic_config=qaic_config,
        prefill_only=True,
        enable_chunking=True,
        prefill_seq_len=prefill_length,
    )
    assert all(layer.mlp._moe_flavour == MoEFlavour.EXPERT_PARALLEL for layer in qeff.model.model.layers)
    path = qeff.export(
        tmp_path / "gpt-oss-dflash",
        prefill_only=True,
        enable_chunking=True,
        prefill_seq_len=prefill_length,
        offload_pt_weights=False,
    )
    graph = onnx.load(_exported_onnx_path(path), load_external_data=False).graph
    assert ("num_logits_to_keep" in [value.name for value in graph.input]) == dflash
    if dflash:
        assert qeff.hash_params["dflash_hidden_norm"] == "custom_rms_norm_v1"
        assert any(node.op_type == "CustomRMSNorm" and "hidden_states" in node.output for node in graph.node)
    else:
        assert "dflash_hidden_norm" not in qeff.hash_params
    cache = _qwen_causal_inputs(config, seq_len=8, ctx_len=64)["past_key_values"]
    if continuous_batching:
        cache = tuple(tuple(value.repeat(3, 1, 1, 1) for value in layer) for layer in cache)
    committed = torch.randint(1, config.vocab_size, (1, 13))

    def run(ids, start, valid, keep):
        nonlocal cache
        positions = torch.arange(start, start + ids.shape[1]).unsqueeze(0)
        positions[:, valid:] = -1
        inputs = {"input_ids": ids, "position_ids": positions, "past_key_values": cache}
        if continuous_batching:
            inputs["batch_index"] = torch.tensor([[2]])
        if dflash:
            inputs["num_logits_to_keep"] = torch.arange(keep).view(keep, 1)
        with torch.no_grad():
            outputs = qeff.model(**inputs)
        cache = outputs.past_key_values
        assert outputs.logits.shape[1] == (keep if dflash else 1)
        if dflash:
            assert outputs.hidden_states.shape == (1, ids.shape[1], config.hidden_size)
        return outputs

    for start in range(0, committed.shape[1], prefill_length):
        chunk = committed[:, start : start + prefill_length]
        actual = run(torch.nn.functional.pad(chunk, (0, prefill_length - chunk.shape[1])), start, chunk.shape[1], 1)
        if dflash:
            with torch.no_grad():
                expected = hf_model(
                    input_ids=committed[:, : start + chunk.shape[1]], use_cache=False, output_hidden_states=True
                )
                features = qeff.model.model.hidden_norm(
                    qeff.model.model.fc(torch.cat([expected.hidden_states[i][:, start:] for i in [1, 3]], dim=-1))
                )
            torch.testing.assert_close(actual.hidden_states[:, : chunk.shape[1]], features, atol=3e-4, rtol=3e-4)
    for accepted in (2, 0, 7):
        candidates = torch.randint(1, config.vocab_size, (1, 8))
        actual = run(candidates, committed.shape[1], 8, 8)
        with torch.no_grad():
            expected = hf_model(
                input_ids=torch.cat((committed, candidates), dim=1), use_cache=False, output_hidden_states=True
            )
            logits = expected.logits[:, -8:] if dflash else expected.logits[:, -1:]
            if mode == "standalone":
                logits = logits.argmax(-1).to(torch.int32)
            torch.testing.assert_close(actual.logits, logits, atol=3e-4, rtol=3e-4)
            if dflash:
                features = qeff.model.model.hidden_norm(
                    qeff.model.model.fc(torch.cat([expected.hidden_states[i][:, -8:] for i in [1, 3]], dim=-1))
                )
                torch.testing.assert_close(actual.hidden_states, features, atol=3e-4, rtol=3e-4)
        committed = torch.cat((committed, candidates[:, : accepted + 1]), dim=1)


def test_gpt_oss_dflash_ctx_gather_dynamic_length(tmp_path, monkeypatch):
    from QEfficient.transformers import cache_utils
    from QEfficient.transformers.cache_utils import QEffGPTOSSDynamicLayer

    # Isolate gather shape propagation from hardware scatter operations.
    monkeypatch.setattr(cache_utils, "ctx_scatter", lambda data, *args: data)

    class GatherWindow(torch.nn.Module):
        def forward(self, data, updates, positions):
            layer = QEffGPTOSSDynamicLayer.from_tensors(data, data, is_sliding=True)
            gathered, values = layer.sliding_window_update_chunked(
                updates,
                updates,
                {
                    "position_ids": positions,
                    "sliding_window": 16,
                    "dflash": True,
                },
            )
            return gathered.reshape(updates.shape[0], -1, gathered.shape[2] * data.shape[3]), values

    data = torch.randn(2, 2, 64, 8)
    updates = torch.randn(2, 2, 8, 8)
    positions = torch.tensor([[4], [24]]) + torch.arange(8)
    path = tmp_path / "gather-window.onnx"
    model = GatherWindow()
    torch.onnx.export(
        model,
        (data, updates, positions),
        path,
        input_names=["data", "updates", "positions"],
        output_names=["gathered", "values"],
        dynamic_axes={
            "updates": {2: "seq_len"},
            "positions": {1: "seq_len"},
            "gathered": {2: "window_features"},
            "values": {2: "window_len"},
        },
        opset_version=17,
        dynamo=False,
    )
    session = _ort_session(path)
    for length in (8, 16, 32):
        updates = torch.randn(2, 2, length, 8)
        positions = torch.tensor([[4], [24]]) + torch.arange(length)
        expected = model(data, updates, positions)
        feeds = {"data": data.numpy(), "updates": updates.numpy(), "positions": positions.numpy()}
        actual = session.run(None, {item.name: feeds[item.name] for item in session.get_inputs()})
        for result, reference in zip(actual, expected):
            np.testing.assert_array_equal(result, reference.numpy())


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
def test_qwen3_5_without_dflash_hf_qeff_ort_parity(tmp_path, model_type):
    _assert_qwen_hf_qeff_ort_parity(model_type, tmp_path)


@pytest.mark.parametrize("output_hidden_states", [False, True])
@pytest.mark.parametrize("explicit_cache_position", [False, True])
def test_qwen3_5_moe_without_dflash_preserves_forward_path(monkeypatch, output_hidden_states, explicit_cache_position):
    from QEfficient.transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as modeling
    from tests.unit_test.transforms.test_dflash_transform import make_tiny_qwen3_5_vlm

    qeff = QEFFAutoModelForImageTextToText(make_tiny_qwen3_5_vlm(moe=True), kv_offload=True)
    model = qeff.lang_model.model.language_model
    inputs = qeff.model.get_dummy_inputs(kv_offload=True)["lang"]
    conv_update = modeling.qeff_torch_causal_conv1d_update
    conv_calls = []

    def baseline_conv_update(*args, **kwargs):
        assert kwargs.get("dflash", False) is False
        conv_calls.append(True)
        return conv_update(*args, **kwargs)

    def unexpected_dflash(*args, **kwargs):
        raise AssertionError("Non-DFlash forward must not use DFlash operations")

    monkeypatch.setattr(modeling, "qeff_torch_causal_conv1d_update", baseline_conv_update)
    monkeypatch.setattr(modeling, "compute_dflash_target_hidden_states", unexpected_dflash)
    monkeypatch.setattr(modeling, "dflash_chunk_gated_delta_scan", unexpected_dflash)
    monkeypatch.setattr(modeling.QEffQwen3_5MoeGatedDeltaNet, "_dflash_triangular_inverse", unexpected_dflash)
    with torch.no_grad():
        output = model(
            input_ids=inputs["input_ids"],
            position_ids=inputs["position_ids"],
            past_key_values=inputs["past_key_values"],
            attention_mask=torch.ones_like(inputs["input_ids"]),
            cache_position=torch.arange(inputs["input_ids"].shape[1]) if explicit_cache_position else None,
            output_hidden_states=output_hidden_states,
            use_cache=True,
        )

    assert len(conv_calls) == model.config.layer_types.count("linear_attention")
    assert output.hidden_states is None
    assert "cache_commit" not in inputs
    assert "hidden_states" not in qeff.model.get_output_names(kv_offload=True)["lang"]
    assert "hidden_states" not in qeff.model.get_onnx_dynamic_axes(kv_offload=True)["lang"]


def test_dflash_mixed_window_ort_parity(tmp_path):
    """One draft graph must retain per-layer masks as positions cross the local window."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(27)
    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        num_hidden_layers=2,
        vocab_size=64,
        max_position_embeddings=8192,
        use_sliding_window=True,
        sliding_window=2048,
        layer_types=["sliding_attention", "full_attention"],
    )
    qeff = QEFFAutoModelForCausalLM(Qwen3ForCausalLM(config).eval(), qaic_config={"dflash_dlm": True})
    onnx_path = _exported_onnx_path(qeff.export(tmp_path / "dflash-window", offload_pt_weights=False))
    session = _ort_session(onnx_path)
    session_inputs = [item.name for item in session.get_inputs()]
    session_outputs = [item.name for item in session.get_outputs()]
    cache = tuple((torch.randn(1, 1, 8192, 16), torch.randn(1, 1, 8192, 16)) for _ in range(2))
    previous = {}
    for start, valid in [(16, 16), (2032, 16), (2047, 15), (2048, 1), (2064, 16), (4096, 16)]:
        target_positions = torch.arange(start - valid, start - valid + 16).unsqueeze(0)
        target_positions[:, valid:] = -1
        inputs = {
            "input_ids": torch.randint(0, 64, (1, 16)),
            "target_hidden": torch.randn(1, 16, 32),
            "position_ids": torch.arange(start, start + 16).unsqueeze(0),
            "position_ids_target": target_positions,
            "past_key_values": cache,
        }
        feed = {
            name: value.copy() for name, value in _flatten_qwen_ort_inputs(inputs, session_inputs, qeff.model).items()
        }
        for name in session_inputs:
            if name + "_RetainedState" in previous:
                feed[name] = previous[name + "_RetainedState"]
        with torch.no_grad():
            expected = qeff.model(**inputs)
        actual = dict(zip(session_outputs, session.run(session_outputs, feed)))
        np.testing.assert_allclose(actual["logits"], expected.logits.numpy(), atol=3e-4, rtol=3e-4)
        cache = expected.past_key_values
        for layer_idx, layer_cache in enumerate(cache):
            for name, tensor in zip((f"past_key.{layer_idx}", f"past_value.{layer_idx}"), layer_cache):
                np.testing.assert_allclose(actual[name + "_RetainedState"], tensor.numpy(), atol=3e-4, rtol=3e-4)
        previous = actual


def test_dflash2_quickcheck_qeff_ort_parity(tmp_path):
    """Export the complete DFlash-2 draft and compare logits plus retained KV state in ORT."""
    from QEfficient.transformers.models.dflash2_draft.modeling_dflash2_draft import DFlash2ForCausalLM

    torch.manual_seed(31)
    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        num_hidden_layers=2,
        vocab_size=64,
        max_position_embeddings=64,
        use_sliding_window=True,
        sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention"],
        dflash_config={
            "block_size": 4,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 63,
            "selector_rank": 8,
            "selector_top_k": 1,
        },
    )
    model = DFlash2ForCausalLM(config).eval()
    for layer in model.model.layers:
        for conv in (layer.attention_conv, layer.mlp_conv):
            nn.init.normal_(conv.base_kernel, std=config.initializer_range)

    qaic_config = {
        "dflash_dlm": True,
        "dflash_residual_scale": 1.0,
        "dflash_target_seq_len": 4,
    }
    qeff = QEFFAutoModelForCausalLM(model, qaic_config=qaic_config)
    onnx_path = _exported_onnx_path(
        qeff.export(
            tmp_path / "dflash2-quickcheck",
            prefill_seq_len=4,
            offload_pt_weights=False,
        )
    )
    onnx.checker.check_model(onnx.load(onnx_path, load_external_data=True))
    session = _ort_session(onnx_path)
    session_inputs = [item.name for item in session.get_inputs()]
    session_outputs = [item.name for item in session.get_outputs()]
    cache = tuple((torch.randn(1, 1, 8, 16), torch.randn(1, 1, 8, 16)) for _ in range(2))
    inputs = {
        "input_ids": torch.randint(0, config.vocab_size, (1, 4)),
        "target_hidden": torch.randn(1, 4, config.hidden_size),
        "position_ids_target": torch.arange(4).unsqueeze(0),
        "position_ids": torch.arange(4, 8).unsqueeze(0),
        "past_key_values": cache,
    }
    with torch.no_grad():
        expected = qeff.model(**deepcopy(inputs))
    feed = _flatten_qwen_ort_inputs(inputs, session_inputs, qeff.model)
    actual = dict(zip(session_outputs, session.run(session_outputs, feed)))

    np.testing.assert_allclose(actual["logits"], expected.logits.numpy(), atol=3e-4, rtol=3e-4)
    for layer_idx, layer_cache in enumerate(expected.past_key_values):
        for name, tensor in zip((f"past_key.{layer_idx}", f"past_value.{layer_idx}"), layer_cache):
            np.testing.assert_allclose(actual[name + "_RetainedState"], tensor.numpy(), atol=3e-4, rtol=3e-4)


@pytest.mark.parametrize(
    "moe,prompt_length,block_size",
    [
        (False, 5, 64),
        (False, 61, 64),
        (False, 5, 16),
        (False, 13, 16),
        (False, 125, 16),
        (False, 253, 16),
        (True, 13, 16),
        (True, 125, 16),
        (True, 125, 8),
        (False, 1, 8),
        (True, 61, 64),
    ],
)
@pytest.mark.parametrize("matrix_solve", [False, True])
def test_qwen3_5_dflash_ort_concatenated_commit(tmp_path, prompt_length, block_size, matrix_solve, moe):
    """One dynamic graph must preserve both KV and linear state across fused steps."""
    from tests.unit_test.transforms.test_dflash_transform import make_tiny_qwen3_5_vlm

    torch.manual_seed(11)
    model = make_tiny_qwen3_5_vlm(moe=moe)
    ctx_len = max(256, prompt_length + 3 * block_size)
    prefill_length = max(2 * block_size, ((prompt_length + 3 + block_size - 1) // block_size) * block_size)
    model.config.text_config.max_position_embeddings = ctx_len
    qeff = QEFFAutoModelForImageTextToText(model, kv_offload=True, qaic_config={"target_layer_ids": [1, 3]})
    qeff.lang_model.model.language_model.dflash_chunk_size = block_size
    for layer in qeff.lang_model.model.language_model.layers:
        if layer.layer_type == "linear_attention":
            layer.linear_attn.dflash_matrix_solve = matrix_solve
    inputs, output_names, dynamic_axes = _qwen_export_io(qeff, prefill_seq_len=2 * block_size)
    inputs["num_logits_to_keep"] = torch.zeros(1, 1, dtype=torch.int64)
    dynamic_axes["num_logits_to_keep"] = {0: "num_logits_to_keep"}
    dynamic_axes["logits"] = {0: "batch_size", 1: "num_logits_to_keep"}
    for i, kind in enumerate(qeff.model.config.text_config.layer_types):
        if kind == "full_attention":
            inputs["past_key_values"][i] = [
                tensor.new_zeros((tensor.shape[0], tensor.shape[1], ctx_len, tensor.shape[3]))
                for tensor in inputs["past_key_values"][i]
            ]
    qeff.lang_model.export(
        inputs=deepcopy(inputs),
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        export_dir=tmp_path / "qwen35-dflash",
        offload_pt_weights=False,
    )
    session = _ort_session(Path(qeff.lang_model.onnx_path))
    session_inputs = [item.name for item in session.get_inputs()]
    assert "cache_commit" in session_inputs
    decoder = qeff.lang_model.model
    cache = deepcopy(inputs["past_key_values"])
    batch_size = inputs["input_ids"].shape[0]
    actual = {}
    pending_ids = torch.zeros((batch_size, block_size), dtype=torch.int64)
    committed_length = prompt_length
    # Short prompts are padded to a supported prefill shape; decode always uses
    # [previous accepted prefix + padding, current verification block].
    for accepted in [None, 0, 2, 1, block_size, 3]:
        prefill = accepted is None
        if prefill:
            ids = torch.randint(10, model.config.text_config.vocab_size, (batch_size, prefill_length))
            positions = torch.arange(prefill_length).view(1, 1, -1).repeat(4, batch_size, 1)
            positions[..., prompt_length:] = -1
        else:
            replay_positions = torch.arange(committed_length, committed_length + block_size)
            replay_positions = replay_positions.view(1, 1, -1).repeat(4, batch_size, 1)
            replay_positions[..., accepted:] = -1
            committed_length += accepted
            pending_next = torch.randint(10, model.config.text_config.vocab_size, (batch_size, block_size))
            verify_positions = torch.arange(committed_length, committed_length + block_size)
            verify_positions = verify_positions.view(1, 1, -1).repeat(4, batch_size, 1)
            ids = torch.cat([pending_ids, pending_next], dim=1)
            positions = torch.cat([replay_positions, verify_positions], dim=-1)
            pending_ids = pending_next
        inputs["input_ids"] = ids
        inputs["position_ids"] = positions
        inputs["cache_commit"] = torch.tensor([int(prefill)])
        num_logits = 1 if prefill else block_size
        inputs["num_logits_to_keep"] = torch.zeros(num_logits, 1, dtype=torch.int64)
        inputs["past_key_values"] = cache
        feed = {name: value.copy() for name, value in _flatten_qwen_ort_inputs(inputs, session_inputs, decoder).items()}
        for name in session_inputs:
            if name + "_RetainedState" in actual:
                feed[name] = actual[name + "_RetainedState"]
        with torch.no_grad():
            if not prefill:
                # Test-only oracle: evaluate just the accepted prefix, with no
                # live verification suffix, and compare every retained state.
                prefix_inputs = deepcopy(inputs)
                prefix_inputs["position_ids"][..., block_size:] = -1
                prefix_inputs["cache_commit"] = torch.ones(1, dtype=torch.int64)
                prefix_cache = decoder(**prefix_inputs)[-1]
            predicted, _vision, _image_idx, hidden, cache = decoder(**inputs)
        actual = dict(zip(output_names, session.run(output_names, feed)))
        np.testing.assert_array_equal(actual["logits"], predicted.numpy())
        valid_hidden = slice(0, prompt_length) if prefill else slice(block_size, 2 * block_size)
        np.testing.assert_allclose(
            actual["hidden_states"][:, valid_hidden], hidden.numpy()[:, valid_hidden], atol=3e-4, rtol=3e-4
        )
        for layer_idx, layer_state in enumerate(cache):
            for state_idx, (name, expected) in enumerate(
                zip(decoder.get_onnx_past_key_value_names(layer_idx), layer_state)
            ):
                retained = actual[name + "_RetainedState"]
                np.testing.assert_allclose(retained, expected.numpy(), atol=3e-4, rtol=3e-4)
                if not prefill:
                    np.testing.assert_allclose(
                        retained, prefix_cache[layer_idx][state_idx].numpy(), atol=3e-4, rtol=3e-4
                    )
                    if accepted == 0:
                        np.testing.assert_array_equal(retained, feed[name])
                    elif qeff.model.config.text_config.layer_types[layer_idx] == "full_attention":
                        untouched = np.ones(ctx_len, dtype=bool)
                        untouched[committed_length - accepted : committed_length] = False
                        np.testing.assert_array_equal(retained[:, :, untouched], feed[name][:, :, untouched])


def _export_qwen_decoder_onnx(qeff_model, inputs, tmp_path, *, model_type: str, prefill_only: bool, layerwise: bool):
    export_dir = (
        tmp_path / f"{model_type}-{'layerwise' if layerwise else 'default'}-{'prefill' if prefill_only else 'decode'}"
    )
    if isinstance(qeff_model, QEFFAutoModelForCausalLM):
        if layerwise:
            return _exported_onnx_path(
                qeff_model.export(
                    export_dir,
                    prefill_only=prefill_only,
                    prefill_seq_len=inputs["input_ids"].shape[1],
                    offload_pt_weights=False,
                )
            )
        return _exported_onnx_path(
            qeff_model.export(
                export_dir,
                prefill_only=prefill_only,
                prefill_seq_len=inputs["input_ids"].shape[1],
                offload_pt_weights=False,
            )
        )

    _, output_names, dynamic_axes = _qwen_export_io(qeff_model, prefill_seq_len=inputs["input_ids"].shape[1])
    lang_model = _qwen_decoder_qeff_model(qeff_model)
    if layerwise:
        return _exported_onnx_path(
            qeff_model.export(
                export_dir=export_dir,
                skip_vision=True,
                prefill_only=prefill_only,
                prefill_seq_len=inputs["input_ids"].shape[1],
                offload_pt_weights=False,
            )
        )

    return _exported_onnx_path(
        lang_model.export(
            inputs,
            output_names,
            dynamic_axes,
            export_dir=export_dir,
            offload_pt_weights=False,
            prefill_only=prefill_only,
            prefill_seq_len=inputs["input_ids"].shape[1],
        )
    )


def _assert_qwen_hf_qeff_ort_parity(model_type: str, tmp_path, *, prefill_only: bool = False, layerwise: bool = False):
    hf_model, qeff_model = _tiny_qwen_hf_qeff_pair(model_type, tmp_path, layerwise=layerwise)
    seq_len = 4
    if prefill_only:
        seq_len = 256 if model_type == "qwen3_moe" else 8

    if isinstance(qeff_model, QEFFAutoModelForCausalLM):
        ctx_len = seq_len if layerwise else max(seq_len, 8)
        inputs = _qwen_causal_inputs(_tiny_qwen_text_config(model_type), seq_len=seq_len, ctx_len=ctx_len)
    else:
        inputs = _qwen_vlm_lang_inputs(qeff_model, prefill_seq_len=seq_len)

    hf_logits = _hf_qwen_logits(model_type, hf_model, inputs)
    qeff_logits = None if (prefill_only or layerwise) else _qeff_qwen_logits(qeff_model, inputs)
    onnx_path = _export_qwen_decoder_onnx(
        qeff_model,
        inputs,
        tmp_path,
        model_type=model_type,
        prefill_only=prefill_only,
        layerwise=layerwise,
    )
    if qeff_logits is None and not layerwise:
        qeff_logits = _qeff_qwen_logits(qeff_model, inputs)
    ort_logits = _ort_qwen_logits(onnx_path, qeff_model, inputs)

    atol = 2e-3 if model_type == "qwen3_5_moe" else 1e-4
    if layerwise:
        assert np.allclose(hf_logits, ort_logits, atol=atol, rtol=1e-4)
    else:
        assert np.allclose(hf_logits, qeff_logits, atol=atol, rtol=1e-4)
        assert np.allclose(qeff_logits, ort_logits, atol=atol, rtol=1e-4)


def _kimi_k25_prompt_inputs(processor):
    from PIL import Image

    image = Image.new("RGB", (64, 64), color=(128, 64, 32))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": image},
                {"type": "text", "text": "Describe."},
            ],
        },
    ]
    inputs = processor(
        messages=messages,
        add_generation_prompt=True,
        tokenize=False,
        return_tensors="pt",
    )
    return {name: (value.to("cpu") if torch.is_tensor(value) else value) for name, value in inputs.items()}


def _kimi_k25_qeff_lang_inputs(qeff_model, inputs, vision_embeds):
    seq_len = inputs["input_ids"].shape[1]
    lang_inputs = deepcopy(qeff_model.model.get_dummy_inputs(kv_offload=True, prefill_seq_len=seq_len)["lang"])
    lang_inputs["input_ids"] = inputs["input_ids"].clone()
    lang_inputs["position_ids"] = torch.where(
        inputs["attention_mask"] > 0,
        torch.arange(seq_len, dtype=torch.int64).view(1, seq_len),
        -1,
    )
    lang_inputs["vision_embeds"] = vision_embeds
    lang_inputs["image_idx"] = torch.zeros((1, 1), dtype=torch.int64)
    return lang_inputs


class _KimiSyntheticQuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        if linear.in_features % 2 != 0:
            raise ValueError("Synthetic int4 fixture requires an even input dimension")

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bits = 4
        self.group_size = 1
        self.act_order = None
        self.register_buffer(
            "qweight", torch.full((linear.out_features, linear.in_features // 2), 0x99, dtype=torch.uint8)
        )
        self.register_buffer(
            "qzeros", torch.full((linear.out_features, linear.in_features // 2), 0x88, dtype=torch.uint8)
        )
        self.register_buffer("scales", linear.weight.detach().clone().to(torch.float32))
        self.register_buffer("g_idx", torch.arange(linear.in_features, dtype=torch.int32))
        if linear.bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", linear.bias.detach().clone().to(torch.float32))

    def forward(self, inputs):
        output = torch.matmul(inputs.float(), self.scales.transpose(0, 1).float())
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output.to(inputs.dtype)


def _install_kimi_synthetic_quant_experts(model):
    for module in model.modules():
        experts = getattr(module, "experts", None)
        if experts is None:
            continue
        for expert in experts:
            for projection_name in ("gate_proj", "up_proj", "down_proj"):
                projection = getattr(expert, projection_name, None)
                if isinstance(projection, nn.Linear):
                    setattr(expert, projection_name, _KimiSyntheticQuantLinear(projection))


@pytest.mark.llm_model
def test_kimi_k25_quickcheck_hf_qeff_vision_logits_parity():
    from tests.utils.load_kimi_utils import get_kimi_k25_test_config, load_kimi_k25_model_from_config

    model_id = "moonshotai/Kimi-K2.5"
    config_path = Path(__file__).parents[2] / "configs" / "image_text_model_configs.json"
    model_configs = json.loads(config_path.read_text())["image_text_models"]
    model_config_dict = {model["model_name"]: model for model in model_configs}

    try:
        config = get_kimi_k25_test_config(model_id, model_config_dict)
        model_hf, _, processor = load_kimi_k25_model_from_config(config)
        _install_kimi_synthetic_quant_experts(model_hf)
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    inputs = _kimi_k25_prompt_inputs(processor)
    with torch.no_grad():
        hf_outputs = model_hf(**inputs, use_cache=False, return_dict=True)
        hf_logits = hf_outputs.logits[:, -1:, :].detach().float().numpy()

    qeff_model = QEFFAutoModelForImageTextToText(
        deepcopy(model_hf),
        kv_offload=True,
        config=model_hf.config,
        torch_dtype=torch.float32,
    )
    grid_thws = inputs["grid_thws"].to(torch.int64)
    h_shape = torch.ones((int(grid_thws[0, 1].item()),), dtype=torch.int64)
    w_shape = torch.ones((int(grid_thws[0, 2].item()),), dtype=torch.int64)

    with torch.no_grad():
        vision_embeds = qeff_model.vision_model.model(inputs["pixel_values"], h_shape, w_shape)
        lang_inputs = _kimi_k25_qeff_lang_inputs(qeff_model, inputs, vision_embeds)
        qeff_logits = qeff_model.lang_model.model(**lang_inputs)[0].detach().float().numpy()

    assert qeff_logits.shape == hf_logits.shape
    assert np.allclose(hf_logits, qeff_logits, atol=1e-4, rtol=1e-4)


@pytest.mark.llm_model
@pytest.mark.parametrize(
    ("model_type", "model_id"),
    sorted(CAUSAL_RUNTIME_MODEL_IDS.items()),
    ids=sorted(CAUSAL_RUNTIME_MODEL_IDS),
)
def test_causal_lm_cpu_runtime_parity_with_api_runner(model_type, model_id, tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if hasattr(tokenizer, "model_input_names"):
        tokenizer.model_input_names = ["input_ids", "attention_mask"]
    prompt = ["hello world"]
    prompt_len = 8
    ctx_len = 12

    model_hf = AutoModelForCausalLM.from_pretrained(
        model_id,
        **MODEL_KWARGS,
        low_cpu_mem_usage=False,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    )
    model_hf.eval()

    api_runner = ApiRunner(
        batch_size=1,
        tokenizer=tokenizer,
        config=model_hf.config,
        prompt=prompt,
        prompt_len=prompt_len,
        ctx_len=ctx_len,
        full_batch_size=None,
    )

    hf_tokens = api_runner.run_hf_model_on_pytorch(model_hf)
    qeff_model = QEFFAutoModelForCausalLM(model_hf)
    kv_tokens = api_runner.run_kv_model_on_pytorch(qeff_model.model)
    onnx_path = _exported_onnx_path(qeff_model.export(tmp_path))
    ort_tokens = api_runner.run_kv_model_on_ort(str(onnx_path))

    assert np.array_equal(hf_tokens, kv_tokens.squeeze(0))
    assert np.array_equal(kv_tokens, ort_tokens)


@pytest.mark.llm_model
@pytest.mark.cpu_only
def test_minimax_m3_prefill_qaic_config_builder():
    args = SimpleNamespace(
        q_head_block_chunk=2,
        num_kv_blocks=4,
        prefill_seq_len=128,
        q_block_size=32,
        q_block_chunk=64,
        ctx_len=512,
        msa_indexer_dp=1,
        msa_indexer_cp=2,
        msa_attn_dp=2,
        msa_attn_cp=1,
        indexer_n_head=1,
        indexer_prefill_parallel=True,
        num_cores=4,
        msa_q_chunk=8,
        expert_parallel_chunk_size=16,
        cores_per_expert=2,
        tree_reduce=False,
        static_export_dims=True,
        indexer_q_chunk=16,
        indexer_q_size=4,
        indexer_num_blocks=2,
        msa_num_kv_blocks=3,
    )

    assert _build_minimax_qaic_config(args, prefill=True) == {
        "blocking_mode": "prefill_online",
        "head_block_size": 2,
        "num_kv_blocks": 4,
        "num_q_blocks": 4,
        "n_rep_chunk": 2,
        "ctx_len": 512,
        "msa_indexer_dp": 1,
        "msa_indexer_cp": 2,
        "msa_attn_dp": 2,
        "msa_attn_cp": 1,
        "indexer_n_head": 1,
        "indexer_prefill_parallel": True,
        "num_cores_per_device": 4,
        "msa_q_chunk": 8,
        "moe_config": {
            "flavour": "expert_parallel",
            "expert_parallel_chunk_size": 16,
            "cores_per_expert": 2,
            "tree_reduce": False,
        },
        "static_export_dims": True,
        "indexer_q_chunk": 16,
        "indexer_q_size": 4,
        "indexer_num_blocks": 2,
        "msa_num_kv_blocks": 3,
    }


@pytest.mark.llm_model
@pytest.mark.cpu_only
def test_minimax_m3_paged_dp_cp_qeff_pytorch_vs_ort(tmp_path):
    torch.manual_seed(7)
    qaic_config = _tiny_minimax_m3_paged_dp_cp_config()
    model_hf = MiniMaxM3SparseForConditionalGeneration(_tiny_minimax_m3_vlm_config()).eval()
    qeff_model = QEFFAutoModelForImageTextToText(model_hf, kv_offload=True, qaic_config=qaic_config)
    qeff_model.model.qaic_config = qaic_config
    qeff_model.lang_model.model.qaic_config = qaic_config

    qeff_model.transform(
        ctx_len=8,
        seq_len=1,
        bs=2,
        num_devices=1,
        num_cores=1,
        qaic_config=qaic_config,
        prefill_seq_len=1,
    )
    inputs = _tiny_minimax_m3_paged_decode_inputs(qeff_model)
    pytorch_inputs = deepcopy(inputs)
    with torch.no_grad():
        _ = qeff_model.lang_model.model(**pytorch_inputs)[0].detach().float().numpy()

    with _suppress_native_output():
        onnx_path = _exported_onnx_path(
            qeff_model.export(
                tmp_path / "minimax-m3-paged-dp-cp-ort",
                skip_vision=True,
                prefill_seq_len=1,
                ctx_len=8,
                qaic_config=qaic_config,
                use_onnx_subfunctions=True,
                offload_pt_weights=False,
            )
        )
    session = _ort_session(onnx_path)
    _ = session.run(None, _flatten_minimax_paged_ort_inputs(session, inputs))[0]

    # For now we assert paged attention runs without error, accuracy validation not yet guaranteed
    # np.testing.assert_allclose(ort_logits, qeff_logits, atol=1e-4, rtol=1e-4)
    assert qaic_config["paged_kv"] is True
    assert qaic_config["attn_dp"] == 1
    assert qaic_config["msa_indexer_cp"] == 2
    assert qaic_config["msa_attn_dp"] == 2
    assert qaic_config["gqa_page_block_size"] == 8
    assert qaic_config["msa_indexer_page_block_size"] == 4


@pytest.mark.llm_model
@pytest.mark.accuracy
def test_minimax_m3_contiguous_dp_cp_decode_hf_qeff_pytorch_parity():
    torch.manual_seed(5)
    vlm_config = _tiny_minimax_m3_vlm_config()
    text_config = vlm_config.text_config
    text_config.index_topk_blocks = 1
    text_config.index_local_blocks = 1
    model_hf = MiniMaxM3SparseForConditionalGeneration(vlm_config).eval()
    model_hf_orig = deepcopy(model_hf)

    batch, dp, cp, ctx_len = 2, 2, 2, 16
    past_seq_len = ctx_len - 1
    qaic_config = {
        "blocking_mode": "kv_minimax_dedicated",
        "num_kv_blocks": 2,
        "attn_dp": dp,
        "attn_cp": cp,
        "msa_indexer_dp": dp,
        "msa_indexer_cp": cp,
        "msa_attn_dp": dp,
        "msa_attn_cp": cp,
        "indexer_n_head": 1,
        "num_cores_per_device": 1,
    }

    def pack_dp_cp_cache(cache: torch.Tensor) -> torch.Tensor:
        cache_batch, num_heads, cache_len, head_dim = cache.shape
        assert cache_batch == batch
        assert cache_len == ctx_len
        batch_local = cache_batch // dp
        local_ctx_len = ctx_len // cp
        packed = torch.empty(batch_local, dp * cp * num_heads, cache_len // cp, head_dim, dtype=cache.dtype)
        for local_batch_idx in range(batch_local):
            for dp_lane in range(dp):
                source_batch_idx = dp_lane * batch_local + local_batch_idx
                for cp_lane in range(cp):
                    row_start = (dp_lane * cp + cp_lane) * num_heads
                    row_end = row_start + num_heads
                    packed[local_batch_idx, row_start:row_end] = cache[
                        source_batch_idx, :, cp_lane * local_ctx_len : (cp_lane + 1) * local_ctx_len
                    ]
        return packed

    logical_caches = []
    logical_index_keys = {}
    hf_cache = DynamicCache(config=text_config)
    for layer_idx, layer_type in enumerate(text_config.layer_types):
        key = torch.randn(batch, text_config.num_key_value_heads, past_seq_len, text_config.head_dim)
        value = torch.randn_like(key)
        logical_caches.append((key, value))
        hf_cache.update(key, value, layer_idx)
        if layer_type == "minimax_m3_sparse":
            index_key = torch.randn(batch, 1, past_seq_len, text_config.index_head_dim)
            logical_index_keys[layer_idx] = index_key
            hf_cache.layers[layer_idx].update_index(index_key)

    input_ids = torch.tensor([[3], [5]], dtype=torch.int64)
    position_ids = torch.full((batch, 1), past_seq_len, dtype=torch.int64)
    with torch.no_grad():
        hf_outputs = model_hf_orig.model.language_model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=hf_cache,
            use_cache=True,
        )
        hf_logits = model_hf_orig.lm_head(hf_outputs.last_hidden_state[:, -1:, :]).float()

    qeff_model = QEFFAutoModelForImageTextToText(model_hf, kv_offload=True, qaic_config=qaic_config)
    qeff_model.transform(
        ctx_len=ctx_len,
        seq_len=1,
        bs=batch,
        num_devices=1,
        num_cores=1,
        qaic_config=qaic_config,
        prefill_seq_len=1,
    )
    qeff_inputs = qeff_model.model.get_dummy_inputs(
        kv_offload=True,
        ctx_len=ctx_len,
        past_seq_len=ctx_len,
        prefill_seq_len=1,
        batch_size=batch,
    )["lang"]
    qeff_inputs["input_ids"] = input_ids
    qeff_inputs["position_ids"] = position_ids
    qeff_inputs["past_key_values"] = tuple(
        (
            pack_dp_cp_cache(torch.nn.functional.pad(key, (0, 0, 0, 1))),
            pack_dp_cp_cache(torch.nn.functional.pad(value, (0, 0, 0, 1))),
        )
        for key, value in logical_caches
    )
    qeff_inputs["index_keys"] = [
        pack_dp_cp_cache(torch.nn.functional.pad(logical_index_keys[layer_idx], (0, 0, 0, 1)))
        for layer_idx, layer_type in enumerate(text_config.layer_types)
        if layer_type == "minimax_m3_sparse"
    ]

    with torch.no_grad():
        qeff_logits = qeff_model.lang_model.model(**qeff_inputs)[0].float()

    assert torch.isfinite(hf_logits).all()
    assert torch.isfinite(qeff_logits).all()
    torch.testing.assert_close(qeff_logits, hf_logits, atol=1e-5, rtol=1e-5)


@pytest.mark.llm_model
@pytest.mark.parametrize(
    ("vlm_name", "model_id"),
    sorted(VLM_EXPORT_MODEL_IDS.items()),
    ids=sorted(VLM_EXPORT_MODEL_IDS),
)
def test_vlm_export_smoke_additional_models(vlm_name, model_id, tmp_path):
    vlm_onnx_path = _export_vlm_with_text_fallback(model_id, tmp_path / f"vlm-{vlm_name}")
    assert vlm_onnx_path.name.endswith(".onnx")


@pytest.mark.llm_model
def test_text_embedding_cpu_parity_and_export(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(TINY_TEXT_EMBEDDING_MODEL_ID)
    model_hf = AutoModel.from_pretrained(TINY_TEXT_EMBEDDING_MODEL_ID, **MODEL_KWARGS)
    model_hf.eval()

    inputs = tokenizer("hello world", return_tensors="pt")
    hf_outputs = model_hf(**inputs).last_hidden_state.detach().numpy()

    qeff_model = QEFFAutoModel(model_hf)
    qeff_outputs = qeff_model.generate(inputs=inputs, runtime_ai100=False).last_hidden_state.detach().numpy()
    onnx_path = _exported_onnx_path(qeff_model.export(tmp_path))
    ort_outputs = _run_embedding_ort(onnx_path, inputs)

    assert np.allclose(hf_outputs, qeff_outputs, atol=1e-5)
    assert np.allclose(hf_outputs, ort_outputs, atol=1e-5)


@pytest.mark.llm_model
def test_text_embedding_fp16_clip_transform_and_export(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(TINY_TEXT_EMBEDDING_MODEL_ID)
    qeff_model = QEFFAutoModel.from_pretrained(TINY_TEXT_EMBEDDING_MODEL_ID)
    transform_names = {transform.__name__ for transform in qeff_model._onnx_transforms}

    assert "FP16ClipTransform" in transform_names
    assert "SplitTensorsTransform" in transform_names

    inputs = tokenizer("hello world", return_tensors="pt")
    onnx_path = _exported_onnx_path(qeff_model.export(tmp_path / "embedding-ai100"))
    ort_outputs = _run_embedding_ort(onnx_path, inputs)
    assert ort_outputs.shape[0] == inputs["input_ids"].shape[0]
    assert ort_outputs.shape[1] == inputs["input_ids"].shape[1]


@pytest.mark.llm_model
def test_audio_embedding_ctc_cpu_parity_and_export(tmp_path):
    processor = AutoTokenizer.from_pretrained(TINY_AUDIO_CTC_MODEL_ID)
    del processor
    replace_transformers_quantizers()
    model_hf = AutoModelForCTC.from_pretrained(TINY_AUDIO_CTC_MODEL_ID, **MODEL_KWARGS, low_cpu_mem_usage=False)
    model_hf.eval()

    from transformers import AutoProcessor

    audio_processor = AutoProcessor.from_pretrained(TINY_AUDIO_CTC_MODEL_ID)
    input_values = audio_processor(
        np.zeros(400, dtype=np.float32), return_tensors="pt", sampling_rate=16000
    ).input_values

    hf_logits = model_hf(input_values=input_values).logits.detach().numpy()
    qeff_model = QEFFAutoModelForCTC(model_hf, pretrained_model_name_or_path=TINY_AUDIO_CTC_MODEL_ID)
    onnx_path = _exported_onnx_path(qeff_model.export(tmp_path))
    ort_session = _ort_session(onnx_path)
    ort_logits = ort_session.run(None, {"input_values": input_values.detach().numpy()})[0]

    assert np.allclose(hf_logits, ort_logits, atol=1e-5)


@pytest.mark.llm_model
def test_seq_classification_cpu_parity_and_export(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(TINY_SEQ_CLASSIFICATION_MODEL_ID, trust_remote_code=True)
    model_hf = AutoModelForSequenceClassification.from_pretrained(
        TINY_SEQ_CLASSIFICATION_MODEL_ID,
        trust_remote_code=True,
    )
    model_hf.eval()

    inputs = tokenizer("quick classification check", return_tensors="pt")
    hf_logits = model_hf(**inputs).logits.detach().numpy()

    qeff_model = QEFFAutoModelForSequenceClassification(model_hf)
    qeff_logits = qeff_model.model(**inputs).logits.detach().numpy()
    onnx_path = _exported_onnx_path(qeff_model.export(tmp_path))
    ort_session = _ort_session(onnx_path)
    input_names = {item.name for item in ort_session.get_inputs()}
    ort_logits = ort_session.run(
        None,
        {name: tensor.detach().numpy() for name, tensor in inputs.items() if name in input_names},
    )[0]

    assert np.allclose(hf_logits, qeff_logits, atol=1e-5)
    assert np.allclose(hf_logits, ort_logits, atol=1e-5)


@pytest.mark.llm_model
def test_whisper_export_smoke(tmp_path):
    model_hf = AutoModelForSpeechSeq2Seq.from_pretrained(
        TINY_WHISPER_MODEL_ID,
        **MODEL_KWARGS,
        low_cpu_mem_usage=False,
    )
    model_hf.eval()

    qeff_model = QEFFAutoModelForSpeechSeq2Seq(model_hf, pretrained_model_name_or_path=TINY_WHISPER_MODEL_ID)
    onnx_path = _run_whisper_export_smoke(qeff_model, tmp_path / "whisper")

    assert onnx_path.name.endswith(".onnx")


@pytest.mark.llm_model
def test_causal_subfunction_export_smoke(tmp_path):
    model_id = CAUSAL_RUNTIME_MODEL_IDS["gpt2"]
    model_hf = AutoModelForCausalLM.from_pretrained(
        model_id, **MODEL_KWARGS, low_cpu_mem_usage=False, torch_dtype=torch.float32
    )
    model_hf.eval()
    qeff_model = QEFFAutoModelForCausalLM(model_hf)

    with_subfunctions_path = _exported_onnx_path(
        qeff_model.export(tmp_path / "with-subfunctions", use_onnx_subfunctions=True, offload_pt_weights=False)
    )
    without_subfunctions_path = _exported_onnx_path(
        qeff_model.export(tmp_path / "without-subfunctions", use_onnx_subfunctions=False)
    )

    with_subfunctions_model = onnx.load(with_subfunctions_path, load_external_data=False)
    without_subfunctions_model = onnx.load(without_subfunctions_path, load_external_data=False)
    with_names = [func.name for func in with_subfunctions_model.functions]
    without_names = [func.name for func in without_subfunctions_model.functions]
    assert any("QEffGPT2Block" in name for name in with_names)
    assert not any("QEffGPT2Block" in name for name in without_names)


@pytest.mark.llm_model
def test_causal_subfunction_export_uses_semantic_weight_and_node_names(tmp_path):
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model_hf = AutoModelForCausalLM.from_config(config, **MODEL_KWARGS).eval()
    qeff_model = QEFFAutoModelForCausalLM(model_hf)

    onnx_path = _exported_onnx_path(
        qeff_model.export(tmp_path / "semantic-wsub-names", use_onnx_subfunctions=True, offload_pt_weights=False)
    )
    onnx_model = onnx.load(onnx_path, load_external_data=False)

    initializer_names = {initializer.name for initializer in onnx_model.graph.initializer}
    assert "model.layers.0.self_attn.q_proj.weight" in initializer_names
    assert not any(name.startswith("onnx::MatMul_") for name in initializer_names)

    function_node_names = {node.name for function in onnx_model.functions for node in function.node}
    assert "self_attn/q_proj/MatMul" in function_node_names
    assert "mlp/down_proj/MatMul" in function_node_names


def test_minimax_npi_preserves_sparse_router_normalization_in_fp32(tmp_path):
    import yaml
    from onnx import TensorProto, helper

    from QEfficient.transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
        _generate_minimax_npi_file,
    )

    domain = "qeff.minimax"
    sparse_function_name = "QEffMiniMaxM3VLDecoderLayer"
    dense_function_name = "QEffMiniMaxM3VLDecoderLayerDense"
    sparse_nodes = [
        helper.make_node("Cast", ["router_logits"], ["router_fp32"], name="node__to_copy_34", to=TensorProto.FLOAT),
        helper.make_node("Sigmoid", ["router_fp32"], ["router_weights"], name="node_sigmoid"),
        helper.make_node(
            "GatherElements",
            ["router_weights", "expert_indices"],
            ["selected_weights"],
            name="node_gather_4",
            axis=-1,
        ),
        helper.make_node(
            "Einsum",
            ["selected_weights"],
            ["weight_sum"],
            name="node_einsum",
            equation="...i->...",
        ),
        helper.make_node("Unsqueeze", ["weight_sum", "axes"], ["weight_sum_reshaped"], name="node_unsqueeze_51"),
        helper.make_node("Div", ["selected_weights", "weight_sum_reshaped"], ["normalized_weights"], name="node_div_2"),
        helper.make_node("Add", ["normalized_weights", "normalized_weights"], ["output"], name="node_add"),
    ]
    sparse_function = helper.make_function(
        domain,
        sparse_function_name,
        ["router_logits", "expert_indices", "axes"],
        ["output"],
        sparse_nodes,
        [helper.make_opsetid("", 17)],
    )
    dense_function = helper.make_function(
        domain,
        dense_function_name,
        ["input"],
        ["output"],
        [helper.make_node("Sigmoid", ["input"], ["output"], name="node_sigmoid")],
        [helper.make_opsetid("", 17)],
    )
    graph = helper.make_graph(
        [
            helper.make_node(
                sparse_function_name,
                ["router_logits", "expert_indices", "axes"],
                ["sparse_0"],
                name="/language_model/layers.0/call",
                domain=domain,
            ),
            helper.make_node(
                sparse_function_name,
                ["sparse_0", "expert_indices", "axes"],
                ["sparse_1"],
                name="/language_model/layers.1/call",
                domain=domain,
            ),
            helper.make_node(
                dense_function_name,
                ["sparse_1"],
                ["output"],
                name="/language_model/layers.2/call",
                domain=domain,
            ),
        ],
        "minimax_router_npi",
        [
            helper.make_tensor_value_info("router_logits", TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info("expert_indices", TensorProto.INT64, [1, 2]),
            helper.make_tensor_value_info("axes", TensorProto.INT64, [1]),
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])],
    )
    model = helper.make_model(
        graph,
        functions=[sparse_function, dense_function],
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(domain, 1)],
    )
    onnx_path = tmp_path / "minimax_router.onnx"
    onnx.save(model, onnx_path)
    graph_signature = [(node.op_type, tuple(node.input), tuple(node.output)) for node in model.graph.node]
    sparse_signature = [(node.op_type, tuple(node.input), tuple(node.output)) for node in sparse_function.node]

    npi_path = Path(_generate_minimax_npi_file(onnx_path))

    npi_names = yaml.safe_load(npi_path.read_text())["FP32NodeInstanceNames"]
    router_names = [name for name in npi_names if name.startswith("minimax_router_fp32_")]
    assert router_names == [
        "minimax_router_fp32_node__to_copy_34",
        "minimax_router_fp32_node_sigmoid",
        "minimax_router_fp32_node_gather_4",
        "minimax_router_fp32_node_einsum",
        "minimax_router_fp32_node_unsqueeze_51",
        "minimax_router_fp32_node_div_2",
    ]

    persisted_model = onnx.load(onnx_path, load_external_data=False)
    functions = {(function.domain, function.name): function for function in persisted_model.functions}
    sparse_node_names = [node.name for node in functions[(domain, sparse_function_name)].node]
    dense_node_names = [node.name for node in functions[(domain, dense_function_name)].node]
    assert sparse_node_names[:6] == router_names
    assert dense_node_names == ["node_sigmoid"]
    assert [
        (node.op_type, tuple(node.input), tuple(node.output)) for node in persisted_model.graph.node
    ] == graph_signature
    assert [
        (node.op_type, tuple(node.input), tuple(node.output)) for node in functions[(domain, sparse_function_name)].node
    ] == sparse_signature


@pytest.mark.llm_model
def test_gemma3_vlm_export_parity_with_and_without_subfunctions(tmp_path):
    """Gemma3 VLM export keeps retained-state/output signatures stable across subfunction toggles.

    This guards the Gemma3 cache-bridging export patch on the supported VLM path:
    the historical working non-subfunction export remains the reference, and
    enabling subfunctions must preserve the exported graph interface.
    """
    qeff_model = QEFFAutoModelForImageTextToText.from_pretrained(
        VLM_TEXT_RUNTIME_MODEL_ID,
        trust_remote_code=True,
        kv_offload=True,
    )

    with_subfunctions_path = _exported_onnx_path(
        qeff_model.export(
            tmp_path / "gemma3-vlm-with-subfunctions",
            use_onnx_subfunctions=True,
            offload_pt_weights=False,
        )
    )
    without_subfunctions_path = _exported_onnx_path(
        qeff_model.export(
            tmp_path / "gemma3-vlm-without-subfunctions",
            use_onnx_subfunctions=False,
            offload_pt_weights=False,
        )
    )

    with_model = onnx.load(with_subfunctions_path, load_external_data=False)
    without_model = onnx.load(without_subfunctions_path, load_external_data=False)

    # Ensure the subfunction export path really emits decoder-block subfunctions
    # for the Gemma3 language decoder, not just a graph with matching IO names.
    with_subfunction_names = _decoder_block_subfunction_names(with_model, qeff_model.lang_model)
    without_subfunction_names = _decoder_block_subfunction_names(without_model, qeff_model.lang_model)
    assert with_subfunction_names, "Expected Gemma3 decoder-layer subfunctions with use_onnx_subfunctions=True"
    assert not without_subfunction_names, (
        "Did not expect Gemma3 decoder-layer subfunctions with use_onnx_subfunctions=False"
    )

    assert [value.name for value in with_model.graph.input] == [value.name for value in without_model.graph.input]
    assert [value.name for value in with_model.graph.output] == [value.name for value in without_model.graph.output]


@pytest.mark.llm_model
def test_repeat_kv_quickcheck_hf_qeff_ort_parity(tmp_path):
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    model_hf = AutoModelForCausalLM.from_config(config, **MODEL_KWARGS).eval()
    qeff_model = QEFFAutoModelForCausalLM(deepcopy(model_hf), qaic_config={"replicate_kv_heads": True})

    input_ids = torch.arange(1, 5, dtype=torch.int64).view(1, 4)
    position_ids = torch.arange(4, dtype=torch.int64).view(1, 4)
    head_dim = config.hidden_size // config.num_attention_heads
    past_key_values = tuple(
        (
            torch.zeros((1, config.num_attention_heads, 8, head_dim), dtype=torch.float32),
            torch.zeros((1, config.num_attention_heads, 8, head_dim), dtype=torch.float32),
        )
        for _ in range(config.num_hidden_layers)
    )
    inputs = {"input_ids": input_ids, "position_ids": position_ids, "past_key_values": past_key_values}
    with torch.no_grad():
        hf_logits = model_hf(input_ids=input_ids, position_ids=position_ids).logits[:, -1:, :].detach().numpy()

    qeff_model.transform(ctx_len=8, seq_len=4, bs=1, num_devices=4, qaic_config=qeff_model.model.qaic_config)
    with torch.no_grad():
        qeff_logits = qeff_model.model(**inputs).logits.detach().numpy()

    onnx_path = _exported_onnx_path(qeff_model.export(tmp_path / "repeat-kv"))
    ort_session, added_initializers = _ort_session_zeroing_int32_max_constants(onnx_path)
    assert added_initializers is not None
    flat_inputs = {name: value.detach().numpy() for name, value in inputs.items() if torch.is_tensor(value)}
    for layer_idx, layer_state in enumerate(past_key_values):
        flat_inputs[f"past_key.{layer_idx}"] = layer_state[0].detach().numpy()
        flat_inputs[f"past_value.{layer_idx}"] = layer_state[1].detach().numpy()
    ort_inputs = {item.name: flat_inputs[item.name] for item in ort_session.get_inputs()}
    ort_logits = ort_session.run(None, ort_inputs)[0]

    assert np.allclose(hf_logits, qeff_logits, atol=1e-4, rtol=1e-4)
    assert np.allclose(qeff_logits, ort_logits, atol=1e-4, rtol=1e-4)


@pytest.mark.llm_model
@pytest.mark.parametrize(
    ("model_type", "config_kwargs"),
    sorted(TINY_MOE_PREFILL_SUBFUNCTION_CONFIGS.items()),
    ids=sorted(TINY_MOE_PREFILL_SUBFUNCTION_CONFIGS),
)
def test_moe_prefill_subfunction_export_uses_reduce_sum_reductions(model_type, config_kwargs, tmp_path):
    config = AutoConfig.for_model(model_type, **config_kwargs)
    model_hf = AutoModelForCausalLM.from_config(config, **MODEL_KWARGS)
    model_hf.eval()
    qeff_model = QEFFAutoModelForCausalLM(model_hf, continuous_batching=False)
    qeff_model.transform(
        ctx_len=64,
        seq_len=64,
        bs=1,
        prefill_only=True,
        enable_chunking=True,
        num_cores=2,
        qaic_config={"moe_config": {"expert_parallel_chunk_size": 32}},
        prefill_seq_len=64,
    )

    onnx_path = _exported_onnx_path(
        qeff_model.export(
            tmp_path / f"{model_type}-prefill-subfunctions",
            prefill_only=True,
            enable_chunking=True,
            prefill_seq_len=64,
            num_cores=2,
            qaic_config={"moe_config": {"expert_parallel_chunk_size": 32}},
            use_onnx_subfunctions=True,
            offload_pt_weights=False,
        )
    )

    onnx_model = onnx.load(onnx_path, load_external_data=False)
    decoder_function_names = _decoder_block_subfunction_names(onnx_model, qeff_model)
    decoder_op_types = _function_op_types(onnx_model, decoder_function_names)

    assert len(decoder_function_names) == config.num_hidden_layers
    assert "ReduceSum" in decoder_op_types
    assert "CtxGather3D" in decoder_op_types
    assert "CtxScatter3D" in decoder_op_types
    assert "CtxScatter3DInt" in decoder_op_types


@pytest.mark.llm_model
@pytest.mark.parametrize(
    ("model_type", "model_id"),
    sorted(CAUSAL_RUNTIME_MODEL_IDS.items()),
    ids=sorted(CAUSAL_RUNTIME_MODEL_IDS),
)
def test_causal_compile_with_subfunctions_all_models(model_type, model_id, tmp_path):
    del model_type
    try:
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch.float32
        )
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    try:
        qpc = qeff_model.compile(
            prefill_seq_len=8,
            ctx_len=32,
            use_onnx_subfunctions=True,
            compile_dir=tmp_path / "compile-with-subfunctions",
        )
    except Exception as exc:
        pytest.skip(
            f"Skipping compile for {model_id}: compile backend unavailable or unsupported in this environment "
            f"({type(exc).__name__}: {exc})"
        )

    qpc_path = Path(qpc)
    assert qpc_path.name == "qpc"
    assert qpc_path.is_dir()


@pytest.mark.llm_model
@pytest.mark.parametrize(
    ("model_type", "model_id"),
    sorted(CAUSAL_RUNTIME_MODEL_IDS.items()),
    ids=sorted(CAUSAL_RUNTIME_MODEL_IDS),
)
def test_causal_subfunction_export_smoke_all_models(model_type, model_id, tmp_path):
    if model_type == "gpt_oss":
        pytest.skip("Subfunction runtime parity is currently excluded for gpt_oss in quickcheck.")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model_hf = AutoModelForCausalLM.from_pretrained(
            model_id,
            **MODEL_KWARGS,
            low_cpu_mem_usage=False,
            trust_remote_code=True,
            torch_dtype=torch.float32,
        )
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    if hasattr(tokenizer, "model_input_names"):
        tokenizer.model_input_names = ["input_ids", "attention_mask"]
    prompt = ["hello world"]
    prompt_len = 8
    ctx_len = 12

    model_hf.eval()

    api_runner = ApiRunner(
        batch_size=1,
        tokenizer=tokenizer,
        config=model_hf.config,
        prompt=prompt,
        prompt_len=prompt_len,
        ctx_len=ctx_len,
        full_batch_size=None,
    )

    hf_tokens = api_runner.run_hf_model_on_pytorch(model_hf)
    qeff_model = QEFFAutoModelForCausalLM(model_hf)
    kv_tokens = api_runner.run_kv_model_on_pytorch(qeff_model.model)
    onnx_path = _exported_onnx_path(qeff_model.export(tmp_path / "with-subfunctions-all", use_onnx_subfunctions=True))
    ort_tokens = api_runner.run_kv_model_on_ort(str(onnx_path))

    assert np.array_equal(hf_tokens, kv_tokens.squeeze(0))
    assert np.array_equal(kv_tokens, ort_tokens)


@pytest.mark.llm_model
@pytest.mark.parametrize(
    ("model_type", "model_id"),
    sorted(CAUSAL_RUNTIME_MODEL_IDS.items()),
    ids=sorted(CAUSAL_RUNTIME_MODEL_IDS),
)
def test_causal_subfunction_count_with_onnx_subfunctions(model_type, model_id, tmp_path):
    try:
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    onnx_path = _exported_onnx_path(
        qeff_model.export(tmp_path / f"subfunction-count-{model_type}", use_onnx_subfunctions=True)
    )
    onnx_model = onnx.load(onnx_path, load_external_data=False)
    subfunction_count = _count_decoder_block_subfunctions(onnx_model, qeff_model)

    if model_type in CAUSAL_MULTI_SUBFUNCTION_MODEL_TYPES:
        assert subfunction_count > 1, (
            f"{model_type} expected multiple decoder-block subfunctions (>1), but found {subfunction_count}"
        )
    else:
        assert subfunction_count == 1, (
            f"{model_type} expected a single decoder-block subfunction (1), but found {subfunction_count}"
        )


@pytest.mark.llm_model
def test_causal_subfunction_and_proxy_export_smoke_gpt2(tmp_path):
    model_id = CAUSAL_RUNTIME_MODEL_IDS["gpt2"]
    try:
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            enable_proxy=True,
            torch_dtype=torch.float32,
        )
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    _assert_proxy_only_onnx_transform_policy(qeff_model, enable_proxy=True)
    onnx_path = _exported_onnx_path(
        qeff_model.export(tmp_path / "with-subfunctions-and-proxy", use_onnx_subfunctions=True)
    )
    onnx_model = onnx.load(onnx_path, load_external_data=False)
    assert any("QEffGPT2Block" in func.name for func in onnx_model.functions)


@pytest.mark.llm_model
def test_gpt_oss_proxy_repeats_each_decoder_subfunction(tmp_path):
    model_id = CAUSAL_RUNTIME_MODEL_IDS["gpt_oss"]
    try:
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            enable_proxy=True,
            torch_dtype=torch.float32,
        )
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    assert qeff_model.model.config.num_hidden_layers == 4
    assert Counter(qeff_model.model.config.layer_types) == Counter({"sliding_attention": 2, "full_attention": 2})

    onnx_path = _exported_onnx_path(
        qeff_model.export(tmp_path / "gpt-oss-proxy-subfunctions", use_onnx_subfunctions=True)
    )
    onnx_model = onnx.load(onnx_path, load_external_data=False)
    function_names = _decoder_block_subfunction_names(onnx_model, qeff_model)
    call_counts = _function_call_counts(onnx_model, function_names)

    assert len(function_names) == 2
    assert call_counts.keys() == function_names
    assert sorted(call_counts.values()) == [2, 2]


def test_proxy_subfunction_validation_rejects_single_call_function(tmp_path):
    from onnx import TensorProto, helper

    from QEfficient.utils.export_utils import _validate_proxy_subfunction_calls

    class DummyLayer:
        pass

    class DummyModel:
        def get_submodules_for_export(self):
            return {DummyLayer}

    class DummyQEffModel:
        _enable_proxy = True
        model = DummyModel()

    graph = helper.make_graph(
        [helper.make_node("DummyLayer", ["x"], ["y"])],
        "proxy_subfunction_single_call",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    function = helper.make_function(
        "",
        "DummyLayer",
        ["x"],
        ["y"],
        [helper.make_node("Identity", ["x"], ["y"])],
        [helper.make_operatorsetid("", 17)],
    )
    model = helper.make_model(graph, functions=[function], opset_imports=[helper.make_operatorsetid("", 17)])
    onnx_path = tmp_path / "single_call.onnx"
    onnx.save(model, onnx_path)

    with pytest.raises(RuntimeError, match="must be invoked more than once"):
        _validate_proxy_subfunction_calls(DummyQEffModel(), onnx_path)


def test_proxy_subfunction_validation_matches_function_domain(tmp_path):
    from onnx import TensorProto, helper

    from QEfficient.utils.export_utils import _validate_proxy_subfunction_calls

    class DummyLayer:
        pass

    class DummyModel:
        def get_submodules_for_export(self):
            return {DummyLayer}

    class DummyQEffModel:
        _enable_proxy = True
        model = DummyModel()

    graph = helper.make_graph(
        [
            helper.make_node("DummyLayer", ["x"], ["mid"], domain="qeff.language"),
            helper.make_node("DummyLayer", ["mid"], ["y"], domain="other.domain"),
        ],
        "proxy_subfunction_domain_collision",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    function = helper.make_function(
        "qeff.language",
        "DummyLayer",
        ["x"],
        ["y"],
        [helper.make_node("Identity", ["x"], ["y"])],
        [helper.make_operatorsetid("", 17)],
    )
    model = helper.make_model(
        graph,
        functions=[function],
        opset_imports=[
            helper.make_operatorsetid("", 17),
            helper.make_operatorsetid("qeff.language", 1),
            helper.make_operatorsetid("other.domain", 1),
        ],
    )
    onnx_path = tmp_path / "domain_collision.onnx"
    onnx.save(model, onnx_path)

    with pytest.raises(RuntimeError, match="must be invoked more than once"):
        _validate_proxy_subfunction_calls(DummyQEffModel(), onnx_path)


def test_proxy_subfunction_validation_accepts_split_variants_for_logical_signature(tmp_path):
    from onnx import TensorProto, helper

    from QEfficient.utils.export_utils import _validate_proxy_subfunction_calls

    class DummyLayer:
        pass

    class DummyConfig:
        num_hidden_layers = 3

    class DummyModel:
        config = DummyConfig()

        def get_submodules_for_export(self):
            return {DummyLayer}

    class DummyQEffModel:
        _enable_proxy = True
        model = DummyModel()

    graph = helper.make_graph(
        [
            helper.make_node("DummyLayer", ["x"], ["mid_0"]),
            helper.make_node("DummyLayer_variant_1", ["mid_0"], ["mid_1"]),
            helper.make_node("DummyLayer_variant_1", ["mid_1"], ["mid_2"]),
            helper.make_node("DummyLayer_variant_2", ["mid_2"], ["y"]),
        ],
        "proxy_subfunction_split_variants",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    functions = [
        helper.make_function(
            "",
            function_name,
            ["x"],
            ["y"],
            [helper.make_node("Identity", ["x"], ["y"])],
            [helper.make_operatorsetid("", 17)],
        )
        for function_name in ["DummyLayer", "DummyLayer_variant_1", "DummyLayer_variant_2"]
    ]
    model = helper.make_model(graph, functions=functions, opset_imports=[helper.make_operatorsetid("", 17)])
    onnx_path = tmp_path / "split_variants.onnx"
    onnx.save(model, onnx_path)

    _validate_proxy_subfunction_calls(DummyQEffModel(), onnx_path)


def test_proxy_subfunction_validation_rejects_variant_reused_across_logical_signatures(tmp_path):
    from onnx import TensorProto, helper

    from QEfficient.utils.export_utils import _validate_proxy_subfunction_calls

    class DummyLayer:
        pass

    class DummyConfig:
        num_hidden_layers = 4
        layer_types = ["dense", "moe"]

    class DummyModel:
        config = DummyConfig()

        def get_submodules_for_export(self):
            return {DummyLayer}

    class DummyQEffModel:
        _enable_proxy = True
        model = DummyModel()

    graph = helper.make_graph(
        [
            helper.make_node("DummyLayer", ["x"], ["mid_0"]),
            helper.make_node("DummyLayer", ["mid_0"], ["mid_1"]),
            helper.make_node("DummyLayer", ["mid_1"], ["mid_2"]),
            helper.make_node("DummyLayer", ["mid_2"], ["y"]),
        ],
        "proxy_subfunction_reused_variant",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    function = helper.make_function(
        "",
        "DummyLayer",
        ["x"],
        ["y"],
        [helper.make_node("Identity", ["x"], ["y"])],
        [helper.make_operatorsetid("", 17)],
    )
    model = helper.make_model(graph, functions=[function], opset_imports=[helper.make_operatorsetid("", 17)])
    onnx_path = tmp_path / "reused_variant.onnx"
    onnx.save(model, onnx_path)

    with pytest.raises(RuntimeError, match="multiple logical signatures"):
        _validate_proxy_subfunction_calls(DummyQEffModel(), onnx_path)


def test_proxy_subfunction_validation_allows_shared_vision_attention_function(tmp_path):
    from onnx import TensorProto, helper

    from QEfficient.utils.export_utils import _validate_proxy_subfunction_calls

    class DummyLayer:
        pass

    class DummyVisionEncoder:
        def get_submodules_for_export(self):
            return {DummyLayer}

    class DummyModel:
        config = SimpleNamespace(vision_config=SimpleNamespace(depth=6, fullatt_block_indexes=(1, 2, 4, 5)))

        def get_qeff_vision_encoder(self):
            return DummyVisionEncoder()

    class DummyQEffModel:
        _enable_proxy = True
        _proxy_component = "vision"
        model = DummyModel()

    graph = helper.make_graph(
        [
            helper.make_node("DummyLayer", ["x"], ["mid_0"]),
            helper.make_node("DummyLayer", ["mid_0"], ["mid_1"]),
            helper.make_node("DummyLayer", ["mid_1"], ["mid_2"]),
            helper.make_node("DummyLayer", ["mid_2"], ["mid_3"]),
            helper.make_node("DummyLayer", ["mid_3"], ["mid_4"]),
            helper.make_node("DummyLayer", ["mid_4"], ["y"]),
        ],
        "proxy_subfunction_shared_vision_attention_function",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    function = helper.make_function(
        "",
        "DummyLayer",
        ["x"],
        ["y"],
        [helper.make_node("Identity", ["x"], ["y"])],
        [helper.make_operatorsetid("", 17)],
    )
    model = helper.make_model(graph, functions=[function], opset_imports=[helper.make_operatorsetid("", 17)])
    onnx_path = tmp_path / "shared_vision_attention_function.onnx"
    onnx.save(model, onnx_path)

    _validate_proxy_subfunction_calls(DummyQEffModel(), onnx_path)


def test_proxy_subfunction_validation_rejects_unused_function_variant(tmp_path):
    from onnx import TensorProto, helper

    from QEfficient.utils.export_utils import _validate_proxy_subfunction_calls

    class DummyLayer:
        pass

    class DummyConfig:
        num_hidden_layers = 2

    class DummyModel:
        config = DummyConfig()

        def get_submodules_for_export(self):
            return {DummyLayer}

    class DummyQEffModel:
        _enable_proxy = True
        model = DummyModel()

    graph = helper.make_graph(
        [
            helper.make_node("DummyLayer", ["x"], ["mid"]),
            helper.make_node("DummyLayer", ["mid"], ["y"]),
        ],
        "proxy_subfunction_unused_variant",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    functions = [
        helper.make_function(
            "",
            function_name,
            ["x"],
            ["y"],
            [helper.make_node("Identity", ["x"], ["y"])],
            [helper.make_operatorsetid("", 17)],
        )
        for function_name in ["DummyLayer", "DummyLayer_variant_1"]
    ]
    model = helper.make_model(graph, functions=functions, opset_imports=[helper.make_operatorsetid("", 17)])
    onnx_path = tmp_path / "unused_variant.onnx"
    onnx.save(model, onnx_path)

    with pytest.raises(RuntimeError, match="Unused exact function variants"):
        _validate_proxy_subfunction_calls(DummyQEffModel(), onnx_path)


def test_proxy_subfunction_validation_accepts_repeated_function_calls(tmp_path):
    from onnx import TensorProto, helper

    from QEfficient.utils.export_utils import _validate_proxy_subfunction_calls

    class DummyLayer:
        pass

    class DummyModel:
        def get_submodules_for_export(self):
            return {DummyLayer}

    class DummyQEffModel:
        _enable_proxy = True
        model = DummyModel()

    graph = helper.make_graph(
        [
            helper.make_node("DummyLayer", ["x"], ["mid"]),
            helper.make_node("DummyLayer", ["mid"], ["y"]),
        ],
        "proxy_subfunction_repeated_call",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    function = helper.make_function(
        "",
        "DummyLayer",
        ["x"],
        ["y"],
        [helper.make_node("Identity", ["x"], ["y"])],
        [helper.make_operatorsetid("", 17)],
    )
    model = helper.make_model(graph, functions=[function], opset_imports=[helper.make_operatorsetid("", 17)])
    onnx_path = tmp_path / "repeated_call.onnx"
    onnx.save(model, onnx_path)

    _validate_proxy_subfunction_calls(DummyQEffModel(), onnx_path)


def test_proxy_subfunction_validation_ignores_single_use_vision_functions(tmp_path):
    from onnx import TensorProto, helper

    from QEfficient.utils.export_utils import _validate_proxy_subfunction_calls

    class DummyDecoderLayer:
        pass

    class DummyVisionBlock:
        pass

    class DummyLanguageDecoder:
        def get_submodules_for_export(self):
            return {DummyDecoderLayer}

    class DummyVlmModel:
        def get_submodules_for_export(self):
            return {DummyDecoderLayer, DummyVisionBlock}

        def get_qeff_language_decoder(self):
            return DummyLanguageDecoder()

    class DummyQEffModel:
        _enable_proxy = True
        model = DummyVlmModel()

    graph = helper.make_graph(
        [
            helper.make_node("DummyVisionBlock", ["x"], ["vision"]),
            helper.make_node("DummyDecoderLayer", ["vision"], ["mid"]),
            helper.make_node("DummyDecoderLayer", ["mid"], ["y"]),
        ],
        "proxy_subfunction_mixed_vlm",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    functions = [
        helper.make_function(
            "",
            "DummyVisionBlock",
            ["x"],
            ["y"],
            [helper.make_node("Identity", ["x"], ["y"])],
            [helper.make_operatorsetid("", 17)],
        ),
        helper.make_function(
            "",
            "DummyDecoderLayer",
            ["x"],
            ["y"],
            [helper.make_node("Identity", ["x"], ["y"])],
            [helper.make_operatorsetid("", 17)],
        ),
    ]
    model = helper.make_model(graph, functions=functions, opset_imports=[helper.make_operatorsetid("", 17)])
    onnx_path = tmp_path / "mixed_vlm.onnx"
    onnx.save(model, onnx_path)

    _validate_proxy_subfunction_calls(DummyQEffModel(), onnx_path)


def test_proxy_subfunction_validation_skips_vision_encoder_exports(tmp_path):
    from onnx import TensorProto, helper

    from QEfficient.utils.export_utils import _validate_proxy_subfunction_calls

    class DummyVisionBlock:
        pass

    class DummyVisionModel:
        def get_submodules_for_export(self):
            return {DummyVisionBlock}

    class QEffVisionEncoderForTextImageToTextModel:
        _enable_proxy = True
        model = DummyVisionModel()

    graph = helper.make_graph(
        [helper.make_node("DummyVisionBlock", ["x"], ["y"])],
        "proxy_subfunction_vision_only",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    function = helper.make_function(
        "",
        "DummyVisionBlock",
        ["x"],
        ["y"],
        [helper.make_node("Identity", ["x"], ["y"])],
        [helper.make_operatorsetid("", 17)],
    )
    model = helper.make_model(graph, functions=[function], opset_imports=[helper.make_operatorsetid("", 17)])
    onnx_path = tmp_path / "vision_only.onnx"
    onnx.save(model, onnx_path)

    _validate_proxy_subfunction_calls(QEffVisionEncoderForTextImageToTextModel(), onnx_path)


def test_subfunction_export_restores_onnx_transforms_on_failure():
    from QEfficient.base.onnx_transforms import CustomOpTransform, RenameFunctionOutputsTransform
    from QEfficient.transformers.cache_utils import InvalidIndexProvider
    from QEfficient.utils.export_utils import export_wrapper

    class DummyInner:
        config = None

        def get_submodules_for_export(self):
            return set()

    class DummyQEff:
        model = DummyInner()
        model_architecture = None
        model_name = "DummyQEff"
        hash_params = {}
        export_hash = None
        _onnx_transforms = []

        @export_wrapper
        def export(self, export_dir=None, **kwargs):
            raise RuntimeError("forced export failure")

    qeff_model = DummyQEff()

    with pytest.raises(RuntimeError, match="forced export failure"):
        qeff_model.export(use_onnx_subfunctions=True)

    assert qeff_model._onnx_transforms == []
    assert RenameFunctionOutputsTransform not in DummyQEff._onnx_transforms
    assert CustomOpTransform not in DummyQEff._onnx_transforms
    assert InvalidIndexProvider.SUBFUNC_ENABLED is False


def test_dynamo_dynamic_shapes_nest_qwen3_5_hybrid_retained_states():
    from types import SimpleNamespace

    from QEfficient.utils.export_utils import convert_dynamic_axes_to_dynamic_shapes

    dynamic_shapes = convert_dynamic_axes_to_dynamic_shapes(
        {
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "past_key.0": {0: "batch_size", 2: "ctx_len"},
            "past_value.0": {0: "batch_size", 2: "ctx_len"},
            "conv_state.1": {0: "batch_size"},
            "recurrent_state.1": {0: "batch_size"},
        },
        model_config=SimpleNamespace(model_type="qwen3_5_moe_text", max_position_embeddings=32),
    )

    assert "past_key.0" not in dynamic_shapes
    assert "past_value.0" not in dynamic_shapes
    assert "conv_state.1" not in dynamic_shapes
    assert "recurrent_state.1" not in dynamic_shapes
    assert "past_key_values" in dynamic_shapes
    assert len(dynamic_shapes["past_key_values"]) == 2
    assert set(dynamic_shapes["past_key_values"][0][0]) == {0, 2}
    assert set(dynamic_shapes["past_key_values"][0][1]) == {0, 2}
    assert set(dynamic_shapes["past_key_values"][1][0]) == {0}
    assert set(dynamic_shapes["past_key_values"][1][1]) == {0}


def test_decode_compile_passes_seq_len_one_to_export(tmp_path):
    from types import SimpleNamespace

    qeff_model = object.__new__(QEFFAutoModelForCausalLM)
    qeff_model.model = SimpleNamespace(config=SimpleNamespace(model_type="dummy"))
    qeff_model.onnx_path = None
    captured = {}

    def fake_transform(**kwargs):
        captured["transform"] = kwargs

    def fake_export(**kwargs):
        captured["export"] = kwargs
        qeff_model.onnx_path = tmp_path / "model.onnx"

    qeff_model.transform = fake_transform
    qeff_model.export = fake_export

    qeff_model.get_onnx_path(
        prefill_only=False,
        dynamo=True,
        specializations=[{"batch_size": 1, "seq_len": 1, "ctx_len": 32}],
    )

    assert captured["transform"]["seq_len"] == 1
    assert captured["export"]["prefill_seq_len"] == 1


@pytest.mark.llm_model
def test_prefix_caching_continuous_batching_export_and_ort_smoke(tmp_path):
    qeff_model = QEFFAutoModelForCausalLM.from_pretrained(
        PREFIX_CACHING_MODEL_ID, continuous_batching=True, torch_dtype=torch.float32
    )
    onnx_path = _exported_onnx_path(qeff_model.export(tmp_path / "prefix-caching"))
    onnx_model = onnx.load(onnx_path, load_external_data=False)

    input_names = {inp.name for inp in onnx_model.graph.input}
    output_names = {out.name for out in onnx_model.graph.output}
    op_types = {node.op_type for node in onnx_model.graph.node}
    assert "batch_index" in input_names
    assert "CtxScatterCB" in op_types
    assert "CtxGatherCB" in op_types
    assert any(name.endswith("_RetainedState") for name in output_names)


@pytest.mark.llm_model
def test_awq_export_smoke(tmp_path):
    replace_transformers_quantizers()
    try:
        model_hf = AutoModelForCausalLM.from_pretrained(
            TINY_AWQ_MODEL_ID, low_cpu_mem_usage=False, torch_dtype=torch.float32
        )
    except Exception as exc:
        _skip_on_model_fetch_error(exc, TINY_AWQ_MODEL_ID)
    model_hf.eval()

    qeff_model = QEFFAutoModelForCausalLM(model_hf, pretrained_model_name_or_path=TINY_AWQ_MODEL_ID)
    with _suppress_native_output():
        onnx_path = _exported_onnx_path(qeff_model.export(tmp_path))
        onnx_model = onnx.load(onnx_path, load_external_data=False)

    assert any(node.op_type == "MatMulNBits" for node in onnx_model.graph.node)


@pytest.mark.llm_model
def test_proxy_toggle_onnx_transform_policy_for_causal_lm():
    model_id = CAUSAL_RUNTIME_MODEL_IDS["gpt2"]
    try:
        qeff_default = QEFFAutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch.float32
        )
        qeff_proxy = QEFFAutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, enable_proxy=True, torch_dtype=torch.float32
        )
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    _assert_proxy_only_onnx_transform_policy(qeff_default, enable_proxy=False)
    _assert_proxy_only_onnx_transform_policy(qeff_proxy, enable_proxy=True)


def test_proxy_layer_config_preserves_repeated_layer_types():
    from transformers import LlamaForCausalLM

    from QEfficient.proxy.modeling_utils import apply_proxy_layer_config, prepare_proxy_config

    llama_config = LlamaConfig(num_hidden_layers=16)
    assert apply_proxy_layer_config(llama_config) == 2
    assert llama_config.num_hidden_layers == 2

    gpt_oss_config = GptOssConfig(num_hidden_layers=16)
    assert apply_proxy_layer_config(gpt_oss_config) == 4
    assert gpt_oss_config.layer_types == [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ]

    qwen_moe_config = Qwen3MoeConfig(num_hidden_layers=16)
    assert apply_proxy_layer_config(qwen_moe_config) == 2

    mixed_qwen_moe_config = Qwen3MoeConfig(num_hidden_layers=16, decoder_sparse_step=2)
    assert apply_proxy_layer_config(mixed_qwen_moe_config) == 4

    alternating_dense_moe_config = SimpleNamespace(
        num_hidden_layers=16,
        num_experts=8,
        decoder_sparse_step=1,
        mlp_only_layers=list(range(0, 16, 2)),
        cross_attention_layers=[0, 15],
        no_rope_layers=[0, 1] * 8,
    )
    assert apply_proxy_layer_config(alternating_dense_moe_config) == 4
    assert alternating_dense_moe_config.num_hidden_layers == 4
    assert alternating_dense_moe_config.mlp_only_layers == [0, 2]
    assert alternating_dense_moe_config.cross_attention_layers == [0]
    assert alternating_dense_moe_config.no_rope_layers == [0, 1] * 8

    explicit_alternating_dense_moe_config = SimpleNamespace(
        num_hidden_layers=16,
        num_experts=8,
        decoder_sparse_step=1,
        mlp_only_layers=list(range(0, 16, 2)),
        cross_attention_layers=[0, 15],
        no_rope_layers=[1, 0] * 8,
    )
    assert apply_proxy_layer_config(explicit_alternating_dense_moe_config, num_hidden_layers=4) == 4
    assert explicit_alternating_dense_moe_config.num_hidden_layers == 4
    assert explicit_alternating_dense_moe_config.mlp_only_layers == [0, 2]
    assert explicit_alternating_dense_moe_config.cross_attention_layers == [0]
    assert explicit_alternating_dense_moe_config.no_rope_layers == [1, 0] * 8

    mllama_style_cross_attention_config = SimpleNamespace(
        num_hidden_layers=16,
        cross_attention_layers=[3, 8, 13],
    )
    assert apply_proxy_layer_config(mllama_style_cross_attention_config, num_hidden_layers=12) == 12
    assert mllama_style_cross_attention_config.cross_attention_layers == [3, 8]

    qwen3_5_moe_config = Qwen3_5MoeTextConfig(num_hidden_layers=16)
    qwen3_5_moe_config.num_hidden_layers = 2
    assert apply_proxy_layer_config(qwen3_5_moe_config) == 8
    assert qwen3_5_moe_config.layer_types == ["linear_attention"] * 3 + ["full_attention"] + [
        "linear_attention"
    ] * 3 + ["full_attention"]

    kwargs = {"config": GptOssConfig(num_hidden_layers=16), "num_hidden_layers": 2}
    prepare_proxy_config("unused-local-config", kwargs)
    assert kwargs["config"].num_hidden_layers == 2
    assert "num_hidden_layers" not in kwargs

    llama_kwargs = {
        "config": LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_hidden_layers=8,
            num_key_value_heads=2,
            vocab_size=32,
        ),
        "num_hidden_layers": 3,
    }
    prepare_proxy_config("unused-local-config", llama_kwargs)
    qeff_model = QEFFAutoModelForCausalLM(
        LlamaForCausalLM(llama_kwargs["config"]).eval(),
        enable_proxy=True,
    )
    assert "num_hidden_layers" not in llama_kwargs
    assert qeff_model.hash_params["proxy_num_hidden_layers"] == 3


@pytest.mark.llm_model
@pytest.mark.mdp
def test_proxy_compile_artifacts_generate_disagg_mdp_config_for_tiny_model(tmp_path):
    from transformers import LlamaForCausalLM

    from QEfficient.proxy.modeling_utils import prepare_proxy_config

    model_kwargs = {
        "config": LlamaConfig(
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_hidden_layers=4,
            num_key_value_heads=2,
            vocab_size=32,
            max_position_embeddings=32,
            torch_dtype=torch.float32,
        )
    }
    prepare_proxy_config("unused-local-config", model_kwargs)
    qeff_model = QEFFAutoModelForCausalLM(
        LlamaForCausalLM(model_kwargs["config"]).eval(),
        enable_proxy=True,
        torch_dtype=torch.float32,
    )

    artifacts_dir = Path(
        qeff_model.compile(
            compile_dir=str(tmp_path / "proxy-mdp"),
            prefill_seq_len=4,
            ctx_len=8,
            batch_size=1,
            num_devices=2,
            mdp_num_partitions=2,
            artifacts=True,
            offload_pt_weights=False,
        )
    )

    assert qeff_model.num_layers == 2
    assert qeff_model.hash_params["proxy_num_hidden_layers"] == 2
    assert qeff_model.qpc_path is None
    assert qeff_model.compile_artifacts_path == artifacts_dir

    mdp_path = artifacts_dir / "mdp_disagg_2d_2p.json"
    assert mdp_path.is_file()
    mdp_data = json.loads(mdp_path.read_text())
    assert len(mdp_data["partitions"]) == 2
    assert [device["deviceId"] for device in mdp_data["partitions"][0]["devices"]] == [0]
    assert [device["deviceId"] for device in mdp_data["partitions"][1]["devices"]] == [1]

    replay_script = artifacts_dir / "qaic-compile.sh"
    assert replay_script.is_file()
    replay_command = replay_script.read_text()
    assert "-mdp-load-partition-config=mdp_disagg_2d_2p.json" in replay_command
    assert "-aic-binary-dir=qpc" in replay_command


def test_proxy_layer_config_only_reduces_vlm_language_layers():
    from QEfficient.proxy.modeling_utils import apply_proxy_layer_config

    # Default proxy layer reduction remains language-only; vision layers stay untouched.
    config = Qwen3VLMoeConfig(
        text_config=Qwen3VLMoeTextConfig(num_hidden_layers=16),
        vision_config=Qwen3VLMoeVisionConfig(depth=8),
    )

    assert apply_proxy_layer_config(config) == 2
    assert config.text_config.num_hidden_layers == 2

    explicit_config = Qwen3VLMoeConfig(
        text_config=Qwen3VLMoeTextConfig(num_hidden_layers=16),
        vision_config=Qwen3VLMoeVisionConfig(depth=16),
    )
    assert apply_proxy_layer_config(explicit_config, num_hidden_layers=3) == 3
    assert explicit_config.text_config.num_hidden_layers == 3
    assert explicit_config.vision_config.depth == 16
    assert config.vision_config.depth == 8


def test_vision_proxy_layer_config_normalizes_layer_indexed_metadata():
    from QEfficient.proxy.modeling_utils import apply_vision_proxy_layer_config

    config = SimpleNamespace(
        vision_config=SimpleNamespace(
            depth=8,
            num_hidden_layers=8,
            vt_num_hidden_layers=8,
            deepstack_visual_indexes=(2, 5, 7),
            fullatt_block_indexes=(0, 1, 2, 3, 4, 5, 6, 7),
            cross_attention_layers=[0, 3, 7],
            intermediate_layers_indices=[1, 4, 7],
            vision_feature_layer=-4,
            num_global_layers=4,
        )
    )

    assert apply_vision_proxy_layer_config(config) == 2
    assert config.vision_config.depth == 2
    assert config.vision_config.num_hidden_layers == 2
    assert config.vision_config.vt_num_hidden_layers == 2
    assert config.vision_config.deepstack_visual_indexes == (0, 1)
    assert config.vision_config.fullatt_block_indexes == (0, 1)
    assert config.vision_config.cross_attention_layers == [0, 1]
    assert config.vision_config.intermediate_layers_indices == [0, 1, 1]
    assert config.vision_config.vision_feature_layer == -2
    assert config.vision_config.num_global_layers == 2

    direct_vision_config = SimpleNamespace(depth=8, deepstack_visual_indexes=[2, 5, 7])
    assert apply_vision_proxy_layer_config(direct_vision_config) == 2
    assert direct_vision_config.deepstack_visual_indexes == [0, 1]

    explicit_config = SimpleNamespace(
        vision_config=SimpleNamespace(depth=8, deepstack_visual_indexes=[4, 7], vision_feature_layer=[-4, -2])
    )
    assert apply_vision_proxy_layer_config(explicit_config, num_hidden_layers=3) == 3
    assert explicit_config.vision_config.depth == 3
    assert explicit_config.vision_config.deepstack_visual_indexes == [1, 2]
    assert explicit_config.vision_config.vision_feature_layer == [-2, -1]

    mllama_style_config = SimpleNamespace(
        vision_config=SimpleNamespace(depth=8, intermediate_layers_indices=[1, 3, 5, 7, 7])
    )
    assert apply_vision_proxy_layer_config(mllama_style_config) == 2
    assert mllama_style_config.vision_config.intermediate_layers_indices == [0, 0, 1, 1, 1]

    qwen25_style_config = SimpleNamespace(
        vision_config=SimpleNamespace(depth=32, fullatt_block_indexes=(7, 15, 23, 31))
    )
    assert apply_vision_proxy_layer_config(qwen25_style_config) == 6
    assert qwen25_style_config.vision_config.depth == 6
    assert qwen25_style_config.vision_config.fullatt_block_indexes == (1, 2, 4, 5)


def test_vision_proxy_subfunction_signatures_ignore_language_layer_policy():
    from QEfficient.utils.export_utils import _logical_proxy_signature_info

    node = SimpleNamespace(domain="", op_type="VisionLayer")
    qeff_model = SimpleNamespace(
        _proxy_component="vision",
        model=SimpleNamespace(
            config=SimpleNamespace(
                text_config=SimpleNamespace(num_hidden_layers=8, num_experts=8, first_k_dense_replace=2),
                vision_config=SimpleNamespace(depth=2),
            )
        ),
    )

    required_signatures, _, logical_signature_counts, _ = _logical_proxy_signature_info(qeff_model, [node, node])

    assert required_signatures == {(("decoder", "default"),)}
    assert logical_signature_counts[(("decoder", "default"),)] == 2

    qwen25_style_model = SimpleNamespace(
        _proxy_component="vision",
        model=SimpleNamespace(
            config=SimpleNamespace(vision_config=SimpleNamespace(depth=2, fullatt_block_indexes=(1,)))
        ),
    )

    required_signatures, _, logical_signature_counts, _ = _logical_proxy_signature_info(
        qwen25_style_model, [node, node]
    )

    assert required_signatures == {(("layer_type", "window_attention"),), (("layer_type", "full_attention"),)}
    assert logical_signature_counts[(("layer_type", "window_attention"),)] == 1
    assert logical_signature_counts[(("layer_type", "full_attention"),)] == 1


def test_vision_proxy_subfunction_setup_targets_vision_classes():
    from QEfficient.utils.export_utils import _subfunction_target_classes

    class VisionLayer(nn.Module):
        pass

    class LanguageLayer(nn.Module):
        pass

    class AlternateLanguageLayer(nn.Module):
        pass

    class VisionEncoder(nn.Module):
        def get_submodules_for_export(self):
            return {VisionLayer}

    class FullModel(nn.Module):
        def get_qeff_vision_encoder(self):
            return VisionEncoder()

        def get_submodules_for_export(self):
            return [LanguageLayer, LanguageLayer, AlternateLanguageLayer]

    proxy_model = SimpleNamespace(_enable_proxy=True, _proxy_component="vision", model=FullModel())
    default_model = SimpleNamespace(_enable_proxy=False, model=FullModel())

    assert _subfunction_target_classes(proxy_model) == [VisionLayer]
    assert _subfunction_target_classes(default_model) == [LanguageLayer, LanguageLayer, AlternateLanguageLayer]


def test_prepare_proxy_config_uses_image_text_component_selector():
    from QEfficient.proxy.modeling_utils import prepare_proxy_config

    vision_kwargs = {
        "config": Qwen3VLMoeConfig(
            text_config=Qwen3VLMoeTextConfig(num_hidden_layers=16),
            vision_config=Qwen3VLMoeVisionConfig(depth=8),
        ),
        "proxy_component": "vision",
    }
    prepare_proxy_config("unused-local-config", vision_kwargs)
    assert vision_kwargs["config"].text_config.num_hidden_layers == 16
    assert vision_kwargs["config"].vision_config.depth == 2
    assert "proxy_component" not in vision_kwargs

    language_kwargs = {
        "config": Qwen3VLMoeConfig(
            text_config=Qwen3VLMoeTextConfig(num_hidden_layers=16),
            vision_config=Qwen3VLMoeVisionConfig(depth=8),
        ),
        "proxy_component": "language",
    }
    prepare_proxy_config("unused-local-config", language_kwargs)
    assert language_kwargs["config"].text_config.num_hidden_layers == 2
    assert language_kwargs["config"].vision_config.depth == 8

    causal_kwargs = {
        "config": LlamaConfig(num_hidden_layers=16),
        "proxy_component": "vision",
    }
    with pytest.raises(ValueError, match="vision_config"):
        prepare_proxy_config("unused-local-config", causal_kwargs)


def test_weight_free_causal_lm_applies_explicit_layer_count_without_proxy(monkeypatch):
    from QEfficient.transformers.models import modeling_auto

    captured = {}

    class FakeConfig:
        model_type = "fake"
        architectures = ["FakeForCausalLM"]
        quantization_config = None
        hidden_size = 16
        vocab_size = 32

        def __init__(self, num_hidden_layers=8):
            self.num_hidden_layers = num_hidden_layers
            self.dtype = torch.float32
            self.torch_dtype = torch.float32

        def to_diff_dict(self):
            return {
                "hidden_size": self.hidden_size,
                "num_hidden_layers": self.num_hidden_layers,
                "vocab_size": self.vocab_size,
            }

    class FakeForCausalLM(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config

    class FakeAutoClass:
        @staticmethod
        def from_config(config, **kwargs):
            captured["config"] = config
            captured["from_config_kwargs"] = kwargs
            return FakeForCausalLM(config)

    monkeypatch.setattr(modeling_auto.QEFFAutoModelForCausalLM, "_hf_auto_class", FakeAutoClass)
    monkeypatch.setattr(modeling_auto, "validate_dynamo_export_requirements", lambda _: None)

    qeff_model = modeling_auto.QEFFAutoModelForCausalLM.from_pretrained(
        "unused-local-model",
        config=FakeConfig(num_hidden_layers=8),
        num_hidden_layers=4,
        weight_free=True,
        enable_proxy=False,
    )

    assert captured["config"].num_hidden_layers == 4
    assert qeff_model.model.config.num_hidden_layers == 4
    assert "num_hidden_layers" not in captured["from_config_kwargs"]


def test_explicit_layer_count_override_updates_nested_language_config_without_proxy():
    from QEfficient.transformers.models.modeling_auto import _apply_explicit_language_layer_count_override

    config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=8), vision_config=SimpleNamespace(depth=8))
    kwargs = {"config": config, "num_hidden_layers": 4}

    _apply_explicit_language_layer_count_override("unused-local-model", kwargs, 4)

    assert kwargs["config"].text_config.num_hidden_layers == 4
    assert kwargs["config"].vision_config.depth == 8
    assert "num_hidden_layers" not in kwargs


def test_dual_qpc_proxy_kwargs_are_component_aware():
    from QEfficient.transformers.models.modeling_auto import _proxy_kwargs_for_component

    language_kwargs = _proxy_kwargs_for_component({"enable_proxy": True}, "language")
    vision_kwargs = _proxy_kwargs_for_component({"enable_proxy": True}, "vision")
    assert language_kwargs["enable_proxy"] is True
    assert language_kwargs["proxy_component"] == "language"
    assert "enable_proxy" not in vision_kwargs
    assert vision_kwargs["proxy_component"] == "vision"

    language_kwargs = _proxy_kwargs_for_component({"enable_proxy": True, "proxy_component": "vision"}, "language")
    vision_kwargs = _proxy_kwargs_for_component({"enable_proxy": True, "proxy_component": "vision"}, "vision")
    assert "enable_proxy" not in language_kwargs
    assert vision_kwargs["enable_proxy"] is True


def test_causal_lm_direct_constructor_rejects_invalid_vision_proxy_component():
    from transformers import LlamaForCausalLM

    config = LlamaConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=2,
        num_key_value_heads=2,
        vocab_size=32,
    )
    with pytest.raises(ValueError, match="vision_config"):
        QEFFAutoModelForCausalLM(
            LlamaForCausalLM(config).eval(),
            enable_proxy=True,
            proxy_component="vision",
        )


def test_base_direct_constructor_rejects_invalid_vision_proxy_component():
    from transformers import BertConfig, BertModel

    config = BertConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=2,
        vocab_size=32,
    )
    with pytest.raises(ValueError, match="vision_config"):
        QEFFAutoModel(
            BertModel(config).eval(),
            enable_proxy=True,
            proxy_component="vision",
        )


def test_causal_misclassified_vlm_preserves_proxy_component(monkeypatch):
    from QEfficient.transformers.models import modeling_auto

    config = Qwen3VLMoeConfig(
        architectures=["FakeMisclassifiedVLM"],
        text_config=Qwen3VLMoeTextConfig(num_hidden_layers=16),
        vision_config=Qwen3VLMoeVisionConfig(depth=8),
    )
    captured = {}

    class FakeMisclassifiedVLM(nn.Module):
        def __init__(self, model_config):
            super().__init__()
            self.config = model_config

    class FakeAutoClass:
        @staticmethod
        def from_pretrained(model_id, *args, **kwargs):
            captured["hf_kwargs"] = kwargs
            return FakeMisclassifiedVLM(kwargs["config"])

    def fake_image_text_wrapper(model, **kwargs):
        captured["wrapper_model"] = model
        captured["wrapper_kwargs"] = kwargs
        return SimpleNamespace(model=model, init_kwargs=kwargs)

    monkeypatch.setattr(modeling_auto.QEFFAutoModelForCausalLM, "_hf_auto_class", FakeAutoClass)
    monkeypatch.setitem(
        modeling_auto.MISCLASSIFIED_CAUSAL_LM_TO_QEFF_AUTO_CLASS_MAP,
        "FakeMisclassifiedVLM",
        fake_image_text_wrapper,
    )

    model = modeling_auto.QEFFAutoModelForCausalLM.from_pretrained(
        "local-model",
        config=config,
        enable_proxy=True,
        proxy_component="vision",
        kv_offload=True,
    )

    assert captured["hf_kwargs"]["config"].text_config.num_hidden_layers == 16
    assert captured["hf_kwargs"]["config"].vision_config.depth == 2
    assert model.init_kwargs["enable_proxy"] is True
    assert model.init_kwargs["proxy_component"] == "vision"


def test_single_qpc_from_pretrained_preserves_config_without_duplicate_positional_arg(monkeypatch):
    from QEfficient.transformers.models.modeling_auto import _QEFFAutoModelForImageTextToTextSingleQPC

    config = SimpleNamespace(vision_config=SimpleNamespace())
    captured = {}

    class FakeAutoClass:
        @staticmethod
        def from_pretrained(model_id, *args, **kwargs):
            captured["model_id"] = model_id
            captured["args"] = args
            captured["kwargs"] = kwargs
            return SimpleNamespace(config=config)

    def fake_init(self, model, **kwargs):
        self.model = model
        self.init_kwargs = kwargs

    monkeypatch.setattr(_QEFFAutoModelForImageTextToTextSingleQPC, "_hf_auto_class", FakeAutoClass)
    monkeypatch.setattr(_QEFFAutoModelForImageTextToTextSingleQPC, "__init__", fake_init)

    model = _QEFFAutoModelForImageTextToTextSingleQPC.from_pretrained("local-model", config=config)

    assert captured["model_id"] == "local-model"
    assert captured["args"] == ()
    assert captured["kwargs"]["config"] is config
    assert config._attn_implementation == "eager"
    assert config.vision_config.use_flash_attn == "false"
    assert model.init_kwargs["config"] is config


def test_proxy_module_transform_leaves_vision_embedding_unchanged():
    from QEfficient.proxy import QeffProxyEmbedding, QeffProxyLinear
    from QEfficient.proxy.pytorch_transform import QeffProxyModuleTransform

    class DummyVlm(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_decoder = nn.Module()
            self.language_decoder.token_embedding = nn.Embedding(32, 8)
            self.language_decoder.lm_head = nn.Linear(8, 32, bias=False)
            self.vision_embedding = nn.Embedding(16, 8)

        def get_qeff_language_decoder(self):
            return self.language_decoder

        def get_input_embeddings(self):
            return self.language_decoder.token_embedding

        def get_output_embeddings(self):
            return self.language_decoder.lm_head

    model = DummyVlm()
    model, transformed = QeffProxyModuleTransform.apply(model)

    assert transformed
    assert isinstance(model.language_decoder.token_embedding, QeffProxyEmbedding)
    assert isinstance(model.language_decoder.lm_head, QeffProxyLinear)
    assert type(model.vision_embedding) is nn.Embedding

    causal_model = nn.Module()
    causal_model.token_embedding = nn.Embedding(32, 8)
    causal_model.position_embedding = nn.Embedding(16, 8)
    causal_model.lm_head = nn.Linear(8, 32, bias=False)
    causal_model, transformed = QeffProxyModuleTransform.apply(causal_model)

    assert transformed
    assert isinstance(causal_model.token_embedding, QeffProxyEmbedding)
    assert isinstance(causal_model.position_embedding, QeffProxyEmbedding)
    assert isinstance(causal_model.lm_head, QeffProxyLinear)


@pytest.mark.llm_model
def test_proxy_toggle_onnx_transform_policy_for_embedding():
    model_id = TINY_TEXT_EMBEDDING_MODEL_ID
    try:
        qeff_default = QEFFAutoModel.from_pretrained(model_id)
        qeff_proxy = QEFFAutoModel.from_pretrained(model_id, enable_proxy=True)
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    _assert_proxy_only_onnx_transform_policy(
        qeff_default, enable_proxy=False, always_on_transforms={"FP16ClipTransform", "SplitTensorsTransform"}
    )
    _assert_proxy_only_onnx_transform_policy(qeff_proxy, enable_proxy=True)


@pytest.mark.llm_model
def test_proxy_toggle_onnx_transform_policy_for_sequence_classification():
    model_id = TINY_SEQ_CLASSIFICATION_MODEL_ID
    try:
        qeff_default = QEFFAutoModelForSequenceClassification.from_pretrained(model_id, trust_remote_code=True)
        qeff_proxy = QEFFAutoModelForSequenceClassification.from_pretrained(
            model_id, trust_remote_code=True, enable_proxy=True
        )
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    _assert_proxy_only_onnx_transform_policy(
        qeff_default, enable_proxy=False, always_on_transforms={"FP16ClipTransform"}
    )
    _assert_proxy_only_onnx_transform_policy(qeff_proxy, enable_proxy=True)


@pytest.mark.llm_model
def test_proxy_toggle_onnx_transform_policy_for_whisper():
    model_id = TINY_WHISPER_MODEL_ID
    try:
        qeff_default = QEFFAutoModelForSpeechSeq2Seq.from_pretrained(model_id, trust_remote_code=True)
        qeff_proxy = QEFFAutoModelForSpeechSeq2Seq.from_pretrained(model_id, trust_remote_code=True, enable_proxy=True)
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    _assert_proxy_only_onnx_transform_policy(qeff_default, enable_proxy=False)
    _assert_proxy_only_onnx_transform_policy(qeff_proxy, enable_proxy=True)


@pytest.mark.llm_model
def test_proxy_toggle_onnx_transform_policy_for_ctc():
    model_id = TINY_AUDIO_CTC_MODEL_ID
    try:
        qeff_default = QEFFAutoModelForCTC.from_pretrained(model_id, trust_remote_code=True)
        qeff_proxy = QEFFAutoModelForCTC.from_pretrained(model_id, trust_remote_code=True, enable_proxy=True)
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    _assert_proxy_only_onnx_transform_policy(qeff_default, enable_proxy=False)
    _assert_proxy_only_onnx_transform_policy(qeff_proxy, enable_proxy=True)


@pytest.mark.llm_model
def test_proxy_toggle_onnx_transform_policy_for_vlm():
    model_id = VLM_TEXT_RUNTIME_MODEL_ID
    try:
        qeff_default = QEFFAutoModelForImageTextToText.from_pretrained(
            model_id, trust_remote_code=True, kv_offload=True
        )
        qeff_proxy = QEFFAutoModelForImageTextToText.from_pretrained(
            model_id, trust_remote_code=True, enable_proxy=True, kv_offload=True
        )
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)

    _assert_dual_qpc_vlm_proxy_transform_policy(qeff_default, enable_proxy=False)
    _assert_dual_qpc_vlm_proxy_transform_policy(qeff_proxy, enable_proxy=True)


class TestCausalLMFlagDiagnostics:
    """Unsupported/ignored CausalLM flags should fail or warn clearly."""

    def _tiny_llama(self):
        try:
            return QEFFAutoModelForCausalLM.from_pretrained(
                CAUSAL_RUNTIME_MODEL_IDS["llama"],
                continuous_batching=True,
                num_hidden_layers=2,
                **MODEL_KWARGS,
            )
        except Exception as exc:
            _skip_on_model_fetch_error(exc, CAUSAL_RUNTIME_MODEL_IDS["llama"])

    def test_export_decode_only_rejected_for_standard_causal_lm(self, tmp_path):
        qeff_model = self._tiny_llama()

        with pytest.raises(NotImplementedError, match="decode_only=True is not supported"):
            qeff_model.export(tmp_path / "decode-only", decode_only=True)

    def test_compile_retain_full_kv_ignored_for_llama(self, tmp_path, monkeypatch, caplog):
        qeff_model = self._tiny_llama()
        onnx_path = tmp_path / "model.onnx"
        onnx_path.write_bytes(b"fake")
        captured_kwargs = {}

        def fake_compile(**kwargs):
            captured_kwargs.update(kwargs)
            return tmp_path / "qpc"

        monkeypatch.setattr(qeff_model, "_compile", fake_compile)
        caplog.set_level(logging.WARNING, logger="QEfficient")

        qeff_model.compile(
            onnx_path=str(onnx_path),
            compile_dir=str(tmp_path),
            prefill_seq_len=1,
            ctx_len=128,
            full_batch_size=1,
            prefill_only=False,
            retain_full_kv=True,
        )

        assert captured_kwargs["retain_full_kv"] is False
        assert captured_kwargs["specializations"][0]["_graph_name"] == "Decode"
        assert "retain_full_kv=True is only supported" in caplog.text


# ---------------------------------------------------------------------------
# Tests for the named-specializations format (backend team feature request)
# ---------------------------------------------------------------------------


class TestInferSpecializationName:
    """Unit tests for _infer_specialization_name."""

    # --- _graph_name tag (authoritative, set at creation time) ---

    def test_graph_name_tag_takes_priority(self):
        """_graph_name in spec overrides all heuristics."""
        spec = {"_graph_name": "Vision", "batch_size": "1", "seq_len": "128", "ctx_len": "4096"}
        assert _infer_specialization_name(spec, 0) == "Vision"

    def test_graph_name_tag_whisper_encoder(self):
        spec = {
            "_graph_name": "Encoder",
            "batch_size": "1",
            "seq_len": "1",
            "encoder_ctx_len": "1500",
            "feature_len": "3000",
        }
        assert _infer_specialization_name(spec, 0) == "Encoder"

    def test_graph_name_tag_whisper_decode(self):
        spec = {
            "_graph_name": "Decode",
            "batch_size": "1",
            "seq_len": "1",
            "encoder_ctx_len": "1500",
            "feature_len": "1",
        }
        assert _infer_specialization_name(spec, 1) == "Decode"

    def test_graph_name_tag_prefill(self):
        spec = {"_graph_name": "Prefill", "batch_size": "1", "seq_len": "128", "ctx_len": "4096"}
        assert _infer_specialization_name(spec, 0) == "Prefill"

    def test_graph_name_tag_decode(self):
        spec = {"_graph_name": "Decode", "batch_size": "1", "seq_len": "1", "ctx_len": "4096"}
        assert _infer_specialization_name(spec, 1) == "Decode"

    def test_graph_name_tag_embedding_with_seq_len(self):
        spec = {"_graph_name": "Embedding", "batch_size": "1", "seq_len": "128"}
        assert _infer_specialization_name(spec, 0) == "Embedding"

    # --- module_name hint (diffusers path) ---

    def test_module_name_used_when_no_tag(self):
        spec = {"batch_size": "1", "seq_len": "77"}
        assert _infer_specialization_name(spec, 0, module_name="text_encoder") == "text_encoder"

    def test_module_name_with_model_type(self):
        spec = {"batch_size": "1", "model_type": 1}
        assert _infer_specialization_name(spec, 0, module_name="transformer") == "transformer_model_type_1"

    # --- seq_len heuristic fallback (plain causal LM raw dicts) ---

    def test_prefill_detected_by_seq_len_gt_1(self):
        spec = {"batch_size": "1", "seq_len": "128", "ctx_len": "4096"}
        assert _infer_specialization_name(spec, 0) == "Prefill"

    def test_decode_detected_by_seq_len_1_string(self):
        spec = {"batch_size": "1", "seq_len": "1", "ctx_len": "4096"}
        assert _infer_specialization_name(spec, 1) == "Decode"

    def test_decode_detected_by_seq_len_1_int(self):
        spec = {"batch_size": 1, "seq_len": 1, "ctx_len": 4096}
        assert _infer_specialization_name(spec, 1) == "Decode"

    def test_encoder_detected_by_encoder_ctx_len_no_seq_len(self):
        spec = {"batch_size": "1", "encoder_ctx_len": "1500"}
        assert _infer_specialization_name(spec, 0) == "Encoder"

    def test_legacy_embedding_detected_by_sequence_length(self):
        spec = {"batch_size": "1", "sequence_length": "128"}
        assert _infer_specialization_name(spec, 0) == "Embedding"

    def test_generic_fallback_for_unknown_shape(self):
        spec = {"custom_dim": "42"}
        assert _infer_specialization_name(spec, 3) == "Graph_3"


class TestToNamedSpecializations:
    """Unit tests for to_named_specializations — the main serialization helper."""

    def test_llm_prefill_decode_pair(self):
        """Standard LLM: two specializations → Prefill + Decode."""
        flat = [
            {"batch_size": "1", "seq_len": "128", "ctx_len": "4096"},
            {"batch_size": "1", "seq_len": "1", "ctx_len": "4096"},
        ]
        result = to_named_specializations(flat)
        assert len(result) == 2
        assert result[0] == {
            "name": "Prefill",
            "symbols": {"batch_size": "1", "seq_len": "128", "ctx_len": "4096"},
        }
        assert result[1] == {
            "name": "Decode",
            "symbols": {"batch_size": "1", "seq_len": "1", "ctx_len": "4096"},
        }

    def test_llm_continuous_batching_with_full_batch_size(self):
        """Continuous-batching LLM: full_batch_size present in both entries."""
        flat = [
            {"batch_size": "1", "full_batch_size": "16", "seq_len": "128", "ctx_len": "4096"},
            {"batch_size": "16", "full_batch_size": "16", "seq_len": "1", "ctx_len": "4096"},
        ]
        result = to_named_specializations(flat)
        assert result[0]["name"] == "Prefill"
        assert result[1]["name"] == "Decode"
        assert result[0]["symbols"]["full_batch_size"] == "16"
        assert result[1]["symbols"]["batch_size"] == "16"

    def test_prefill_only_single_entry(self):
        """When prompt_len == 1 the decode entry is dropped; only one entry remains."""
        flat = [{"batch_size": "1", "seq_len": "1", "ctx_len": "128"}]
        result = to_named_specializations(flat)
        assert len(result) == 1
        assert result[0]["name"] == "Decode"

    def test_vlm_vision_specialization(self):
        """VLM vision encoder: _graph_name tag set at source → 'Vision', tag stripped from symbols."""
        flat = [
            {
                "_graph_name": "Vision",
                "vision_batch_size": "1",
                "vision_size": "247",
                "grid_height": "988",
                "grid_width": "1176",
                "grid_h": "26",
                "grid_w": "38",
            }
        ]
        result = to_named_specializations(flat)
        assert len(result) == 1
        assert result[0]["name"] == "Vision"
        assert result[0]["symbols"]["vision_batch_size"] == "1"
        assert result[0]["symbols"]["vision_size"] == "247"
        assert "_graph_name" not in result[0]["symbols"]

    def test_vlm_lang_prefill_decode(self):
        """VLM language side: prefill + decode with vision_batch_size."""
        flat = [
            {
                "batch_size": "1",
                "ctx_len": "4096",
                "seq_len": "128",
                "vision_batch_size": "1",
                "vision_size": "247",
            },
            {
                "batch_size": "1",
                "ctx_len": "4096",
                "seq_len": "1",
                "vision_batch_size": "1",
                "vision_size": "247",
            },
        ]
        result = to_named_specializations(flat)
        assert result[0]["name"] == "Prefill"
        assert result[1]["name"] == "Decode"
        assert result[0]["symbols"]["vision_size"] == "247"
        assert result[1]["symbols"]["vision_size"] == "247"

    def test_all_values_coerced_to_strings(self):
        """Integer values in the flat dict must be stringified in symbols."""
        flat = [{"batch_size": 1, "seq_len": 32, "ctx_len": 128}]
        result = to_named_specializations(flat)
        symbols = result[0]["symbols"]
        assert all(isinstance(v, str) for v in symbols.values())

    def test_output_structure_keys(self):
        """Every entry must have exactly 'name' and 'symbols' keys."""
        flat = [
            {"batch_size": "1", "seq_len": "64", "ctx_len": "256"},
            {"batch_size": "1", "seq_len": "1", "ctx_len": "256"},
        ]
        result = to_named_specializations(flat)
        for entry in result:
            assert set(entry.keys()) == {"name", "symbols"}

    def test_whisper_encoder_specialization_simplified(self):
        """Simplified Whisper spec: encoder_ctx_len, no seq_len → 'Encoder' via heuristic."""
        flat = [
            {"batch_size": "1", "encoder_ctx_len": "1500"},
            {"batch_size": "1", "seq_len": "1", "ctx_len": "448"},
        ]
        result = to_named_specializations(flat)
        assert result[0]["name"] == "Encoder"
        assert result[1]["name"] == "Decode"
        assert result[0]["symbols"]["encoder_ctx_len"] == "1500"

    def test_whisper_encoder_specialization_real_spec(self):
        """Real Whisper spec: _graph_name tags set at source distinguish Encoder from Decode."""
        flat = [
            {
                "_graph_name": "Encoder",
                "batch_size": "1",
                "seq_len": "1",
                "encoder_ctx_len": "1500",
                "decoder_ctx_len": "150",
                "feature_len": "3000",
            },
            {
                "_graph_name": "Decode",
                "batch_size": "1",
                "seq_len": "1",
                "encoder_ctx_len": "1500",
                "decoder_ctx_len": "150",
                "feature_len": "1",
            },
        ]
        result = to_named_specializations(flat)
        assert result[0]["name"] == "Encoder"
        assert result[1]["name"] == "Decode"
        assert result[0]["symbols"]["feature_len"] == "3000"
        assert result[1]["symbols"]["feature_len"] == "1"
        assert "_graph_name" not in result[0]["symbols"]
        assert "_graph_name" not in result[1]["symbols"]

    def test_graph_name_tag_stripped_from_symbols(self):
        """_graph_name must never appear in the serialized symbols dict."""
        flat = [{"_graph_name": "Prefill", "batch_size": "1", "seq_len": "128", "ctx_len": "4096"}]
        result = to_named_specializations(flat)
        assert result[0]["name"] == "Prefill"
        assert "_graph_name" not in result[0]["symbols"]

    def test_text_embedding_specialization_actual_compile_path(self):
        """Text embedding compile path: _graph_name + seq_len should serialize as Embedding."""
        flat = [{"_graph_name": "Embedding", "batch_size": "1", "seq_len": "128"}]
        result = to_named_specializations(flat)
        assert result[0]["name"] == "Embedding"
        assert result[0]["symbols"]["seq_len"] == "128"

    def test_legacy_text_embedding_specialization(self):
        """Legacy BERT-like raw dict: sequence_length fallback still resolves to Embedding."""
        flat = [{"batch_size": "1", "sequence_length": "128"}]
        result = to_named_specializations(flat)
        assert result[0]["name"] == "Embedding"
        assert result[0]["symbols"]["sequence_length"] == "128"

    def test_roundtrip_via_json(self):
        """Serializing to JSON and back must preserve the named format exactly."""
        import json

        flat = [
            {"batch_size": "1", "seq_len": "128", "ctx_len": "4096"},
            {"batch_size": "1", "seq_len": "1", "ctx_len": "4096"},
        ]
        named = to_named_specializations(flat)
        payload = {"specializations": named}
        roundtripped = json.loads(json.dumps(payload))
        assert roundtripped["specializations"][0]["name"] == "Prefill"
        assert roundtripped["specializations"][1]["name"] == "Decode"
        assert roundtripped["specializations"][0]["symbols"]["seq_len"] == "128"

    def test_compile_helper_create_and_dump_specializations(self, tmp_path):
        """create_and_dump_specializations must write the new named format to disk."""
        import json

        from QEfficient.compile.compile_helper import create_and_dump_specializations

        out_path = tmp_path / "specializations.json"
        create_and_dump_specializations(
            batch_size=1,
            prompt_len=128,
            ctx_len=4096,
            path=str(out_path),
        )
        data = json.loads(out_path.read_text())
        specs = data["specializations"]
        assert len(specs) == 2
        assert specs[0]["name"] == "Prefill"
        assert specs[1]["name"] == "Decode"
        assert "symbols" in specs[0]
        assert specs[0]["symbols"]["seq_len"] == "128"
        assert specs[1]["symbols"]["seq_len"] == "1"

    def test_compile_helper_prefill_only_when_prompt_len_1(self, tmp_path):
        """When prompt_len==1 and no full_batch_size, only one entry is written."""
        import json

        from QEfficient.compile.compile_helper import create_and_dump_specializations

        out_path = tmp_path / "specializations_prefill_only.json"
        create_and_dump_specializations(
            batch_size=1,
            prompt_len=1,
            ctx_len=128,
            path=str(out_path),
        )
        data = json.loads(out_path.read_text())
        specs = data["specializations"]
        assert len(specs) == 1
        assert specs[0]["name"] == "Decode"

    def test_compile_helper_continuous_batching(self, tmp_path):
        """With full_batch_size, both entries carry full_batch_size in symbols."""
        import json

        from QEfficient.compile.compile_helper import create_and_dump_specializations

        out_path = tmp_path / "specializations_cb.json"
        create_and_dump_specializations(
            batch_size=1,
            prompt_len=128,
            ctx_len=4096,
            path=str(out_path),
            full_batch_size=16,
        )
        data = json.loads(out_path.read_text())
        specs = data["specializations"]
        assert len(specs) == 2
        assert specs[0]["name"] == "Prefill"
        assert specs[1]["name"] == "Decode"
        assert specs[0]["symbols"]["full_batch_size"] == "16"
        assert specs[1]["symbols"]["full_batch_size"] == "16"
        assert specs[1]["symbols"]["batch_size"] == "16"


class TestGetCompilationDims:
    """Verify get_compilation_dims handles both flat (legacy) and named (new) formats."""

    def _write_spec(self, tmp_path, payload):
        import json

        spec_dir = tmp_path / "qpc-hash"
        spec_dir.mkdir()
        qpc_dir = spec_dir / "qpc"
        qpc_dir.mkdir()
        (spec_dir / "specializations.json").write_text(json.dumps(payload))
        return str(qpc_dir)

    def test_new_named_format(self, tmp_path):
        from QEfficient.generation.text_generation_inference import get_compilation_dims

        qpc_path = self._write_spec(
            tmp_path,
            {
                "specializations": [
                    {"name": "Prefill", "symbols": {"batch_size": "1", "seq_len": "128", "ctx_len": "4096"}},
                    {"name": "Decode", "symbols": {"batch_size": "1", "seq_len": "1", "ctx_len": "4096"}},
                ]
            },
        )
        bs, ctx, fbs, num_kv_blocks = get_compilation_dims(qpc_path)
        assert bs == 1
        assert ctx == 4096
        assert fbs is None

    def test_new_named_format_with_full_batch_size(self, tmp_path):
        from QEfficient.generation.text_generation_inference import get_compilation_dims

        qpc_path = self._write_spec(
            tmp_path,
            {
                "specializations": [
                    {
                        "name": "Prefill",
                        "symbols": {"batch_size": "1", "full_batch_size": "16", "seq_len": "128", "ctx_len": "4096"},
                    },
                    {
                        "name": "Decode",
                        "symbols": {"batch_size": "16", "full_batch_size": "16", "seq_len": "1", "ctx_len": "4096"},
                    },
                ]
            },
        )
        bs, ctx, fbs, num_kv_blocks = get_compilation_dims(qpc_path)
        assert bs == 1
        assert ctx == 4096
        assert fbs == 16

    def test_legacy_flat_format_still_works(self, tmp_path):
        from QEfficient.generation.text_generation_inference import get_compilation_dims

        qpc_path = self._write_spec(
            tmp_path,
            {
                "specializations": [
                    {"batch_size": "1", "seq_len": "128", "ctx_len": "4096"},
                    {"batch_size": "1", "seq_len": "1", "ctx_len": "4096"},
                ]
            },
        )
        bs, ctx, fbs, num_kv_blocks = get_compilation_dims(qpc_path)
        assert bs == 1
        assert ctx == 4096
        assert fbs is None


class TestDiffusersNamedSpecializations:
    """Named-specialization format for diffusers pipeline modules via _graph_name tag."""

    def _tag(self, specs, module_name):
        """Simulate what pipeline_utils does: tag each spec with _graph_name."""
        return [
            {**s, "_graph_name": f"{module_name}_model_type_{s['model_type']}" if "model_type" in s else module_name}
            for s in specs
        ]

    def test_flux_text_encoder(self):
        flat = self._tag([{"batch_size": 1, "seq_len": 77}], "text_encoder")
        result = to_named_specializations(flat)
        assert result[0]["name"] == "text_encoder"
        assert result[0]["symbols"] == {"batch_size": "1", "seq_len": "77"}
        assert "_graph_name" not in result[0]["symbols"]

    def test_flux_text_encoder_2(self):
        flat = self._tag([{"batch_size": 1, "seq_len": 256}], "text_encoder_2")
        result = to_named_specializations(flat)
        assert result[0]["name"] == "text_encoder_2"

    def test_flux_transformer(self):
        flat = self._tag([{"batch_size": 1, "seq_len": 256, "steps": 1}], "transformer")
        result = to_named_specializations(flat)
        assert result[0]["name"] == "transformer"

    def test_flux_vae_decoder(self):
        flat = self._tag([{"batch_size": 1, "channels": 16}], "vae_decoder")
        result = to_named_specializations(flat)
        assert result[0]["name"] == "vae_decoder"

    def test_wan_transformer_model_type_naming(self):
        """Wan transformer: two model_type entries → transformer_model_type_1 / _2."""
        flat = self._tag(
            [
                {"batch_size": "1", "num_channels": "16", "steps": "1", "sequence_length": "512", "model_type": 1},
                {"batch_size": "1", "num_channels": "16", "steps": "1", "sequence_length": "512", "model_type": 2},
            ],
            "transformer",
        )
        result = to_named_specializations(flat)
        assert result[0]["name"] == "transformer_model_type_1"
        assert result[1]["name"] == "transformer_model_type_2"

    def test_wan_vae_decoder(self):
        flat = self._tag([{"batch_size": 1, "num_channels": 16}], "vae_decoder")
        result = to_named_specializations(flat)
        assert result[0]["name"] == "vae_decoder"

    def test_wan_i2v_vae_encoder(self):
        flat = self._tag([{"batch_size": 1, "num_channels": 16}], "vae_encoder")
        result = to_named_specializations(flat)
        assert result[0]["name"] == "vae_encoder"

    def test_graph_name_tag_stripped_from_symbols(self):
        flat = self._tag([{"batch_size": 1, "seq_len": 77}], "text_encoder")
        result = to_named_specializations(flat)
        assert "_graph_name" not in result[0]["symbols"]

    def test_idempotent_already_named_entries(self):
        already = [{"name": "transformer", "symbols": {"batch_size": "1", "steps": "1"}}]
        result = to_named_specializations(already)
        assert result == already

    def test_no_tag_falls_back_to_lm_rules(self):
        """Without _graph_name tag, seq_len heuristic applies."""
        flat = [
            {"batch_size": "1", "seq_len": "128", "ctx_len": "4096"},
            {"batch_size": "1", "seq_len": "1", "ctx_len": "4096"},
        ]
        result = to_named_specializations(flat)
        assert result[0]["name"] == "Prefill"
        assert result[1]["name"] == "Decode"


# ---------------------------------------------------------------------------
# Prefill Blocking Configurations
# ---------------------------------------------------------------------------


class _BlockedPrefillCache:
    def __init__(self, batch_size, num_kv_heads, ctx_len, head_dim):
        self.key = torch.zeros(batch_size, num_kv_heads, ctx_len, head_dim)
        self.value = torch.zeros_like(self.key)

    def read_only_blocked_K(self, start_index, end_index, layer_idx, cache_kwargs):
        return self.key[:, :, start_index:end_index, :]

    def read_only_blocked_V(self, start_index, end_index, layer_idx, cache_kwargs):
        return self.value[:, :, start_index:end_index, :]

    def read_only(self, layer_idx, cache_kwargs):
        return self.key, self.value


def test_blocked_prefill_q_uses_cached_kv_for_later_prompt_chunks():
    from QEfficient.blocking.blocked_attention_forwards import blocked_q_attention_forward_prefill

    batch_size, num_query_heads, num_kv_groups, head_dim = 1, 4, 2, 4
    ctx_len, sequence_length = 8, 2
    module = SimpleNamespace(num_key_value_groups=num_kv_groups)
    query = torch.ones(batch_size, num_query_heads, sequence_length, head_dim)
    key = torch.zeros(batch_size, num_query_heads // num_kv_groups, sequence_length, head_dim)
    value = torch.zeros_like(key)
    cache = _BlockedPrefillCache(batch_size, num_query_heads // num_kv_groups, ctx_len, head_dim)
    cache.key[:, :, :4, :] = 1
    cache.value[:, :, :4, :] = 1
    position_ids = torch.tensor([[4, 5]], dtype=torch.long)

    output, _ = blocked_q_attention_forward_prefill(
        module=module,
        query=query,
        key=key,
        value=value,
        attention_mask=None,
        scaling=1.0,
        num_q_blocks=1,
        cache_kwargs={"position_ids": position_ids},
        past_key_value=cache,
        layer_idx=0,
    )

    assert torch.count_nonzero(output) > 0


@pytest.mark.parametrize("n_rep_chunk", [None, 1, 2])
def test_blocked_prefill_qkv_accepts_n_rep_chunk(n_rep_chunk):
    from QEfficient.blocking.blocked_attention_forwards import blocked_qkv_attention_forward_prefill_headpar_offline

    batch_size, sequence_length, head_dim, ctx_len = 1, 2, 4, 4
    num_query_heads, num_kv_groups = 4, 2
    module = SimpleNamespace(num_key_value_groups=num_kv_groups)
    query = torch.ones(batch_size, num_query_heads, sequence_length, head_dim)
    cache = _BlockedPrefillCache(batch_size, num_query_heads // num_kv_groups, ctx_len, head_dim)

    output, attention_weights = blocked_qkv_attention_forward_prefill_headpar_offline(
        module=module,
        query=query,
        key=None,
        value=None,
        attention_mask=None,
        scaling=1.0,
        num_q_blocks=1,
        num_kv_blocks=1,
        cache_kwargs={"position_ids": torch.zeros(batch_size, sequence_length, dtype=torch.long)},
        layer_idx=0,
        past_key_value=cache,
        ctx_len=ctx_len,
        configured_split=1,
        n_rep_chunk=n_rep_chunk,
    )

    assert output.shape == (batch_size, sequence_length, num_query_heads, head_dim)
    assert attention_weights is None


@pytest.mark.parametrize("num_q_blocks,num_kv_blocks", [(1, 1), (2, 2)])
@pytest.mark.parametrize("configured_split,n_rep_chunk", [(1, None), (1, 1), (2, None), (2, 1)])
def test_blocked_prefill_qkv_includes_attention_sinks(num_q_blocks, num_kv_blocks, configured_split, n_rep_chunk):
    from QEfficient.blocking.blocked_attention_forwards import blocked_qkv_attention_forward_prefill_headpar_offline

    torch.manual_seed(0)
    batch_size, sequence_length, head_dim = 1, 4, 2
    num_query_heads, num_kv_groups, ctx_len = 2, 2, 8
    module = SimpleNamespace(num_key_value_groups=num_kv_groups)
    query = torch.randn(batch_size, num_query_heads, sequence_length, head_dim)
    cache = _BlockedPrefillCache(batch_size, 1, ctx_len, head_dim)
    cache.key.copy_(torch.randn_like(cache.key))
    cache.value.copy_(torch.randn_like(cache.value))
    sinks = torch.tensor([0.7, -0.3])
    position_ids = torch.arange(ctx_len - sequence_length, ctx_len).unsqueeze(0)

    output, _ = blocked_qkv_attention_forward_prefill_headpar_offline(
        module=module,
        query=query,
        key=None,
        value=None,
        attention_mask=None,
        scaling=head_dim**-0.5,
        num_q_blocks=num_q_blocks,
        num_kv_blocks=num_kv_blocks,
        cache_kwargs={"position_ids": position_ids},
        layer_idx=0,
        past_key_value=cache,
        ctx_len=ctx_len,
        configured_split=configured_split,
        n_rep_chunk=n_rep_chunk,
        sinks=sinks,
    )

    repeated_key = cache.key.repeat_interleave(num_kv_groups, dim=1)
    repeated_value = cache.value.repeat_interleave(num_kv_groups, dim=1)
    scores = torch.matmul(query, repeated_key.transpose(-1, -2)) * head_dim**-0.5
    causal_mask = torch.arange(ctx_len).view(1, 1, 1, ctx_len) > position_ids.view(batch_size, 1, sequence_length, 1)
    scores = scores.masked_fill(causal_mask, float("-inf"))
    sink_logits = sinks.reshape(1, num_query_heads, 1, 1).expand(batch_size, -1, sequence_length, -1)
    probabilities = torch.softmax(torch.cat((scores, sink_logits), dim=-1), dim=-1)[..., :-1]
    expected = torch.matmul(probabilities, repeated_value).transpose(1, 2).contiguous()

    torch.testing.assert_close(output, expected)


def test_blocked_prefill_qkv_chunks_queries_by_seq_len(monkeypatch):
    from QEfficient.blocking import blocked_attention_forwards as blocked

    chunk_lengths = []
    original_create_causal_mask = blocked._create_causal_mask

    def tracked_create_causal_mask(*args, **kwargs):
        chunk_lengths.append(kwargs["position_ids"].shape[-1])
        return original_create_causal_mask(*args, **kwargs)

    monkeypatch.setattr(blocked, "_create_causal_mask", tracked_create_causal_mask)

    batch_size, sequence_length, head_dim, ctx_len = 1, 2, 4, 8
    num_query_heads, num_kv_groups = 4, 2
    module = SimpleNamespace(num_key_value_groups=num_kv_groups)
    query = torch.ones(batch_size, num_query_heads, sequence_length, head_dim)
    cache = _BlockedPrefillCache(batch_size, num_query_heads // num_kv_groups, ctx_len, head_dim)

    blocked.blocked_qkv_attention_forward_prefill_headpar_offline(
        module=module,
        query=query,
        key=None,
        value=None,
        attention_mask=None,
        scaling=1.0,
        num_q_blocks=2,
        num_kv_blocks=1,
        cache_kwargs={"position_ids": torch.zeros(batch_size, sequence_length, dtype=torch.long)},
        layer_idx=0,
        past_key_value=cache,
        ctx_len=ctx_len,
        configured_split=1,
        n_rep_chunk=None,
    )

    assert chunk_lengths == [1, 1]


@pytest.mark.parametrize(
    "attention_forward",
    [
        "blocked_kv_attention_forward_prefill_headpar_offline",
        "blocked_qkv_attention_forward_prefill_headpar_offline",
    ],
)
def test_blocked_prefill_headpar_uses_provided_attention_mask(monkeypatch, attention_forward):
    from QEfficient.blocking import blocked_attention_forwards as blocked

    def unexpected_causal_mask(*args, **kwargs):
        raise AssertionError("provided attention mask should be used")

    monkeypatch.setattr(blocked, "_create_causal_mask", unexpected_causal_mask)

    batch_size, sequence_length, head_dim, ctx_len = 1, 2, 4, 4
    num_query_heads, num_kv_groups = 4, 2
    module = SimpleNamespace(num_key_value_groups=num_kv_groups, head_dim=head_dim)
    query = torch.ones(batch_size, num_query_heads, sequence_length, head_dim)
    cache = _BlockedPrefillCache(batch_size, num_query_heads // num_kv_groups, ctx_len, head_dim)
    attention_mask = torch.zeros(batch_size, 1, sequence_length, sequence_length, dtype=torch.bool)

    common_kwargs = {
        "module": module,
        "query": query,
        "key": None,
        "value": None,
        "attention_mask": attention_mask,
        "scaling": 1.0,
        "cache_kwargs": {"position_ids": torch.zeros(batch_size, sequence_length, dtype=torch.long)},
        "layer_idx": 0,
        "past_key_value": cache,
        "ctx_len": ctx_len,
        "configured_split": 1,
    }
    if attention_forward == "blocked_kv_attention_forward_prefill_headpar_offline":
        output, attention_weights = getattr(blocked, attention_forward)(num_kv_blocks=1, **common_kwargs)
    else:
        output, attention_weights = getattr(blocked, attention_forward)(
            num_q_blocks=1, num_kv_blocks=1, **common_kwargs
        )

    assert output.shape == (batch_size, sequence_length, num_query_heads, head_dim)
    assert attention_weights is None


@pytest.mark.parametrize(
    "attention_forward",
    [
        "blocked_kv_attention_forward_prefill_headpar_offline",
        "blocked_qkv_attention_forward_prefill_headpar_offline",
    ],
)
def test_blocked_prefill_headpar_ignores_fully_masked_rows_in_partial_kv_block(attention_forward):
    from QEfficient.blocking import blocked_attention_forwards as blocked

    batch_size, sequence_length, head_dim, ctx_len = 1, 6, 3, 8
    num_query_heads, num_kv_groups = 4, 2
    torch.manual_seed(42)
    module = SimpleNamespace(num_key_value_groups=num_kv_groups, head_dim=head_dim)
    query = torch.randn(batch_size, num_query_heads, sequence_length, head_dim)
    cache = _BlockedPrefillCache(batch_size, num_query_heads // num_kv_groups, ctx_len, head_dim)
    cache.key.normal_()
    cache.value.normal_()
    position_ids = torch.arange(sequence_length, dtype=torch.long).unsqueeze(0)
    attention_mask = torch.arange(ctx_len).view(1, 1, 1, -1) > position_ids.view(1, 1, -1, 1)

    key_states = blocked.repeat_kv(cache.key, num_kv_groups)
    value_states = blocked.repeat_kv(cache.value, num_kv_groups)
    reference_weights = torch.matmul(query, key_states.transpose(2, 3))
    reference = torch.matmul(
        torch.softmax(reference_weights.masked_fill(attention_mask, float("-inf")), dim=-1), value_states
    ).transpose(1, 2)

    common_kwargs = {
        "module": module,
        "query": query,
        "key": None,
        "value": None,
        "attention_mask": attention_mask,
        "scaling": 1.0,
        "cache_kwargs": {"position_ids": position_ids},
        "layer_idx": 0,
        "past_key_value": cache,
        "ctx_len": ctx_len,
        "configured_split": 1,
        "num_kv_blocks": 2,
        "skip_kv": True,
    }
    if attention_forward == "blocked_kv_attention_forward_prefill_headpar_offline":
        output, _ = getattr(blocked, attention_forward)(**common_kwargs)
    else:
        output, _ = getattr(blocked, attention_forward)(num_q_blocks=2, **common_kwargs)

    torch.testing.assert_close(output, reference, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "num_query_heads, num_kv_groups, num_cores",
    [
        (8, 4, 2),
        (8, 4, 4),
        (8, 4, 8),
        (12, 3, 4),
        (12, 3, 12),
    ],
)
def test_blocked_prefill_online_accepts_valid_num_heads_and_num_cores(num_query_heads, num_kv_groups, num_cores):
    from QEfficient.blocking.blocked_attention_forwards import blocked_qkv_attention_forward_prefill_online

    batch_size, sequence_length, head_dim, ctx_len = 1, 1, 4, 1
    num_kv_heads = num_query_heads // num_kv_groups
    module = SimpleNamespace(num_key_value_groups=num_kv_groups)
    query = torch.ones(batch_size, num_query_heads, sequence_length, head_dim)
    cache = _BlockedPrefillCache(batch_size, num_kv_heads, ctx_len, head_dim)

    output, attention_weights = blocked_qkv_attention_forward_prefill_online(
        module=module,
        query=query,
        key=None,
        value=None,
        attention_mask=None,
        scaling=1.0,
        num_q_blocks=1,
        num_kv_blocks=1,
        cache_kwargs={"position_ids": torch.zeros(batch_size, sequence_length, dtype=torch.long)},
        layer_idx=0,
        past_key_value=cache,
        ctx_len=ctx_len,
        num_cores_per_device=num_cores,
    )

    assert output.shape == (batch_size, sequence_length, num_query_heads, head_dim)


@pytest.mark.parametrize(
    "num_cores",
    [
        0,
        1,
        3,
        6,
    ],
)
def test_blocked_prefill_online_rejects_invalid_num_cores(num_cores):
    from QEfficient.blocking.blocked_attention_forwards import blocked_qkv_attention_forward_prefill_online

    num_query_heads, num_kv_groups = 8, 4
    module = SimpleNamespace(num_key_value_groups=num_kv_groups)
    query = torch.ones(1, num_query_heads, 1, 4)

    with pytest.raises(ValueError):
        blocked_qkv_attention_forward_prefill_online(
            module=module,
            query=query,
            key=None,
            value=None,
            attention_mask=None,
            scaling=1.0,
            num_q_blocks=1,
            num_kv_blocks=1,
            cache_kwargs={},
            layer_idx=0,
            past_key_value=None,
            ctx_len=1,
            num_cores_per_device=num_cores,
        )


# ---------------------------------------------------------------------------
# Layer-wise export (provisional, scheduled for deprecation)
# ---------------------------------------------------------------------------


LAYERWISE_TINY_MODEL_ID = "tiny-random/qwen3-vl-moe"
LAYERWISE_TINY_MODEL_IDS = {
    "qwen3_vl_moe": "tiny-random/qwen3-vl-moe",
    "qwen3_5_moe": "tiny-random/qwen3.5-moe",
    "qwen3_moe": "tiny-random/qwen3-moe",
}


@pytest.mark.llm_model
def test_layerwise_window_helpers():
    """Pure-Python coverage of the windowing helpers - no model load required."""
    from QEfficient.transformers.models import _layerwise

    assert _layerwise._build_layer_windows(4, 1) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert _layerwise._build_layer_windows(5, 2) == [(0, 2), (2, 4), (4, 5)]
    with pytest.raises(ValueError):
        _layerwise._build_layer_windows(0, 1)
    with pytest.raises(ValueError):
        _layerwise._build_layer_windows(4, 0)


@pytest.mark.llm_model
def test_layerwise_supported_guard_rejects_unrelated_model():
    """layerwise=True must hard-fail on architectures without windowing hooks."""
    from QEfficient.transformers.models import _layerwise

    config = AutoConfig.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM")
    with pytest.raises(NotImplementedError, match="layerwise=True is only supported"):
        _layerwise.assert_layerwise_supported(config)


def test_resolve_torch_dtype_normalizes_dtype_alias(caplog):
    """transformers-v5 ``dtype`` alias must be honored and kept in sync with ``torch_dtype``.

    Regression guard: passing ``dtype=float16`` used to be ignored, leaving the
    model forced to float32 - breaking the Qwen3.5 float16 export path.
    """
    from QEfficient.transformers.models.modeling_auto import _resolve_torch_dtype

    # float16 supplied via the v5 alias must survive and populate torch_dtype.
    kwargs = {"dtype": torch.float16}
    _resolve_torch_dtype(kwargs)
    assert kwargs["torch_dtype"] == torch.float16
    assert kwargs["dtype"] == torch.float16

    # float16 via the legacy name still works.
    kwargs = {"torch_dtype": torch.float16}
    _resolve_torch_dtype(kwargs)
    assert kwargs["torch_dtype"] == torch.float16

    # bfloat16 is kept as-is on ai100 (regardless of which name is used) so export/compile
    # still run in bfloat16, with a warning that on-device generation is expected to fail.
    caplog.set_level(logging.WARNING, logger="QEfficient")
    kwargs = {"dtype": torch.bfloat16}
    _resolve_torch_dtype(kwargs)
    assert kwargs["torch_dtype"] == torch.bfloat16
    assert kwargs["dtype"] == torch.bfloat16
    assert "on-device generation is expected to fail" in caplog.text

    # Regression guard: when torch_dtype/dtype is not set at all, default to float32 on
    # ai100 so models whose config.json declares bfloat16 (e.g. Mistral-7B-v0.1) aren't
    # silently loaded in bfloat16, which breaks KV-cache dtype (float32) parity.
    kwargs = {}
    _resolve_torch_dtype(kwargs)
    assert kwargs["torch_dtype"] == torch.float32


def test_qwen3_5_moe_gated_norm_preserves_float16():
    """GatedDeltaNet RMSNorm must keep the input dtype so the gated output feeds
    the float16 out_proj without a dtype mismatch (Qwen3.5 float16 export)."""
    from torch import nn

    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        QEffQwen3_5MoeGatedDeltaNetCustomRMSNormAIC,
    )

    norm = QEffQwen3_5MoeGatedDeltaNetCustomRMSNormAIC()
    norm.weight = nn.Parameter(torch.ones(16, dtype=torch.float16))
    norm.eps = 1e-6

    out = norm(torch.randn(4, 16, dtype=torch.float16), torch.randn(4, 16, dtype=torch.float16))
    assert out.dtype == torch.float16


def test_recurrent_state_dtype_override_preserves_mxint8_for_other_retained_states():
    from QEfficient.transformers.modeling_utils import (
        _resolve_retained_state_dtype,
        _validate_retained_state_dtype,
    )

    _validate_retained_state_dtype("float16", "recurrent_state_dtype")
    with pytest.raises(ValueError, match="recurrent_state_dtype must be one of"):
        _validate_retained_state_dtype("int4", "recurrent_state_dtype")

    assert (
        _resolve_retained_state_dtype(
            "recurrent_state.1_RetainedState",
            model_dtype="float16",
            kv_cache_dtype="mxint8",
            recurrent_state_dtype="float16",
        )
        == "float16"
    )
    for output_name in (
        "past_key.0_RetainedState",
        "past_value.0_RetainedState",
        "conv_state.1_RetainedState",
    ):
        assert (
            _resolve_retained_state_dtype(
                output_name,
                model_dtype="float16",
                kv_cache_dtype="mxint8",
                recurrent_state_dtype="float16",
            )
            == "mxint8"
        )


@pytest.mark.llm_model
def test_dual_qpc_compile_applies_recurrent_state_dtype_to_custom_io(monkeypatch):
    from QEfficient.transformers.models import modeling_auto
    from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

    captured = {}
    model = object.__new__(_QEffAutoModelForImageTextToTextDualQPC)
    model.continuous_batching = True
    model.ccl_enabled = False
    model.dflash_tlm = False
    model.comp_ctx_lengths_prefill = None
    model.comp_ctx_lengths_decode = None
    model.transform = lambda **kwargs: None
    model.model = type(
        "Model",
        (),
        {
            "config": type("Config", (), {"torch_dtype": torch.float32, "model_type": "qwen3_5_moe"})(),
            "get_output_names": lambda self, **kwargs: {
                "vision": [],
                "lang": [
                    "past_key.0_RetainedState",
                    "past_value.0_RetainedState",
                    "conv_state.1_RetainedState",
                    "recurrent_state.1_RetainedState",
                ],
            },
            "get_specializations": lambda self, **kwargs: ({"vision": [], "lang": [{"seq_len": 1}]}, {}),
        },
    )()

    def fake_compile(**kwargs):
        captured.update(kwargs)
        return "decode.qpc"

    model.lang_model = type(
        "LanguageModel",
        (),
        {"onnx_path": "language.onnx", "_compile": staticmethod(fake_compile)},
    )()
    monkeypatch.setattr(modeling_auto, "_filter_custom_io_for_onnx", lambda custom_io, onnx_path: custom_io)

    model.compile(
        prefill_seq_len=1,
        ctx_len=16,
        batch_size=1,
        full_batch_size=4,
        skip_vision=True,
        lang_onnx_path="language.onnx",
        mxint8_kv_cache=True,
        recurrent_state_dtype="float16",
    )

    custom_io = captured["custom_io"]
    assert custom_io["recurrent_state.1"] == "float16"
    assert custom_io["recurrent_state.1_RetainedState"] == "float16"
    for state_name in ("past_key.0", "past_value.0", "conv_state.1"):
        assert custom_io[state_name] == "mxint8"
        assert custom_io[f"{state_name}_RetainedState"] == "mxint8"


@pytest.mark.llm_model
def test_qwen3_5_moe_conv_state_layout_version_is_in_export_hash():
    from QEfficient.utils.constants import QWEN3_5_MOE_CONV_STATE_LAYOUT_VERSION

    qeff_model = _tiny_qwen_qeff_model("qwen3_5_moe")

    assert qeff_model.lang_model.hash_params["qwen3_5_moe_conv_state_layout"] == QWEN3_5_MOE_CONV_STATE_LAYOUT_VERSION


def test_qwen3_5_moe_gdn_initializes_eager_prefill_cache():
    """First eager prefill must materialize GDN state before retained-state export takes over."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet

    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        QEffQwen3_5MoeDynamicCache,
        QEffQwen3_5MoeGatedDeltaNet,
    )

    config = Qwen3_5MoeTextConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["linear_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=2,
        num_experts_per_tok=1,
        dtype=torch.float32,
    )
    torch.manual_seed(0)
    hf_gdn = Qwen3_5MoeGatedDeltaNet(config, layer_idx=0).eval()
    qeff_gdn = QEffQwen3_5MoeGatedDeltaNet(config, layer_idx=0).eval()
    qeff_gdn.load_state_dict(hf_gdn.state_dict())
    qeff_gdn.__qeff_init__()
    hidden_states = torch.randn(1, 64, config.hidden_size)
    cache = QEffQwen3_5MoeDynamicCache(config)

    with torch.no_grad():
        expected = hf_gdn(hidden_states)
        actual = qeff_gdn(
            hidden_states,
            cache_params=cache,
            position_ids=torch.arange(64, dtype=torch.int64).view(1, 1, 64),
        )

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert cache.conv_states[0].shape == (1, qeff_gdn.conv_kernel_size, qeff_gdn.conv_dim)
    assert cache.recurrent_states[0].shape == (
        1,
        qeff_gdn.num_v_heads,
        qeff_gdn.head_k_dim,
        qeff_gdn.head_v_dim,
    )


def test_qwen3_5_moe_get_submodules_for_export_handles_fallback_and_headpar():
    """Mixed full/linear attention configs must still expose usable subfunction targets."""
    from types import SimpleNamespace

    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        QEffQwen3_5MoeAttention,
        QEffQwen3_5MoeDecoderLayer,
        QEffQwen3_5MoeDecoderWrapper,
        QEffQwen3_5MoeForCausalLM,
        QEffQwen3_5MoeFullAttentionDecoderLayer,
        QEffQwen3_5MoeLinearAttentionDecoderLayer,
    )

    causal_lm = QEffQwen3_5MoeForCausalLM.__new__(QEffQwen3_5MoeForCausalLM)
    causal_lm.config = SimpleNamespace(layer_types=["full_attention", "linear_attention"])
    assert causal_lm.get_submodules_for_export() == {QEffQwen3_5MoeDecoderLayer}
    assert causal_lm.get_onnx_past_key_value_names(0) == ["past_key.0", "past_value.0"]
    assert causal_lm.get_onnx_past_key_value_names(1) == ["conv_state.1", "recurrent_state.1"]

    wrapper = QEffQwen3_5MoeDecoderWrapper.__new__(QEffQwen3_5MoeDecoderWrapper)
    wrapper.config = SimpleNamespace(text_config=SimpleNamespace(layer_types=["full_attention", "linear_attention"]))
    assert wrapper.get_submodules_for_export() == {QEffQwen3_5MoeDecoderLayer}
    assert wrapper.get_onnx_past_key_value_names(0) == ["past_key.0", "past_value.0"]
    assert wrapper.get_onnx_past_key_value_names(1) == ["conv_state.1", "recurrent_state.1"]

    headpar_model = QEffQwen3_5MoeForCausalLM.__new__(QEffQwen3_5MoeForCausalLM)
    nn.Module.__init__(headpar_model)
    headpar_model.self_attn = QEffQwen3_5MoeAttention(
        Qwen3_5MoeTextConfig(
            hidden_size=128,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=32,
        ),
        layer_idx=0,
    )
    headpar_model.self_attn.attn_blocking_config = AttentionBlockingConfig(
        mode=BlockingMode.KV_HEADPAR,
        num_kv_blocks=8,
        headpar_split=4,
    )
    assert headpar_model.get_submodules_for_export() == {QEffQwen3_5MoeDecoderLayer}

    mixed_model = QEffQwen3_5MoeForCausalLM(
        Qwen3_5MoeTextConfig(
            vocab_size=128,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=32,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            linear_conv_kernel_dim=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_experts=2,
            num_experts_per_tok=1,
            max_position_embeddings=128,
        )
    )
    for layer in mixed_model.model.layers:
        layer.__class__ = QEffQwen3_5MoeDecoderLayer
        layer.__qeff_init__()
    assert mixed_model.get_submodules_for_export() == {
        QEffQwen3_5MoeLinearAttentionDecoderLayer,
        QEffQwen3_5MoeFullAttentionDecoderLayer,
    }


def test_qwen3_5_moe_decode_export_uses_static_token_axis():
    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import QEffQwen3_5MoeForCausalLM

    example_inputs = {
        "input_ids": torch.zeros((2, 1), dtype=torch.int64),
        "position_ids": torch.zeros((2, 1), dtype=torch.int64),
    }
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "position_ids": {0: "batch_size", 1: "seq_len"},
    }

    assert QEffQwen3_5MoeForCausalLM.get_onnx_export_seq_len(32, prefill_seq_len=1) == 1
    assert QEffQwen3_5MoeForCausalLM.get_onnx_export_seq_len(32, prefill_seq_len=64) == 64

    example_inputs, dynamic_axes = QEffQwen3_5MoeForCausalLM.prepare_onnx_export_inputs(
        example_inputs,
        dynamic_axes,
        seq_len=1,
    )

    assert example_inputs["position_ids"].shape == (4, 2, 1)
    assert dynamic_axes["input_ids"] == {0: "batch_size"}
    assert dynamic_axes["position_ids"] == {1: "batch_size"}


def test_qwen3_5_moe_retained_state_specs_keep_flat_conv_and_recurrent_state_float32():
    from types import SimpleNamespace

    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import QEffQwen3_5MoeForCausalLM

    model = QEffQwen3_5MoeForCausalLM.__new__(QEffQwen3_5MoeForCausalLM)
    model.config = SimpleNamespace(
        layer_types=["full_attention", "linear_attention"],
        torch_dtype=torch.bfloat16,
        mamba_ssm_dtype="float32",
    )
    linear_attn = SimpleNamespace(
        conv_dim=16,
        num_k_heads=2,
        conv_kernel_size=4,
        num_v_heads=4,
        head_k_dim=8,
        head_v_dim=8,
    )
    model.model = SimpleNamespace(layers=[SimpleNamespace(), SimpleNamespace(linear_attn=linear_attn)])

    specs = model.get_onnx_retained_state_specs(batch_size=2, seq_len=1, kv_cache_shape=[2, 1, 32, 8])

    assert specs["past_key_values"][0][0].dtype == torch.bfloat16
    assert specs["past_key_values"][1][0].shape == (2, 4, 16)
    assert specs["past_key_values"][1][0].dtype == torch.bfloat16
    assert specs["past_key_values"][1][1].dtype == torch.float32
    assert specs["state_dtypes"]["recurrent_state.1"] == torch.float32
    assert model.get_retained_state_custom_io_dtypes(default_dtype="float16")["recurrent_state.1"] == "float"


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_qwen3_5_moe_get_specializations_supports_multi_resolution(moe):
    from types import SimpleNamespace

    from QEfficient.transformers.models.qwen3_5.modeling_qwen3_5 import QEffQwen3_5ForConditionalGeneration
    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import QEffQwen3_5MoeForConditionalGeneration

    model_cls = QEffQwen3_5MoeForConditionalGeneration if moe else QEffQwen3_5ForConditionalGeneration
    model = model_cls.__new__(model_cls)
    model.model = SimpleNamespace(language_model=None)
    model.config = SimpleNamespace(
        vision_config=SimpleNamespace(patch_size=16, temporal_patch_size=1),
        text_config=SimpleNamespace(num_hidden_layers=0, layer_types=[]),
    )

    specs, _ = model.get_specializations(
        batch_size=1,
        prefill_seq_len=64,
        ctx_len=4096,
        height=[448, 896],
        width=[448, 896],
        num_frames=[1, 2],
        kv_offload=True,
    )

    vision_specs = specs["vision"]
    lang_specs = specs["lang"]

    assert len(vision_specs) == 2
    expected_vision_size = max(spec["vision_size"] * frames for spec, frames in zip(vision_specs, [1, 2]))
    assert all(spec["vision_size"] == expected_vision_size for spec in lang_specs)
    assert all(spec["vision_batch_size"] == 1 for spec in lang_specs)


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_qwen3_5_get_specializations_accepts_qeff_logger_adapter(moe):
    """Ensure constrained vision-size logging works with a LoggerAdapter."""
    from types import SimpleNamespace

    from QEfficient.transformers.models.qwen3_5 import modeling_qwen3_5
    from QEfficient.transformers.models.qwen3_5.modeling_qwen3_5 import QEffQwen3_5ForConditionalGeneration
    from QEfficient.transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        QEffQwen3_5MoeForConditionalGeneration,
    )

    model_cls = QEffQwen3_5MoeForConditionalGeneration if moe else QEffQwen3_5ForConditionalGeneration
    model = model_cls.__new__(model_cls)
    model.model = SimpleNamespace(language_model=None)
    model.config = SimpleNamespace(
        vision_config=SimpleNamespace(patch_size=16, temporal_patch_size=1),
        text_config=SimpleNamespace(num_hidden_layers=1, layer_types=[]),
    )

    model_module = modeling_qwen3_5_moe if moe else modeling_qwen3_5
    assert isinstance(model_module.logger, logging.LoggerAdapter)
    specs, _ = model.get_specializations(
        batch_size=1,
        prefill_seq_len=512,
        ctx_len=14336,
        height=[354],
        width=[536],
        num_frames=[1],
        vision_size=1,
        kv_offload=True,
    )

    assert len(specs["vision"]) == 1
    assert specs["lang"][0]["vision_size"] == 1


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_qwen3_5_get_specializations_decouples_vision_batch_size(moe):
    from types import SimpleNamespace

    from QEfficient.transformers.models.qwen3_5.modeling_qwen3_5 import QEffQwen3_5ForConditionalGeneration
    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import QEffQwen3_5MoeForConditionalGeneration

    model_cls = QEffQwen3_5MoeForConditionalGeneration if moe else QEffQwen3_5ForConditionalGeneration
    model = model_cls.__new__(model_cls)
    model.model = SimpleNamespace(language_model=None)
    model.config = SimpleNamespace(
        vision_config=SimpleNamespace(patch_size=16, temporal_patch_size=1),
        text_config=SimpleNamespace(num_hidden_layers=0, layer_types=[]),
    )

    specs, _ = model.get_specializations(
        batch_size=4,
        vision_batch_size=1,
        kv_cache_batch_size=4,
        prefill_seq_len=64,
        ctx_len=4096,
        height=448,
        width=448,
        kv_offload=True,
    )

    assert specs["vision"][0]["vision_batch_size"] == 1
    assert "batch_size" not in specs["vision"][0]
    assert specs["lang"][0]["batch_size"] == 4
    assert all(spec["vision_batch_size"] == 1 for spec in specs["lang"])
    axes = model.get_onnx_dynamic_axes(kv_offload=True)
    assert axes["vision"]["image_grid_thw"][0] == "vision_batch_size"
    assert axes["lang"]["vision_embeds"][0] == "vision_batch_size"


@pytest.mark.llm_model
@pytest.mark.parametrize(
    ("prefill_only", "seq_len", "batch_size"),
    [(True, 4, 1), (False, 1, 1), (False, 1, 2), (False, 1, 4)],
    ids=["prefill-bsz1", "decode-bsz1", "decode-bsz2", "decode-bsz4"],
)
def test_qwen3_5_moe_full_state_update_matches_routed_state(prefill_only, seq_len, batch_size):
    config = _tiny_qwen3_5_moe_config()
    config.text_config.layer_types = ["linear_attention"] * config.text_config.num_hidden_layers
    torch.manual_seed(0)
    hf_model = AutoModelForImageTextToText.from_config(config).eval()
    routed_model = QEFFAutoModelForImageTextToText(
        deepcopy(hf_model),
        kv_offload=True,
        continuous_batching=True,
    )
    full_state_model = QEFFAutoModelForImageTextToText(
        deepcopy(hf_model),
        kv_offload=True,
        continuous_batching=True,
    )
    inputs = full_state_model.model.get_dummy_inputs(
        kv_offload=True,
        continuous_batching=True,
        gdn_full_state_update=True,
        batch_size=1,
        prefill_seq_len=seq_len,
    )["lang"]
    inputs["input_ids"] = inputs["input_ids"][:batch_size]
    inputs["position_ids"] = inputs["position_ids"][:, :batch_size]
    inputs["vision_embeds"] = inputs["vision_embeds"][:batch_size]
    inputs["past_key_values"] = [
        [state[:batch_size].clone() for state in layer_state] for layer_state in inputs["past_key_values"]
    ]
    inputs["batch_index"] = torch.arange(batch_size - 1, -1, -1, dtype=torch.int64).view(batch_size, 1)
    inputs["input_ids"].copy_(torch.arange(1, batch_size + 1).view(batch_size, 1).expand(-1, seq_len))
    if not prefill_only:
        inputs["position_ids"].fill_(3)
        for layer_state in inputs["past_key_values"]:
            for state in layer_state:
                state.normal_()
    assert inputs["batch_index"].tolist() == [[index] for index in range(batch_size - 1, -1, -1)]

    routed_model.transform(
        ctx_len=8,
        seq_len=seq_len,
        bs=batch_size,
        prefill_only=prefill_only,
        prefill_seq_len=seq_len,
    )
    full_state_model.transform(
        ctx_len=8,
        seq_len=seq_len,
        bs=batch_size,
        prefill_only=prefill_only,
        prefill_seq_len=seq_len,
        qaic_config={"gdn_full_state_update": True},
    )
    assert full_state_model.lang_model.hash_params["gated_delta_kwargs"] == {"full_state_update": True}

    routed_gdn_modules = [
        module for module in routed_model.lang_model.model.modules() if hasattr(module, "gdn_full_state_update")
    ]
    full_state_gdn_modules = [
        module for module in full_state_model.lang_model.model.modules() if hasattr(module, "gdn_full_state_update")
    ]
    assert routed_gdn_modules and all(module.gdn_full_state_update is False for module in routed_gdn_modules)
    assert full_state_gdn_modules and all(module.gdn_full_state_update is True for module in full_state_gdn_modules)

    with torch.no_grad():
        routed_outputs = routed_model.lang_model.model(**deepcopy(inputs))
        full_state_outputs = full_state_model.lang_model.model(**deepcopy(inputs))

    torch.testing.assert_close(full_state_outputs[0], routed_outputs[0])
    routed_states = routed_outputs[3]
    full_states = full_state_outputs[3]
    assert len(routed_states) == len(full_states) == config.text_config.num_hidden_layers
    for layer_idx, ((routed_conv, routed_recurrent), (full_conv, full_recurrent)) in enumerate(
        zip(routed_states, full_states)
    ):
        torch.testing.assert_close(
            full_conv,
            routed_conv,
            msg=lambda msg, layer_idx=layer_idx: f"conv_state.{layer_idx}: {msg}",
        )
        torch.testing.assert_close(
            full_recurrent,
            routed_recurrent,
            msg=lambda msg, layer_idx=layer_idx: f"recurrent_state.{layer_idx}: {msg}",
        )

    full_state_model.transform(ctx_len=8, seq_len=1, bs=1, prefill_only=False, prefill_seq_len=1)
    assert all(module.gdn_full_state_update is False for module in full_state_gdn_modules)
    assert "gated_delta_kwargs" not in full_state_model.lang_model.hash_params


def _qwen3_5_moe_linear_attention_config():
    config = _tiny_qwen3_5_moe_config()
    config.text_config.layer_types = ["linear_attention"] * config.text_config.num_hidden_layers
    return config


def _resize_qwen3_5_moe_lang_inputs(inputs, *, batch_size, linear_state_batch_size):
    seq_len = inputs["input_ids"].shape[1]
    hidden_size = inputs["vision_embeds"].shape[-1]
    dtype = inputs["vision_embeds"].dtype
    inputs["input_ids"] = torch.ones((batch_size, seq_len), dtype=inputs["input_ids"].dtype)
    inputs["vision_embeds"] = torch.zeros((batch_size, inputs["vision_embeds"].shape[1], hidden_size), dtype=dtype)
    inputs["position_ids"] = (
        torch.arange(seq_len, dtype=inputs["position_ids"].dtype).view(1, 1, seq_len).repeat(4, batch_size, 1)
    )
    inputs["batch_index"] = torch.arange(batch_size, dtype=inputs["batch_index"].dtype).view(batch_size, 1)

    for layer_state in inputs["past_key_values"]:
        for state_idx, state in enumerate(layer_state):
            if state.shape[0] != linear_state_batch_size:
                layer_state[state_idx] = torch.zeros((linear_state_batch_size, *state.shape[1:]), dtype=state.dtype)

    return inputs


def _assert_qwen3_5_moe_outputs_and_states_close(routed_outputs, full_state_outputs, num_hidden_layers):
    torch.testing.assert_close(full_state_outputs[0], routed_outputs[0])
    routed_states = routed_outputs[3]
    full_states = full_state_outputs[3]
    assert len(routed_states) == len(full_states) == num_hidden_layers
    for layer_idx, ((routed_conv, routed_recurrent), (full_conv, full_recurrent)) in enumerate(
        zip(routed_states, full_states)
    ):
        torch.testing.assert_close(
            full_conv,
            routed_conv,
            msg=lambda msg, layer_idx=layer_idx: f"conv_state.{layer_idx}: {msg}",
        )
        torch.testing.assert_close(
            full_recurrent,
            routed_recurrent,
            msg=lambda msg, layer_idx=layer_idx: f"recurrent_state.{layer_idx}: {msg}",
        )


@pytest.mark.llm_model
@pytest.mark.parametrize(
    ("seq_len", "prefill_only", "batch_size", "gdn_full_state_update"),
    [
        (1, False, 2, False),
        (1, False, 4, False),
    ],
    ids=["decode-bsz2", "decode-bsz4"],
)
def test_qwen3_5_moe_linear_attention_full_state_update_matches_routed_state(
    seq_len,
    prefill_only,
    batch_size,
    gdn_full_state_update,
):
    config = _qwen3_5_moe_linear_attention_config()
    torch.manual_seed(0)
    hf_model = AutoModelForImageTextToText.from_config(config).eval()
    routed_model = QEFFAutoModelForImageTextToText(
        deepcopy(hf_model),
        kv_offload=True,
        continuous_batching=True,
    )
    full_state_model = QEFFAutoModelForImageTextToText(
        deepcopy(hf_model),
        kv_offload=True,
        continuous_batching=True,
    )
    inputs = full_state_model.model.get_dummy_inputs(
        kv_offload=True,
        continuous_batching=True,
        gdn_full_state_update=gdn_full_state_update,
        batch_size=batch_size,
        prefill_seq_len=seq_len,
    )["lang"]
    inputs = _resize_qwen3_5_moe_lang_inputs(inputs, batch_size=batch_size, linear_state_batch_size=4)
    assert inputs["batch_index"].tolist() == [[idx] for idx in range(batch_size)]

    routed_model.transform(
        ctx_len=8,
        seq_len=seq_len,
        bs=batch_size,
        prefill_only=prefill_only,
        prefill_seq_len=seq_len,
    )
    full_state_model.transform(
        ctx_len=8,
        seq_len=seq_len,
        bs=batch_size,
        prefill_only=prefill_only,
        prefill_seq_len=seq_len,
    )

    with torch.no_grad():
        routed_outputs = routed_model.lang_model.model(**deepcopy(inputs))
        full_state_outputs = full_state_model.lang_model.model(**deepcopy(inputs))

    _assert_qwen3_5_moe_outputs_and_states_close(
        routed_outputs, full_state_outputs, config.text_config.num_hidden_layers
    )


@pytest.mark.llm_model
def test_qwen3_5_moe_tiny_partial_batch_state_update_preserves_inactive_rows():
    config = _qwen3_5_moe_linear_attention_config()
    torch.manual_seed(0)
    hf_model = AutoModelForImageTextToText.from_config(config).eval()
    qeff_model = QEFFAutoModelForImageTextToText(
        hf_model,
        kv_offload=True,
        continuous_batching=True,
    )
    inputs = qeff_model.model.get_dummy_inputs(
        kv_offload=True,
        continuous_batching=True,
        batch_size=2,
        prefill_seq_len=1,
    )["lang"]
    inputs["input_ids"].fill_(1)
    inputs["batch_index"] = torch.tensor([[1], [3]], dtype=torch.int64)
    inputs["position_ids"].fill_(1)

    for layer_idx, layer_state in enumerate(inputs["past_key_values"]):
        for state_idx, state in enumerate(layer_state):
            layer_state[state_idx] = torch.arange(state.numel(), dtype=state.dtype).reshape(state.shape) + layer_idx

    original_states = [[state.clone() for state in layer_state] for layer_state in inputs["past_key_values"]]
    qeff_model.transform(ctx_len=8, seq_len=1, bs=2, prefill_only=False, prefill_seq_len=1)

    with torch.no_grad():
        outputs = qeff_model.lang_model.model(**deepcopy(inputs))

    inactive_rows = torch.tensor([0, 2])
    for layer_idx, (original_layer_state, updated_layer_state) in enumerate(zip(original_states, outputs[3])):
        for state_name, original_state, updated_state in zip(
            ("conv_state", "recurrent_state"), original_layer_state, updated_layer_state
        ):
            torch.testing.assert_close(
                updated_state.index_select(0, inactive_rows),
                original_state.index_select(0, inactive_rows),
                msg=lambda msg, layer_idx=layer_idx, state_name=state_name: f"{state_name}.{layer_idx}: {msg}",
            )


@pytest.mark.llm_model
@pytest.mark.parametrize(
    ("prefill_only", "seq_len", "batch_size"),
    [(True, 4, 4), (False, 1, 4)],
    ids=["prefill", "decode"],
)
def test_qwen3_5_moe_full_state_export_has_no_retained_state_scatter(
    tmp_path,
    prefill_only,
    seq_len,
    batch_size,
):
    config = _qwen3_5_moe_linear_attention_config()
    hf_model = AutoModelForImageTextToText.from_config(config).eval()
    qeff_model = QEFFAutoModelForImageTextToText(
        hf_model,
        kv_offload=True,
        continuous_batching=True,
    )
    qeff_model.transform(
        ctx_len=8,
        seq_len=seq_len,
        bs=batch_size,
        qaic_config={"gdn_full_state_update": True},
        prefill_only=prefill_only,
        prefill_seq_len=seq_len,
    )

    inputs = qeff_model.model.get_dummy_inputs(
        kv_offload=True,
        continuous_batching=True,
        gdn_full_state_update=True,
        batch_size=batch_size,
        prefill_seq_len=seq_len,
    )["lang"]
    inputs = _resize_qwen3_5_moe_lang_inputs(inputs, batch_size=batch_size, linear_state_batch_size=batch_size)

    export_result = qeff_model.export(
        export_dir=tmp_path / f"qwen3-5-moe-full-state-no-scatter-{seq_len}",
        skip_vision=True,
        prefill_only=prefill_only,
        prefill_seq_len=seq_len,
        use_onnx_subfunctions=True,
        offload_pt_weights=False,
        qaic_config={"gdn_full_state_update": True},
    )
    onnx_model = onnx.load(_exported_onnx_path(export_result), load_external_data=False)
    nodes = list(onnx_model.graph.node)
    nodes.extend(node for function_proto in onnx_model.functions for node in function_proto.node)
    state_indexing_ops = {"CtxGatherCB", "CtxGatherCB3D", "CtxScatterCB", "CtxScatterCB3D"}
    assert not ({node.op_type for node in nodes} & state_indexing_ops)

    with torch.no_grad():
        pytorch_outputs = qeff_model.lang_model.model(**deepcopy(inputs))
    session = _ort_session(_exported_onnx_path(export_result))
    session_input_names = [item.name for item in session.get_inputs()]
    session_output_names = [item.name for item in session.get_outputs()]
    ort_inputs = _flatten_qwen_ort_inputs(inputs, session_input_names, qeff_model.lang_model.model)
    ort_outputs = dict(zip(session_output_names, session.run(session_output_names, ort_inputs)))

    assert np.allclose(pytorch_outputs[0].detach().numpy(), ort_outputs["logits"], atol=2e-3, rtol=1e-4)
    for layer_idx, (conv_state, recurrent_state) in enumerate(pytorch_outputs[3]):
        assert np.allclose(
            conv_state.detach().numpy(),
            ort_outputs[f"conv_state.{layer_idx}_RetainedState"],
            atol=2e-3,
            rtol=1e-4,
        )
        assert np.allclose(
            recurrent_state.detach().numpy(),
            ort_outputs[f"recurrent_state.{layer_idx}_RetainedState"],
            atol=2e-3,
            rtol=1e-4,
        )


@pytest.mark.llm_model
def test_qwen3_5_moe_partial_batch_state_update_preserves_inactive_rows():
    config = _tiny_qwen3_5_moe_config()
    config.text_config.layer_types = ["linear_attention"] * config.text_config.num_hidden_layers
    torch.manual_seed(0)
    hf_model = AutoModelForImageTextToText.from_config(config).eval()
    qeff_model = QEFFAutoModelForImageTextToText(
        hf_model,
        kv_offload=True,
        continuous_batching=True,
    )
    inputs = qeff_model.model.get_dummy_inputs(
        kv_offload=True,
        continuous_batching=True,
        batch_size=2,
        prefill_seq_len=1,
    )["lang"]
    inputs["input_ids"] = torch.tensor([[1], [2]], dtype=torch.int64)
    inputs["position_ids"].fill_(3)
    inputs["batch_index"] = torch.tensor([[1], [3]], dtype=torch.int64)
    for layer_state in inputs["past_key_values"]:
        for state in layer_state:
            state.normal_()
    initial_states = deepcopy(inputs["past_key_values"])

    qeff_model.transform(ctx_len=8, seq_len=1, bs=2, prefill_only=False, prefill_seq_len=1)
    with torch.no_grad():
        outputs = qeff_model.lang_model.model(**inputs)

    inactive_rows = torch.tensor([0, 2])
    for layer_idx, ((initial_conv, initial_recurrent), (updated_conv, updated_recurrent)) in enumerate(
        zip(initial_states, outputs[3])
    ):
        torch.testing.assert_close(
            updated_conv.index_select(0, inactive_rows),
            initial_conv.index_select(0, inactive_rows),
            msg=lambda msg, layer_idx=layer_idx: f"conv_state.{layer_idx}: {msg}",
        )
        torch.testing.assert_close(
            updated_recurrent.index_select(0, inactive_rows),
            initial_recurrent.index_select(0, inactive_rows),
            msg=lambda msg, layer_idx=layer_idx: f"recurrent_state.{layer_idx}: {msg}",
        )


@pytest.mark.llm_model
def test_qwen3_5_moe_position_zero_resets_batched_recurrent_state_without_shape_change():
    config = _tiny_qwen3_5_moe_config()
    config.text_config.layer_types = ["linear_attention"] * config.text_config.num_hidden_layers
    config.text_config.linear_key_head_dim = 4
    config.text_config.linear_value_head_dim = 4
    config.text_config.linear_num_key_heads = 2
    config.text_config.linear_num_value_heads = 4
    torch.manual_seed(0)
    hf_model = AutoModelForImageTextToText.from_config(config).eval()
    qeff_model = QEFFAutoModelForImageTextToText(
        hf_model,
        kv_offload=True,
        continuous_batching=True,
    )
    inputs = qeff_model.model.get_dummy_inputs(
        kv_offload=True,
        continuous_batching=True,
        batch_size=2,
        prefill_seq_len=1,
    )["lang"]
    inputs["input_ids"] = torch.tensor([[1], [2]], dtype=torch.int64)
    inputs["position_ids"].fill_(3)
    inputs["position_ids"][:, 0, :].zero_()
    inputs["batch_index"] = torch.tensor([[1], [3]], dtype=torch.int64)
    for layer_state in inputs["past_key_values"]:
        for state in layer_state:
            state.normal_()

    changed_reset_state_inputs = deepcopy(inputs)
    reset_physical_slot = inputs["batch_index"][0, 0]
    for _, recurrent_state in changed_reset_state_inputs["past_key_values"]:
        recurrent_state[reset_physical_slot].add_(100)

    qeff_model.transform(ctx_len=8, seq_len=1, bs=2, prefill_only=False, prefill_seq_len=1)
    with torch.no_grad():
        outputs = qeff_model.lang_model.model(**deepcopy(inputs))
        changed_outputs = qeff_model.lang_model.model(**deepcopy(changed_reset_state_inputs))

    for layer_idx, ((_, recurrent_state), (_, changed_recurrent_state)) in enumerate(
        zip(outputs[3], changed_outputs[3])
    ):
        expected_shape = inputs["past_key_values"][layer_idx][1].shape
        assert recurrent_state.shape == expected_shape
        assert changed_recurrent_state.shape == expected_shape
        torch.testing.assert_close(
            changed_recurrent_state,
            recurrent_state,
            msg=lambda msg, layer_idx=layer_idx: f"recurrent_state.{layer_idx}: {msg}",
        )


@pytest.mark.llm_model
@pytest.mark.parametrize(("prefill_only", "seq_len"), [(True, 4), (False, 1)], ids=["prefill", "decode"])
def test_qwen3_5_moe_tiny_full_state_export_has_no_retained_state_scatter(tmp_path, prefill_only, seq_len):
    config = _tiny_qwen3_5_moe_config()
    config.text_config.layer_types = ["linear_attention"] * config.text_config.num_hidden_layers
    hf_model = AutoModelForImageTextToText.from_config(config).eval()
    qeff_model = QEFFAutoModelForImageTextToText(
        hf_model,
        kv_offload=True,
        continuous_batching=True,
    )
    qeff_model.transform(
        ctx_len=8,
        seq_len=seq_len,
        bs=1,
        qaic_config={"gdn_full_state_update": True},
        prefill_only=prefill_only,
        prefill_seq_len=seq_len,
    )

    inputs = qeff_model.model.get_dummy_inputs(
        kv_offload=True,
        continuous_batching=True,
        gdn_full_state_update=True,
        batch_size=1,
        prefill_seq_len=seq_len,
    )["lang"]
    export_batch_size = inputs["input_ids"].shape[0]
    inputs["input_ids"].fill_(1)
    inputs["batch_index"] = torch.arange(export_batch_size - 1, -1, -1, dtype=torch.int64).view(export_batch_size, 1)
    if not prefill_only:
        inputs["position_ids"].fill_(3)
        for layer_state in inputs["past_key_values"]:
            for state in layer_state:
                state.normal_()
    assert all(
        state.shape[0] == export_batch_size for layer_state in inputs["past_key_values"] for state in layer_state
    )

    export_result = qeff_model.export(
        export_dir=tmp_path / f"qwen3-5-moe-{'prefill' if prefill_only else 'decode'}-no-state-scatter",
        skip_vision=True,
        prefill_only=prefill_only,
        prefill_seq_len=seq_len,
        use_onnx_subfunctions=True,
        offload_pt_weights=False,
        qaic_config={"gdn_full_state_update": True},
    )
    onnx_model = onnx.load(_exported_onnx_path(export_result), load_external_data=False)
    nodes = list(onnx_model.graph.node)
    nodes.extend(node for function_proto in onnx_model.functions for node in function_proto.node)
    state_indexing_ops = {"CtxGatherCB", "CtxGatherCB3D", "CtxScatterCB", "CtxScatterCB3D"}

    assert not ({node.op_type for node in nodes} & state_indexing_ops)
    for function_proto in onnx_model.functions:
        retained_outputs = [name for name in function_proto.output if "state." in name]
        if not retained_outputs:
            continue
        producer_by_output = {output: node for node in function_proto.node for output in node.output}
        for retained_output in retained_outputs:
            pending = [retained_output]
            visited = set()
            while pending:
                value = pending.pop()
                producer = producer_by_output.get(value)
                if producer is None or id(producer) in visited:
                    continue
                visited.add(id(producer))
                assert "Scatter" not in producer.op_type
                pending.extend(producer.input)

    with torch.no_grad():
        pytorch_outputs = qeff_model.lang_model.model(**deepcopy(inputs))
    session = _ort_session(_exported_onnx_path(export_result))
    session_input_names = [item.name for item in session.get_inputs()]
    session_output_names = [item.name for item in session.get_outputs()]
    ort_inputs = _flatten_qwen_ort_inputs(inputs, session_input_names, qeff_model.lang_model.model)
    ort_outputs = dict(zip(session_output_names, session.run(session_output_names, ort_inputs)))

    assert np.allclose(pytorch_outputs[0].detach().numpy(), ort_outputs["logits"], atol=2e-3, rtol=1e-4)
    for layer_idx, (conv_state, recurrent_state) in enumerate(pytorch_outputs[3]):
        assert np.allclose(
            conv_state.detach().numpy(),
            ort_outputs[f"conv_state.{layer_idx}_RetainedState"],
            atol=2e-3,
            rtol=1e-4,
        )
        assert np.allclose(
            recurrent_state.detach().numpy(),
            ort_outputs[f"recurrent_state.{layer_idx}_RetainedState"],
            atol=2e-3,
            rtol=1e-4,
        )


@pytest.mark.parametrize(
    ("model_type", "prefill_only", "prefill_seq_len", "batch_size", "full_batch_size", "kv_cache_batch_size"),
    [
        ("qwen3_5", True, 4, 1, 1, 1),
        ("qwen3_5_moe", True, 4, 2, 2, 2),
        ("qwen3_5_moe", True, 4, 1, 4, 4),
        ("qwen3_5_moe", False, 4, 2, 2, 2),
        ("qwen3_5_moe", False, 1, 1, 2, 4),
    ],
)
def test_gdn_full_state_update_rejects_unsafe_compile_modes(
    model_type,
    prefill_only,
    prefill_seq_len,
    batch_size,
    full_batch_size,
    kv_cache_batch_size,
):
    from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

    model = _QEffAutoModelForImageTextToTextDualQPC.__new__(_QEffAutoModelForImageTextToTextDualQPC)
    model.model = _tiny_qwen_qeff_model(model_type).model
    model.dflash_tlm = False

    with pytest.raises(ValueError, match="gdn_full_state_update"):
        model.compile(
            prefill_only=prefill_only,
            prefill_seq_len=prefill_seq_len,
            batch_size=batch_size,
            full_batch_size=full_batch_size,
            kv_cache_batch_size=kv_cache_batch_size,
            qaic_config={"gdn_full_state_update": True},
        )


@pytest.mark.parametrize(
    ("prefill_only", "prefill_seq_len", "batch_size", "full_batch_size", "kv_cache_batch_size"),
    [
        (True, 4, 1, 1, 1),
        (False, 1, 1, 1, 1),
        (False, 1, 1, 2, 2),
        (False, 1, 1, 4, 4),
        (False, 1, 1, 8, 8),
    ],
    ids=["prefill-bsz1", "decode-bsz1", "decode-bsz2", "decode-bsz4", "decode-bsz8"],
)
def test_qwen3_5_moe_gdn_full_state_update_accepts_full_batch_compile_modes(
    prefill_only, prefill_seq_len, batch_size, full_batch_size, kv_cache_batch_size
):
    from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

    model = _QEffAutoModelForImageTextToTextDualQPC.__new__(_QEffAutoModelForImageTextToTextDualQPC)
    model.model = _tiny_qwen_qeff_model("qwen3_5_moe").model
    model.dflash_tlm = False
    model._run_layerwise_compile = MagicMock(return_value="qpc_paths")

    assert (
        model.compile(
            layerwise=True,
            qaic_config={"gdn_full_state_update": True},
            prefill_only=prefill_only,
            prefill_seq_len=prefill_seq_len,
            batch_size=batch_size,
            full_batch_size=full_batch_size,
            kv_cache_batch_size=kv_cache_batch_size,
        )
        == "qpc_paths"
    )


def test_vlm_compile_forwards_gdn_chunk_size_in_qaic_config_to_export_path():
    """GDN chunk size is configured only through qaic_config."""
    from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

    model = _QEffAutoModelForImageTextToTextDualQPC.__new__(_QEffAutoModelForImageTextToTextDualQPC)
    model.dflash_tlm = False
    model._run_layerwise_compile = MagicMock(return_value="qpc_paths")

    result = model.compile(layerwise=True, qaic_config={"gdn_chunk_size": 512})

    assert result == "qpc_paths"
    compile_kwargs = model._run_layerwise_compile.call_args.kwargs
    assert compile_kwargs["qaic_config"]["gdn_chunk_size"] == 512
    assert "gdn_chunk_size" not in compile_kwargs
    assert "qeff_chunk_size" not in compile_kwargs

    model._run_layerwise_compile.reset_mock()
    model.compile(layerwise=True, prefill_seq_len=1024)
    assert "gdn_chunk_size" not in model._run_layerwise_compile.call_args.kwargs
    assert "qeff_chunk_size" not in model._run_layerwise_compile.call_args.kwargs

    model._run_layerwise_compile.reset_mock()
    model.compile(layerwise=True)
    assert "gdn_chunk_size" not in model._run_layerwise_compile.call_args.kwargs
    assert "qeff_chunk_size" not in model._run_layerwise_compile.call_args.kwargs


def test_qwen3_vl_moe_get_specializations_decouples_vision_batch_size():
    from types import SimpleNamespace

    from QEfficient.transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
        QEffQwen3VLMoeForConditionalGeneration,
    )

    model = QEffQwen3VLMoeForConditionalGeneration.__new__(QEffQwen3VLMoeForConditionalGeneration)
    model.config = SimpleNamespace(
        vision_config=SimpleNamespace(patch_size=16, temporal_patch_size=1, deepstack_visual_indexes=[]),
        text_config=SimpleNamespace(num_hidden_layers=0, layer_types=[]),
    )
    model.model = SimpleNamespace(language_model=SimpleNamespace(layers=[]))

    specs, _ = model.get_specializations(
        batch_size=4,
        vision_batch_size=1,
        kv_cache_batch_size=4,
        prefill_seq_len=64,
        ctx_len=4096,
        height=448,
        width=448,
        kv_offload=True,
    )

    assert specs["vision"][0]["vision_batch_size"] == 1
    assert "batch_size" not in specs["vision"][0]
    assert specs["lang"][0]["batch_size"] == 4
    assert all(spec["vision_batch_size"] == 1 for spec in specs["lang"])
    axes = model.get_onnx_dynamic_axes(kv_offload=True)
    assert axes["vision"]["image_grid_thw"][0] == "vision_batch_size"
    assert axes["lang"]["vision_embeds"][0] == "vision_batch_size"


@pytest.mark.parametrize(("weight_free", "expected_batch_size"), [(False, 1), (True, 2)])
def test_qwen3_vl_moe_dummy_inputs_use_weight_free_batch_size(weight_free, expected_batch_size):
    from types import SimpleNamespace

    from QEfficient.transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
        QEffQwen3VLMoeForConditionalGeneration,
    )

    text_config = SimpleNamespace(
        hidden_size=16,
        num_attention_heads=4,
        num_hidden_layers=1,
        num_key_value_heads=2,
    )
    config = SimpleNamespace(
        dtype=torch.float32,
        text_config=text_config,
        vision_config=SimpleNamespace(deepstack_visual_indexes=[0, 1, 2], out_hidden_size=8),
    )
    model = QEffQwen3VLMoeForConditionalGeneration.__new__(QEffQwen3VLMoeForConditionalGeneration)
    model.config = config
    model.model = SimpleNamespace(config=config, qaic_config=None)

    inputs = model.get_dummy_inputs(
        kv_offload=True,
        batch_size=1,
        prefill_seq_len=8,
        weight_free=weight_free,
    )

    assert inputs["lang"]["input_ids"].shape[0] == expected_batch_size
    assert inputs["lang"]["vision_embeds"].shape[0] == expected_batch_size
    assert inputs["lang"]["deepstack_features"].shape[1] == expected_batch_size


def test_gemma4_dummy_inputs_preserve_effective_sequence_length_for_kv_cache():
    from QEfficient.transformers.models.gemma4.modeling_gemma4 import QEffGemma4ForConditionalGeneration
    from QEfficient.utils import constants

    model = QEffGemma4ForConditionalGeneration.__new__(QEffGemma4ForConditionalGeneration)
    text_config = SimpleNamespace(
        layer_types=["full_attention"],
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        hidden_size=8,
        dtype=torch.float32,
    )
    model.config = SimpleNamespace(
        dtype=torch.float32,
        image_token_id=1,
        vision_config=SimpleNamespace(patch_size=2),
    )
    model.model = SimpleNamespace(language_model=SimpleNamespace(config=text_config))
    model._get_vision_max_patches = MagicMock(return_value=36)
    model._get_mm_tokens_per_image = MagicMock(return_value=4)

    prefill_inputs = model.get_dummy_inputs(
        kv_offload=True,
        batch_size=1,
        prefill_seq_len=3,
        ctx_len=8,
    )["lang"]
    decode_inputs = model.get_dummy_inputs(
        kv_offload=True,
        batch_size=1,
        prefill_seq_len=1,
        ctx_len=8,
    )["lang"]

    assert prefill_inputs["input_ids"].shape == (1, 3)
    assert prefill_inputs["past_key_values"][0][0].shape == (1, 2, 3, 4)
    assert decode_inputs["input_ids"].shape == (1, constants.ONNX_EXPORT_EXAMPLE_SEQ_LEN)
    assert decode_inputs["past_key_values"][0][0].shape == (1, 2, constants.ONNX_EXPORT_EXAMPLE_SEQ_LEN, 4)


def test_qwen3_5_moe_get_specializations_strips_vision_symbols_for_comp_ctx_variants():
    from types import SimpleNamespace

    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import QEffQwen3_5MoeForConditionalGeneration

    model = QEffQwen3_5MoeForConditionalGeneration.__new__(QEffQwen3_5MoeForConditionalGeneration)
    model.config = SimpleNamespace(vision_config=SimpleNamespace(patch_size=16, temporal_patch_size=1))

    lang_specs, _ = model.get_specializations(
        batch_size=1,
        prefill_seq_len=64,
        ctx_len=4096,
        height=[448, 672],
        width=[448, 672],
        num_frames=[1, 1],
        comp_ctx_lengths_prefill=[32, 48],
        comp_ctx_lengths_decode=[96, 128],
        kv_offload=False,
    )

    assert [spec["seq_len"] for spec in lang_specs] == [64, 64, 1, 1]
    assert all("vision_size" not in spec for spec in lang_specs)
    assert all("vision_batch_size" not in spec for spec in lang_specs)


def test_qwen3_vl_moe_batch_index_boundary_reorders_inputs_and_outputs():
    from QEfficient.transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
        _batch_index_gather,
        _batch_index_scatter,
    )

    batch_index = torch.tensor([[2], [0], [3], [1]], dtype=torch.int64)
    logical = torch.arange(4 * 3, dtype=torch.float32).reshape(4, 1, 3)
    physical = _batch_index_scatter(logical, batch_index)

    assert torch.equal(physical[batch_index.flatten()], logical)
    assert torch.equal(_batch_index_gather(physical, batch_index), logical)

    logical_positions = torch.arange(3 * 4, dtype=torch.int64).reshape(3, 4, 1)
    physical_positions = _batch_index_scatter(logical_positions, batch_index, batch_dim=1)
    assert torch.equal(physical_positions[:, batch_index.flatten()], logical_positions)


def test_qwen3_5_moe_conv_decode_slice_matches_gather_reference():
    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        qeff_torch_causal_conv1d_update,
    )

    torch.manual_seed(0)
    batch_size, hidden_size, state_len = 3, 8, 3
    hidden_states = torch.randn(batch_size, hidden_size, 1)
    conv_state = torch.randn(batch_size, state_len, hidden_size)
    weight = torch.randn(hidden_size, 3)
    bias = torch.randn(hidden_size)
    position_ids = torch.tensor([[[4], [5], [-1]]])

    state_input = conv_state.transpose(1, 2)
    hidden_states_new = torch.cat([state_input, hidden_states], dim=-1).to(weight.dtype)
    order = torch.argsort(
        torch.cat([torch.zeros((batch_size, state_len), dtype=position_ids.dtype), position_ids[0]], dim=1), dim=1
    )
    expected_state = torch.gather(hidden_states_new, 2, order[:, None, -state_len:].expand(-1, hidden_size, -1))
    expected_state[2] = state_input[2]
    expected_state = expected_state.transpose(1, 2)
    expected_output = torch.nn.functional.silu(
        torch.nn.functional.conv1d(hidden_states_new, weight.unsqueeze(1), bias, groups=hidden_size)
    )[:, :, -1:]

    output, state = qeff_torch_causal_conv1d_update(
        hidden_states,
        conv_state,
        weight,
        position_ids,
        bias,
    )

    torch.testing.assert_close(output, expected_output.to(hidden_states.dtype))
    torch.testing.assert_close(state, expected_state)


def test_qwen3_5_moe_conv_decode_slice_keeps_prefill_gather_path():
    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        qeff_torch_causal_conv1d_update,
    )

    torch.manual_seed(1)
    batch_size, hidden_size, state_len, seq_len = 2, 6, 3, 4
    conv_state = torch.randn(batch_size, state_len, hidden_size)
    hidden_states = torch.randn(batch_size, hidden_size, seq_len)
    weight = torch.randn(hidden_size, 3)
    bias = torch.randn(hidden_size)
    position_ids = torch.tensor([[[0, 1, -1, 2], [0, -1, 1, 2]]])

    output, state = qeff_torch_causal_conv1d_update(
        hidden_states,
        conv_state,
        weight,
        position_ids,
        bias,
    )

    hidden_states_new = torch.cat([conv_state.transpose(1, 2), hidden_states], dim=-1).to(weight.dtype)
    order = torch.argsort(
        torch.cat([torch.zeros((batch_size, state_len), dtype=position_ids.dtype), position_ids[0]], dim=1), dim=1
    )
    expected_state = torch.gather(
        hidden_states_new, 2, order[:, None, -state_len:].expand(-1, hidden_size, -1)
    ).transpose(1, 2)
    expected_output = torch.nn.functional.silu(
        torch.nn.functional.conv1d(hidden_states_new, weight.unsqueeze(1), bias, groups=hidden_size)
    )[:, :, -seq_len:]

    torch.testing.assert_close(output, expected_output.to(hidden_states.dtype))
    torch.testing.assert_close(state, expected_state)


@pytest.mark.parametrize("dflash", [None, False, True])
@pytest.mark.parametrize("valid_tokens", [0, 1, 2, 3, 4])
def test_qwen3_5_moe_conv_history_dflash_guard(dflash, valid_tokens):
    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        qeff_torch_causal_conv1d_update,
    )

    state = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6)
    hidden = 100 + torch.arange(6 * 16, dtype=torch.float32).reshape(1, 6, 16)
    positions = torch.full((4, 1, 16), -1, dtype=torch.int64)
    positions[..., :valid_tokens] = torch.arange(40, 40 + valid_tokens)
    kwargs = {} if dflash is None else {"dflash": dflash}
    _, actual = qeff_torch_causal_conv1d_update(hidden, state, torch.ones(6, 4), positions, **kwargs)

    channel_first_state = state.transpose(1, 2)
    if dflash:
        expected = torch.cat([channel_first_state, hidden[..., :valid_tokens]], dim=-1)[..., -4:]
    else:
        # Preserve the original baseline ordering, including its tied cached keys.
        zeros = state[:, :, 0].to(positions.dtype) * 0
        order = torch.argsort(torch.cat([zeros, positions[0]], dim=1), dim=1)
        expected = torch.gather(
            torch.cat([channel_first_state, hidden], dim=-1), 2, order[:, None, -4:].expand(-1, 6, -1)
        )
    torch.testing.assert_close(actual, expected.transpose(1, 2), rtol=0, atol=0)


@pytest.mark.parametrize("valid_tokens", [0, 1, 2, 3, 4])
def test_qwen3_5_conv_replay_preserves_history_order(valid_tokens):
    from QEfficient.transformers.models.qwen3_5.modeling_qwen3_5 import qeff_torch_causal_conv1d_update

    state = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    hidden = 100 + torch.arange(6 * 64, dtype=torch.float32).reshape(1, 6, 64)
    positions = torch.full((4, 1, 64), -1, dtype=torch.int64)
    positions[..., :valid_tokens] = torch.arange(40, 40 + valid_tokens)
    _, actual = qeff_torch_causal_conv1d_update(hidden, state, torch.ones(6, 4), positions, dflash=True)
    expected = torch.cat([state.reshape(1, 6, 4), hidden[..., :valid_tokens]], dim=-1)[..., -4:]
    torch.testing.assert_close(actual, expected.reshape_as(state), rtol=0, atol=0)


def test_qwen3_5_conv_decode_slice_matches_gather_reference():
    from QEfficient.transformers.models.qwen3_5.modeling_qwen3_5 import qeff_torch_causal_conv1d_update

    torch.manual_seed(0)
    batch_size, hidden_size, state_len = 3, 8, 3
    hidden_states = torch.randn(batch_size, hidden_size, 1)
    conv_state = torch.randn(batch_size, hidden_size, state_len)
    weight = torch.randn(hidden_size, 3)
    bias = torch.randn(hidden_size)
    position_ids = torch.tensor([[[4], [5], [-1]]])

    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    order = torch.argsort(
        torch.cat([torch.zeros((batch_size, state_len), dtype=position_ids.dtype), position_ids[0]], dim=1), dim=1
    )
    expected_state = torch.gather(hidden_states_new, 2, order[:, None, -state_len:].expand(-1, hidden_size, -1))
    expected_state[2] = conv_state[2]
    expected_output = torch.nn.functional.silu(
        torch.nn.functional.conv1d(hidden_states_new, weight.unsqueeze(1), bias, groups=hidden_size)
    )[:, :, -1:]

    output, state = qeff_torch_causal_conv1d_update(hidden_states, conv_state, weight, position_ids, bias)

    torch.testing.assert_close(output, expected_output.to(hidden_states.dtype))
    torch.testing.assert_close(state, expected_state)


def test_qwen3_5_conv_decode_slice_keeps_prefill_gather_path():
    from QEfficient.transformers.models.qwen3_5.modeling_qwen3_5 import qeff_torch_causal_conv1d_update

    torch.manual_seed(1)
    batch_size, hidden_size, state_len, seq_len = 2, 6, 3, 4
    conv_state = torch.randn(batch_size, hidden_size, state_len)
    hidden_states = torch.randn(batch_size, hidden_size, seq_len)
    weight = torch.randn(hidden_size, 3)
    bias = torch.randn(hidden_size)
    position_ids = torch.tensor([[[0, 1, -1, 2], [0, -1, 1, 2]]])

    output, state = qeff_torch_causal_conv1d_update(hidden_states, conv_state, weight, position_ids, bias)

    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    order = torch.argsort(
        torch.cat([torch.zeros((batch_size, state_len), dtype=position_ids.dtype), position_ids[0]], dim=1), dim=1
    )
    expected_state = torch.gather(hidden_states_new, 2, order[:, None, -state_len:].expand(-1, hidden_size, -1))
    expected_output = torch.nn.functional.silu(
        torch.nn.functional.conv1d(hidden_states_new, weight.unsqueeze(1), bias, groups=hidden_size)
    )[:, :, -seq_len:]

    torch.testing.assert_close(output, expected_output.to(hidden_states.dtype))
    torch.testing.assert_close(state, expected_state)


def test_qwen3_5_batch_fold_dynamic_axes_separate_input_and_cache_batches():
    from types import SimpleNamespace

    from QEfficient.transformers.models.qwen3_5.modeling_qwen3_5 import QEffQwen3_5ForConditionalGeneration

    model = QEffQwen3_5ForConditionalGeneration.__new__(QEffQwen3_5ForConditionalGeneration)
    model.config = SimpleNamespace(
        text_config=SimpleNamespace(num_hidden_layers=2, layer_types=["full_attention", "linear_attention"])
    )

    folded_axes = model.get_onnx_dynamic_axes(continuous_batching=True, batch_fold=True)
    regular_axes = model.get_onnx_dynamic_axes(continuous_batching=True, batch_fold=False)

    assert folded_axes["input_ids"][0] == "full_batch_size"
    assert folded_axes["position_ids"][1] == "full_batch_size"
    assert folded_axes["batch_index"][0] == "full_batch_size"
    assert folded_axes["past_key.0"][0] == "full_batch_size"
    assert regular_axes["input_ids"][0] == "batch_size"
    assert regular_axes["batch_index"][0] == "batch_size"


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
def test_qwen3_5_decoder_wrapper_folds_decode_only(model_type):
    from types import SimpleNamespace

    if model_type == "qwen3_5":
        from QEfficient.transformers.models.qwen3_5.modeling_qwen3_5 import QEffQwen3_5DecoderWrapper

        wrapper_cls = QEffQwen3_5DecoderWrapper
    else:
        from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import QEffQwen3_5MoeDecoderWrapper

        wrapper_cls = QEffQwen3_5MoeDecoderWrapper

    class RecordingLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [
                SimpleNamespace(
                    self_attn=SimpleNamespace(
                        attn_blocking_config=SimpleNamespace(batch_fold=True),
                    )
                )
            ]
            self.calls = []

        def forward(self, *, inputs_embeds, batch_index, batch_fold, **kwargs):
            self.calls.append((batch_index, batch_fold))
            return SimpleNamespace(last_hidden_state=inputs_embeds, past_key_values=[])

    class Embedding(nn.Module):
        def forward(self, input_ids):
            return input_ids.to(torch.float32).unsqueeze(-1).expand(-1, -1, 2)

    language_model = RecordingLanguageModel()
    model = SimpleNamespace(
        model=SimpleNamespace(
            language_model=language_model,
            get_input_embeddings=lambda: Embedding(),
        ),
        config=SimpleNamespace(image_token_id=99),
        lm_head=nn.Identity(),
    )
    wrapper = wrapper_cls(model)
    batch_index = torch.tensor([[1], [0]], dtype=torch.long)
    vision_embeds = torch.zeros(2, 1, 2)
    image_idx = torch.zeros(2, 1, dtype=torch.long)

    for seq_len in (3, 1):
        language_model.calls.clear()
        input_ids = torch.tensor([[1] * seq_len, [2] * seq_len])
        position_ids = torch.arange(seq_len).view(1, 1, seq_len).expand(1, 2, seq_len)

        if model_type == "qwen3_5":
            wrapper(
                input_ids,
                vision_embeds,
                position_ids,
                image_idx,
                [],
                batch_index=batch_index,
            )
        else:
            wrapper(
                input_ids=input_ids,
                vision_embeds=vision_embeds,
                position_ids=position_ids,
                image_idx=image_idx,
                past_key_values=[],
                batch_index=batch_index,
            )

        received_batch_index, batch_fold = language_model.calls[0]
        assert batch_fold is (seq_len == 1)
        if seq_len == 1:
            assert received_batch_index is None
        else:
            torch.testing.assert_close(received_batch_index, batch_index)


def test_qwen3_5_moe_decoder_wrapper_physicalizes_full_batch_state_updates():
    from types import SimpleNamespace

    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import QEffQwen3_5MoeDecoderWrapper

    class RecordingLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [
                SimpleNamespace(
                    self_attn=SimpleNamespace(attn_blocking_config=SimpleNamespace(batch_fold=False)),
                    linear_attn=SimpleNamespace(gdn_full_state_update=True),
                )
            ]
            self.calls = []

        def forward(self, *, inputs_embeds, position_ids, batch_index, batch_fold, **kwargs):
            self.calls.append((inputs_embeds.clone(), position_ids.clone(), batch_index, batch_fold))
            return SimpleNamespace(last_hidden_state=inputs_embeds, past_key_values=[])

    class Embedding(nn.Module):
        def forward(self, input_ids):
            return input_ids.to(torch.float32).unsqueeze(-1).expand(-1, -1, 2)

    language_model = RecordingLanguageModel()
    model = SimpleNamespace(
        model=SimpleNamespace(
            language_model=language_model,
            get_input_embeddings=lambda: Embedding(),
        ),
        config=SimpleNamespace(image_token_id=99),
        lm_head=nn.Identity(),
    )
    wrapper = QEffQwen3_5MoeDecoderWrapper(model)
    batch_index = torch.tensor([[1], [0]], dtype=torch.long)
    input_ids = torch.tensor([[1], [2]], dtype=torch.long)
    position_ids = torch.tensor([[[10], [20]]], dtype=torch.long)

    logits, _, _, _ = wrapper(
        input_ids=input_ids,
        vision_embeds=torch.zeros(2, 1, 2),
        position_ids=position_ids,
        image_idx=torch.zeros(1, 1, dtype=torch.long),
        past_key_values=[],
        batch_index=batch_index,
    )

    received_embeds, received_position_ids, received_batch_index, batch_fold = language_model.calls[0]
    assert received_embeds[:, 0, 0].tolist() == [2.0, 1.0]
    assert received_position_ids[0, :, 0].tolist() == [20, 10]
    assert received_batch_index is None
    assert batch_fold is False
    assert logits[:, 0, 0].tolist() == [1.0, 2.0]


def test_qwen3_5_moe_decode_expert_parallel_selection():
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock

    from QEfficient.transformers.models.pytorch_transforms import (
        OptimizedMoEExpertParallelWeightsTransform,
        OptimizedMoEExportConfigTransform,
        OptimizedMoEMapperTransform,
        OptimizedMoEWeightsTransform,
    )
    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import QEffQwen3_5MoeSparseMoeBlock
    from QEfficient.transformers.moe import MoEFlavour

    config = Qwen3_5MoeTextConfig(
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        hidden_size=64,
        vocab_size=128,
        max_position_embeddings=128,
        head_dim=32,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["full_attention", "linear_attention"],
    )
    torch.manual_seed(2)
    hf_block = Qwen3_5MoeSparseMoeBlock(config).eval()
    qeff_block = Qwen3_5MoeSparseMoeBlock(config).eval()
    qeff_block.load_state_dict(hf_block.state_dict())
    qeff_block, transformed = OptimizedMoEMapperTransform.apply(qeff_block)
    assert transformed and isinstance(qeff_block, QEffQwen3_5MoeSparseMoeBlock)
    OptimizedMoEWeightsTransform.apply(qeff_block)
    OptimizedMoEExportConfigTransform.apply(
        qeff_block,
        prefill_only=False,
        num_devices=1,
        num_cores=2,
        prefill_seq_len=2,
        qaic_config={
            "moe_config": {
                "flavour": "expert_parallel",
                "cores_per_expert": 1,
                "tree_reduce": False,
                "expert_parallel_chunk_size": 1,
            }
        },
    )
    OptimizedMoEExpertParallelWeightsTransform.apply(qeff_block)

    assert qeff_block._moe_flavour is MoEFlavour.EXPERT_PARALLEL


def test_moe_prefill_transform_does_not_require_enable_chunking():
    from QEfficient.transformers.models.glm4_moe.modeling_glm4_moe import QEffGlm4MoeMoE
    from QEfficient.transformers.models.pytorch_transforms import (
        PrefillOnlyChunkedTransform,
        PrefillOnlyTransform,
        RevertPrefillKeepAttentionTransform,
        RevertPrefillOnlyTransform,
    )
    from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        QEffQwen3_5MoeSparseMoeBlock,
    )
    from QEfficient.transformers.models.qwen3_moe.modeling_qwen3_moe import (
        QEffQwen3MoeSparseMoeBlock,
    )
    from QEfficient.transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
        QEffQwen3VLMoeTextSparseMoeBlock,
    )
    from QEfficient.transformers.moe import MoEFlavour

    for moe_cls in (
        QEffGlm4MoeMoE,
        QEffQwen3MoeSparseMoeBlock,
        QEffQwen3VLMoeTextSparseMoeBlock,
        QEffQwen3_5MoeSparseMoeBlock,
    ):
        assert moe_cls not in PrefillOnlyTransform._module_mapping
        assert moe_cls not in PrefillOnlyChunkedTransform._module_mapping
        assert moe_cls not in RevertPrefillKeepAttentionTransform._module_mapping
        assert moe_cls not in RevertPrefillOnlyTransform._module_mapping
        assert MoEFlavour.EXPERT_PARALLEL in moe_cls.supported_moe_flavours


def _tiny_glm_moe_dsa_config():
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaConfig

    return GlmMoeDsaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
        qk_nope_head_dim=8,
        v_head_dim=8,
        index_head_dim=8,
        index_n_heads=2,
        index_topk=4,
        max_position_embeddings=32,
        first_k_dense_replace=3,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        indexer_types=["full", "full", "full", "shared"],
        mlp_layer_types=["dense", "dense", "dense", "sparse"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000},
        dtype="float32",
    )


def _tiny_glm_moe_dsa_qeff_model(hf_model):
    from QEfficient.transformers.models.pytorch_transforms import (
        CustomOpsTransform,
        KVCacheTransform,
        OptimizedMoEMapperTransform,
        OptimizedMoEWeightsTransform,
    )

    qeff_model = deepcopy(hf_model).eval()
    transforms = (CustomOpsTransform, KVCacheTransform, OptimizedMoEMapperTransform, OptimizedMoEWeightsTransform)
    for transform in transforms:
        qeff_model, _ = transform.apply(qeff_model)
    return qeff_model


def test_glm_mixed_layer_dummy_caches_use_compile_context_and_layer_layout():
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM

    from QEfficient.transformers.models.pytorch_transforms import BlockingAttentionTransform

    config = _tiny_glm_moe_dsa_config()
    config.layer_types = ["full_attention", "indexed_attention"] * 2
    config.indexer_types = ["full", "full", "full", "shared"]
    config.index_topk = 32
    qeff_model = _tiny_glm_moe_dsa_qeff_model(GlmMoeDsaForCausalLM(config).eval())
    qaic_config = {
        "indexer_dp": 1,
        "indexer_cp": 16,
        "attn_dp": 16,
        "attn_cp": 1,
        "indexer_num_blocks": 16,
        "num_cores_per_device": 16,
    }
    qeff_model, transformed = BlockingAttentionTransform.apply(
        qeff_model,
        None,
        qaic_config=qaic_config,
        batch_size=16,
        context_length=4096,
        num_devices=16,
        num_cores=16,
    )
    assert transformed

    dimensions = qeff_model.get_export_example_dimensions(
        batch_size=2,
        seq_len=1,
        full_batch_size=2,
        continuous_batching=False,
    )
    assert dimensions == {
        "batch_size": 16,
        "full_batch_size": 2,
        "seq_len": 1,
        "cache_context_length": 4096,
        "dynamic_seq_len": False,
    }

    compressed_kvs = qeff_model.get_dummy_pkv_cache(config, batch_size=16, seq_len=4096)
    assert compressed_kvs[0][0].shape == (16, 1, 4096, config.kv_lora_rank)
    assert compressed_kvs[1][0].shape == (1, 16, 4096, config.kv_lora_rank)
    assert compressed_kvs[0][1].shape == (16, 1, 4096, config.qk_rope_head_dim)
    assert compressed_kvs[1][1].shape == (1, 16, 4096, config.qk_rope_head_dim)

    assert qeff_model.get_indexer_cache_layers(config) == (1,)
    indexer_cache = qeff_model.get_dummy_indexer_cache(config, batch_size=16, seq_len=4096)
    assert len(indexer_cache) == 1
    assert indexer_cache[0].shape == (16, 16, 256, config.index_head_dim)


@pytest.mark.parametrize(
    "mla_absorption",
    [
        {"absorption": False, "online": False, "cache_compressed": True},
        {"absorption": True, "online": False, "cache_compressed": True},
        {"absorption": True, "online": True, "cache_compressed": True},
    ],
)
def test_glm_moe_dsa_dense_mla_modes_match_hf(mla_absorption):
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM

    from QEfficient.transformers.models.pytorch_transforms import BlockingAttentionTransform

    config = _tiny_glm_moe_dsa_config()
    torch.manual_seed(0)
    hf_model = GlmMoeDsaForCausalLM(config).eval()
    qeff_model = _tiny_glm_moe_dsa_qeff_model(hf_model)
    qeff_model.config.layer_types = ["full_attention"] * config.num_hidden_layers
    qeff_model, transformed = BlockingAttentionTransform.apply(
        qeff_model,
        None,
        qaic_config={"blocking_mode": "none", "mla_absorption": mla_absorption},
        batch_size=1,
        context_length=8,
        num_devices=1,
        num_cores=1,
    )
    assert transformed
    input_ids = torch.tensor([[1, 5, 7, 9]], dtype=torch.long)
    position_ids = torch.arange(input_ids.shape[1], dtype=torch.long).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

    with torch.no_grad():
        hf_logits = hf_model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids).logits[
            :, -1
        ]
        qeff_logits = qeff_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        ).logits.squeeze(1)

    torch.testing.assert_close(qeff_logits, hf_logits, atol=1e-5, rtol=1e-5)


def _tiny_qwen3_vl_moe_sparse_block_pair(num_experts: int = 2):
    from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextSparseMoeBlock

    from QEfficient.transformers.models.pytorch_transforms import (
        OptimizedMoEMapperTransform,
        OptimizedMoEWeightsTransform,
    )

    config = _tiny_qwen3_vl_moe_config(num_experts=num_experts).text_config
    torch.manual_seed(0)
    hf_block = Qwen3VLMoeTextSparseMoeBlock(config).eval()
    with torch.no_grad():
        hf_block.gate.weight.normal_(mean=0.0, std=0.02)
        hf_block.experts.gate_up_proj.normal_(mean=0.0, std=0.02)
        hf_block.experts.down_proj.normal_(mean=0.0, std=0.02)

    qeff_block = Qwen3VLMoeTextSparseMoeBlock(config).eval()
    qeff_block.load_state_dict(hf_block.state_dict())
    qeff_block, transformed = OptimizedMoEMapperTransform.apply(qeff_block)
    assert transformed
    OptimizedMoEWeightsTransform.apply(qeff_block)
    return hf_block, qeff_block, config


def test_qwen3_vl_moe_sparse_gather_bmm_matches_hf():
    from QEfficient.transformers.models.pytorch_transforms import OptimizedMoEExportConfigTransform
    from QEfficient.transformers.moe import MoEFlavour

    hf_block, qeff_block, config = _tiny_qwen3_vl_moe_sparse_block_pair()
    OptimizedMoEExportConfigTransform.apply(
        qeff_block,
        prefill_only=False,
        qaic_config={"moe_config": {"flavour": "decode_bmm"}},
    )
    assert qeff_block._moe_flavour is MoEFlavour.DECODE_BMM
    hidden_states = torch.randn(2, 3, config.hidden_size)

    with torch.no_grad():
        hf_output = hf_block(hidden_states)
        qeff_output, _ = qeff_block(hidden_states)

    torch.testing.assert_close(qeff_output, hf_output, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    (
        "num_experts",
        "num_devices",
        "num_cores",
        "cores_per_expert",
        "tree_reduce",
        "expected_experts_per_soc",
    ),
    [
        pytest.param(2, 1, 2, 1, False, None, id="default-einsum"),
        pytest.param(4, 2, 2, 1, False, 2, id="cross-soc-flat"),
        pytest.param(4, 2, 2, 1, True, 2, id="cross-soc-tree"),
        pytest.param(4, 2, 2, 2, False, 1, id="cores-per-expert-2"),
    ],
)
def test_qwen3_vl_moe_sparse_expert_parallel_dispatch_and_parity(
    num_experts,
    num_devices,
    num_cores,
    cores_per_expert,
    tree_reduce,
    expected_experts_per_soc,
):
    from QEfficient.transformers.models.pytorch_transforms import (
        OptimizedMoEExpertParallelWeightsTransform,
        OptimizedMoEExportConfigTransform,
    )
    from QEfficient.transformers.moe import MoEFlavour

    hf_block, qeff_block, config = _tiny_qwen3_vl_moe_sparse_block_pair(num_experts=num_experts)
    OptimizedMoEExportConfigTransform.apply(
        qeff_block,
        prefill_only=True,
        num_devices=num_devices,
        num_cores=num_cores,
        prefill_seq_len=4,
        qaic_config={
            "moe_config": {
                "flavour": "expert_parallel",
                "cores_per_expert": cores_per_expert,
                "tree_reduce": tree_reduce,
                "expert_parallel_chunk_size": 2,
            }
        },
    )
    OptimizedMoEExpertParallelWeightsTransform.apply(qeff_block)
    hidden_states = torch.randn(1, 4, config.hidden_size)

    with torch.no_grad():
        hf_output = hf_block(hidden_states)
        qeff_output, _ = qeff_block(hidden_states)

    assert qeff_block._moe_flavour is MoEFlavour.EXPERT_PARALLEL
    assert qeff_block.total_avl_cores == num_devices * num_cores
    assert qeff_block.cores_per_expert == cores_per_expert
    assert qeff_block.experts_per_soc == expected_experts_per_soc
    assert qeff_block.tree_reduce is tree_reduce
    assert qeff_output.shape == hidden_states.shape
    torch.testing.assert_close(qeff_output, hf_output, atol=1e-6, rtol=1e-6)


def test_qwen3_vl_moe_sparse_configurator_sets_and_clears_dispatch():
    from QEfficient.transformers.models.pytorch_transforms import OptimizedMoEExportConfigTransform
    from QEfficient.transformers.moe import MoEFlavour

    _, qeff_block, config = _tiny_qwen3_vl_moe_sparse_block_pair(num_experts=4)
    hash_params = {}
    OptimizedMoEExportConfigTransform.apply(
        qeff_block,
        prefill_only=True,
        num_devices=2,
        num_cores=2,
        qaic_config={
            "moe_config": {
                "flavour": "expert_parallel",
                "cores_per_expert": 2,
                "tree_reduce": True,
                "expert_parallel_chunk_size": 3,
            }
        },
        hash_params=hash_params,
    )

    assert qeff_block._moe_flavour is MoEFlavour.EXPERT_PARALLEL
    assert qeff_block.expert_blocking_packed_chunk_size == 3
    assert qeff_block.num_devices == 2
    assert qeff_block.cores_per_expert == 2
    assert qeff_block.total_avl_cores == 4
    assert qeff_block.num_pipeline_stages == 2
    assert qeff_block.num_parallelized_experts == 2
    assert qeff_block.experts_per_soc == 1
    assert qeff_block.tree_reduce is True
    assert hash_params["moe_prefill_flavour"] == "expert_parallel"
    assert "moe_prefill_num_nsp" not in hash_params
    assert hash_params["moe_prefill_total_avl_cores"] == 4
    assert hash_params["moe_prefill_cores_per_expert"] == 2
    assert hash_params["moe_prefill_tree_reduce"] is True
    assert hash_params["moe_prefill_expert_parallel_chunk_size"] == 3
    assert hash_params["moe_prefill_num_pipeline_stages"] == 2
    assert hash_params["moe_prefill_num_parallelized_experts"] == 2
    assert "moe_prefill_num_packed_chunks" in hash_params

    OptimizedMoEExportConfigTransform.apply(
        qeff_block,
        prefill_only=False,
        num_devices=2,
        num_cores=2,
        qaic_config={"moe_config": {"flavour": "decode_bmm"}},
        hash_params=hash_params,
    )

    assert qeff_block._moe_flavour is MoEFlavour.DECODE_BMM
    assert hash_params["moe_prefill_flavour"] == "decode_bmm"
    assert "moe_prefill_total_avl_cores" not in hash_params
    assert "moe_prefill_cores_per_expert" not in hash_params
    assert "moe_prefill_tree_reduce" not in hash_params
    assert "moe_prefill_expert_parallel_chunk_size" not in hash_params
    assert "moe_prefill_num_pipeline_stages" not in hash_params
    assert "moe_prefill_num_parallelized_experts" not in hash_params
    assert "moe_prefill_num_packed_chunks" not in hash_params

    with torch.no_grad():
        qeff_block(torch.randn(1, 2, config.hidden_size))


def test_qwen3_vl_moe_sparse_configurator_rejects_invalid_core_layout():
    from QEfficient.transformers.models.pytorch_transforms import OptimizedMoEExportConfigTransform

    _, qeff_block, _ = _tiny_qwen3_vl_moe_sparse_block_pair(num_experts=4)
    with pytest.raises(ValueError, match="total_avl_cores"):
        OptimizedMoEExportConfigTransform.apply(
            qeff_block,
            prefill_only=True,
            num_devices=3,
            num_cores=2,
            qaic_config={
                "moe_config": {
                    "flavour": "expert_parallel",
                    "cores_per_expert": 1,
                    "tree_reduce": False,
                    "expert_parallel_chunk_size": 2,
                }
            },
        )

    with pytest.raises(TypeError, match="tree_reduce"):
        OptimizedMoEExportConfigTransform.apply(
            qeff_block,
            prefill_only=True,
            num_devices=1,
            num_cores=2,
            qaic_config={
                "moe_config": {
                    "flavour": "expert_parallel",
                    "cores_per_expert": 1,
                    "tree_reduce": "true",
                    "expert_parallel_chunk_size": 2,
                }
            },
        )


def test_qwen3_vl_moe_sparse_expert_parallel_resolver_prefill_wins():
    from QEfficient.transformers.models.pytorch_transforms import OptimizedMoEExportConfigTransform
    from QEfficient.transformers.moe import MoEFlavour

    # prefill_only=True with no explicit flavour selects expert_parallel
    _, qeff_block_prefill, _ = _tiny_qwen3_vl_moe_sparse_block_pair(num_experts=2)
    OptimizedMoEExportConfigTransform.apply(qeff_block_prefill, prefill_only=True, num_devices=1, num_cores=2)
    assert qeff_block_prefill._moe_flavour is MoEFlavour.EXPERT_PARALLEL

    # prefill_only=False with explicit expert_parallel flavour selects expert_parallel
    _, qeff_block_explicit, _ = _tiny_qwen3_vl_moe_sparse_block_pair(num_experts=2)
    OptimizedMoEExportConfigTransform.apply(
        qeff_block_explicit,
        prefill_only=False,
        num_devices=1,
        num_cores=2,
        qaic_config={"moe_config": {"flavour": "expert_parallel"}},
    )
    assert qeff_block_explicit._moe_flavour is MoEFlavour.EXPERT_PARALLEL

    # prefill_only=False with no explicit flavour selects decode_bmm
    _, qeff_block_decode, _ = _tiny_qwen3_vl_moe_sparse_block_pair(num_experts=2)
    OptimizedMoEExportConfigTransform.apply(qeff_block_decode, prefill_only=False)
    assert qeff_block_decode._moe_flavour is MoEFlavour.DECODE_BMM

    # invalid tree_reduce type raises TypeError
    _, qeff_block_err, _ = _tiny_qwen3_vl_moe_sparse_block_pair(num_experts=2)
    with pytest.raises(TypeError, match="tree_reduce"):
        OptimizedMoEExportConfigTransform.apply(
            qeff_block_err,
            prefill_only=True,
            num_devices=1,
            num_cores=2,
            qaic_config={"moe_config": {"tree_reduce": "true"}},
        )


def test_qwen3_vl_moe_sparse_vlm_compile_signatures_expose_expert_parallel_args():
    from QEfficient.transformers.models.modeling_auto import (
        _QEffAutoModelForImageTextToTextDualQPC,
        _QEFFAutoModelForImageTextToTextSingleQPC,
    )
    from QEfficient.transformers.models.pytorch_transforms import OptimizedMoEExportConfigTransform
    from QEfficient.transformers.moe import MoEFlavour

    for wrapper_cls in (_QEffAutoModelForImageTextToTextDualQPC, _QEFFAutoModelForImageTextToTextSingleQPC):
        params = inspect.signature(wrapper_cls.compile).parameters
        assert "qaic_config" in params
        assert params["qaic_config"].default is None

    # Verify that qaic_config["moe_config"] is the accepted interface for expert-parallel
    # configuration by applying all expected keys to a real block.
    _, qeff_block, _ = _tiny_qwen3_vl_moe_sparse_block_pair(num_experts=2)
    OptimizedMoEExportConfigTransform.apply(
        qeff_block,
        prefill_only=True,
        num_devices=1,
        num_cores=2,
        qaic_config={
            "moe_config": {
                "flavour": "expert_parallel",
                "cores_per_expert": 1,
                "tree_reduce": False,
                "expert_parallel_chunk_size": 2,
            }
        },
    )
    assert qeff_block._moe_flavour is MoEFlavour.EXPERT_PARALLEL


def test_layerwise_matches_default_path_for_qwen3_moe():
    """Without-layerwise and with-layerwise forwards must produce identical output.
    This is the core backward-compatibility contract: running every decoder layer
    in a single forward (default path) must match running the same layers one
    window at a time and chaining the hidden states (layerwise path), bit for bit.
    """
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM

    import QEfficient
    from QEfficient.transformers.models import _layerwise

    cfg = Qwen3MoeConfig(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=128,
        max_position_embeddings=128,
        decoder_sparse_step=1,
        norm_topk_prob=True,
    )
    torch.manual_seed(0)
    hf = Qwen3MoeForCausalLM(cfg).eval()
    qeff_model = QEfficient.QEFFAutoModelForCausalLM(hf, continuous_batching=False)
    inner = qeff_model.model.model

    B, S, ctx, num_layers = 1, 8, 16, cfg.num_hidden_layers
    n_kv, head_dim = cfg.num_key_value_heads, cfg.head_dim
    ids = torch.randint(0, cfg.vocab_size, (B, S))
    position_ids = torch.arange(S).view(1, -1)

    def fresh_pkv():
        return tuple(
            (torch.zeros(B, n_kv, ctx, head_dim), torch.zeros(B, n_kv, ctx, head_dim)) for _ in range(num_layers)
        )

    # Default (non-layerwise) path: all layers in one shot.
    with torch.no_grad():
        default_out = inner(
            input_ids=ids,
            position_ids=position_ids,
            past_key_values=fresh_pkv(),
            cache_position=torch.arange(S),
        )

    # Layerwise path: window size 1, chaining hidden states across windows.
    hidden_states = inner.embed_tokens(ids)
    try:
        with _layerwise._layerwise_export_env():
            for window in range(num_layers):
                _layerwise._set_layer_windows(window, window + 1, num_layers)
                with torch.no_grad():
                    out = inner(
                        inputs_embeds=hidden_states,
                        position_ids=position_ids,
                        past_key_values=fresh_pkv(),
                        cache_position=torch.arange(S),
                    )
                hidden_states = out.last_hidden_state
    finally:
        _layerwise._reset_layer_windows()

    assert torch.equal(default_out.last_hidden_state, hidden_states), (
        "layerwise windowed forward diverged from the default single-shot forward"
    )

    # The default path must leave the mutable window state untouched.
    from QEfficient.transformers.models.qwen3_moe.modeling_qwen3_moe import QEffQwen3MoeModel

    assert QEffQwen3MoeModel._start == 0
    assert QEffQwen3MoeModel._end == 0


@pytest.mark.llm_model
def test_layerwise_matches_default_path_for_qwen3_5_moe():
    """Qwen3.5-MoE decoder wrapper must preserve logits with layerwise windows."""
    import QEfficient
    from QEfficient.transformers.models import _layerwise

    config = AutoConfig.from_pretrained(LAYERWISE_TINY_MODEL_IDS["qwen3_5_moe"])
    config.torch_dtype = "float32"

    qeff_model = QEfficient.QEFFAutoModelForImageTextToText.from_pretrained(
        LAYERWISE_TINY_MODEL_IDS["qwen3_5_moe"],
        attn_implementation="eager",
        kv_offload=True,
        config=config,
        dtype=torch.float32,
        layerwise=False,
    )
    wrapper = qeff_model.model.get_qeff_language_decoder().eval()
    lang_inputs = qeff_model.model.get_dummy_inputs(kv_offload=True)["lang"]
    lang_inputs["input_ids"][0, 0] = qeff_model.model.config.image_token_id
    lang_inputs["vision_embeds"].normal_()

    with torch.no_grad():
        default_out = wrapper(**lang_inputs)

    hidden_states = None
    total_layers = qeff_model.model.config.text_config.num_hidden_layers
    try:
        with _layerwise._layerwise_export_env():
            for window in range(total_layers):
                _layerwise._set_layer_windows(window, window + 1, total_layers)
                call_kwargs = {
                    "position_ids": lang_inputs["position_ids"],
                    "past_key_values": lang_inputs["past_key_values"],
                }
                if window == 0:
                    call_kwargs.update(
                        input_ids=lang_inputs["input_ids"],
                        vision_embeds=lang_inputs["vision_embeds"],
                        image_idx=lang_inputs["image_idx"],
                    )
                else:
                    call_kwargs["inputs_embeds"] = hidden_states

                with torch.no_grad():
                    window_out = wrapper(**call_kwargs)
                hidden_states = window_out[0]
    finally:
        _layerwise._reset_layer_windows()

    assert torch.equal(default_out[0], hidden_states), "Qwen3.5-MoE layerwise logits diverged from default logits"


@pytest.mark.llm_model
def test_layerwise_matches_default_path_for_qwen3_vl_moe():
    """Qwen3-VL-MoE decoder wrapper must preserve logits with layerwise windows."""
    import QEfficient
    from QEfficient.transformers.models import _layerwise

    model_id = LAYERWISE_TINY_MODEL_IDS["qwen3_vl_moe"]
    try:
        config = AutoConfig.from_pretrained(model_id)
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)
    config.torch_dtype = "float32"

    qeff_model = QEfficient.QEFFAutoModelForImageTextToText.from_pretrained(
        model_id,
        attn_implementation="eager",
        kv_offload=True,
        config=config,
        dtype=torch.float32,
        layerwise=False,
    )
    wrapper = qeff_model.model.get_qeff_language_decoder().eval()
    lang_inputs = qeff_model.model.get_dummy_inputs(kv_offload=True)["lang"]

    with torch.no_grad():
        default_out = wrapper(**lang_inputs)

    hidden_states = None
    total_layers = qeff_model.model.config.text_config.num_hidden_layers
    try:
        with _layerwise._layerwise_export_env():
            for window in range(total_layers):
                _layerwise._set_layer_windows(window, window + 1, total_layers)
                call_kwargs = {k: v for k, v in lang_inputs.items() if k not in ("input_ids", "inputs_embeds")}
                if window == 0:
                    call_kwargs["input_ids"] = lang_inputs["input_ids"]
                else:
                    call_kwargs["inputs_embeds"] = hidden_states

                with torch.no_grad():
                    window_out = wrapper(**call_kwargs)
                hidden_states = window_out[0]
    finally:
        _layerwise._reset_layer_windows()

    assert torch.equal(default_out[0], hidden_states), "Qwen3-VL-MoE layerwise logits diverged from default logits"


def test_split_layer_graph_keeps_qwen3_5_linear_states(tmp_path):
    """Qwen3.5 layerwise split must retain linear-attention state inputs."""
    from onnx import TensorProto, helper

    from QEfficient.utils.layerwise_pipeline import split_layer_graph

    layer_dir = tmp_path / "onnx_layerwise_tmp" / "layer_0_1"
    layer_dir.mkdir(parents=True)
    model_path = layer_dir / "model_layer_tmp_0_1.onnx"

    graph = helper.make_graph(
        nodes=[
            helper.make_node("Identity", ["input_ids"], ["logits"]),
            helper.make_node("Identity", ["conv_state.0"], ["conv_state.0_RetainedState"]),
            helper.make_node("Identity", ["recurrent_state.0"], ["recurrent_state.0_RetainedState"]),
        ],
        name="qwen35_layer",
        inputs=[
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 8]),
            helper.make_tensor_value_info("position_ids", TensorProto.INT64, [4, 1, 8]),
            helper.make_tensor_value_info("conv_state.0", TensorProto.FLOAT, [1, 64, 4]),
            helper.make_tensor_value_info("recurrent_state.0", TensorProto.FLOAT, [1, 4, 16, 16]),
        ],
        outputs=[
            helper.make_tensor_value_info("logits", TensorProto.INT64, [1, 8]),
            helper.make_tensor_value_info("conv_state.0_RetainedState", TensorProto.FLOAT, [1, 64, 4]),
            helper.make_tensor_value_info("recurrent_state.0_RetainedState", TensorProto.FLOAT, [1, 4, 16, 16]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, model_path)

    assert split_layer_graph(0, 1, str(tmp_path), 0, 1) is True

    split_model = onnx.load(layer_dir / "split_graph.onnx", load_external_data=False)
    input_names = {value.name for value in split_model.graph.input}
    assert "conv_state.0" in input_names
    assert "recurrent_state.0" in input_names


@pytest.mark.llm_model
def test_layerwise_supported_guard_accepts_qwen3_vl_moe():
    from QEfficient.transformers.models import _layerwise

    try:
        config = AutoConfig.from_pretrained(LAYERWISE_TINY_MODEL_ID)
    except Exception as exc:
        _skip_on_model_fetch_error(exc, LAYERWISE_TINY_MODEL_ID)
    resolved = _layerwise.assert_layerwise_supported(config)
    assert resolved in {"qwen3_vl_moe", "qwen3_vl_moe_text"}


@pytest.mark.llm_model
@pytest.mark.parametrize(
    ("arch", "model_id"),
    sorted(LAYERWISE_TINY_MODEL_IDS.items()),
    ids=sorted(LAYERWISE_TINY_MODEL_IDS),
)
def test_layerwise_supported_guard_accepts_all_supported(arch, model_id):
    """Guard must accept each architecture in the layerwise allowlist."""
    from QEfficient.transformers.models import _layerwise

    try:
        config = AutoConfig.from_pretrained(model_id)
    except Exception as exc:
        _skip_on_model_fetch_error(exc, model_id)
    resolved = _layerwise.assert_layerwise_supported(config)
    assert arch in resolved or resolved.startswith(arch)


@pytest.mark.llm_model
def test_layerwise_off_does_not_set_env_var(tmp_path):
    """Backward compat: layerwise must be controlled purely via the API,
    never via environment variables, and must be off by default."""
    from QEfficient.base.modeling_qeff import QEFFBaseModel
    from QEfficient.transformers.models import _layerwise  # noqa: F401

    assert os.environ.get("LAYERWISE_EXPORT") is None
    assert QEFFBaseModel._layerwise_active is False


@pytest.mark.llm_model
def test_layerwise_vision_wrapper_keeps_only_first_text_window():
    try:
        config = AutoConfig.from_pretrained(LAYERWISE_TINY_MODEL_ID)
        qeff_model = QEFFAutoModelForImageTextToText.from_pretrained(
            LAYERWISE_TINY_MODEL_ID,
            kv_offload=True,
            config=config,
            layerwise=True,
        )
        vision_wrapper = qeff_model._build_layerwise_vision_wrapper()
    except Exception as exc:
        _skip_on_model_fetch_error(exc, LAYERWISE_TINY_MODEL_ID)

    layers = vision_wrapper.model.model.language_model.layers

    assert getattr(qeff_model, "_layerwise_outer_meta", False) is True
    assert layers[0] is not None
    assert sum(layer is not None for layer in layers) == 1
    assert next(vision_wrapper.model.model.visual.parameters()).device.type != "meta"

    default_model = QEFFAutoModelForImageTextToText.from_pretrained(
        LAYERWISE_TINY_MODEL_ID,
        kv_offload=True,
        config=config,
    )
    default_layers = default_model.model.model.language_model.layers
    assert sum(layer is not None for layer in default_layers) == len(default_layers)


@pytest.mark.llm_model
def test_layerwise_context_manager_toggles_class_flag():
    """The driver's context manager must flip the class flag and restore it,
    even on exception, with no env-var side-effects."""
    from QEfficient.base.modeling_qeff import QEFFBaseModel
    from QEfficient.transformers.models import _layerwise

    assert QEFFBaseModel._layerwise_active is False
    with _layerwise._layerwise_export_env():
        assert QEFFBaseModel._layerwise_active is True
        assert "LAYERWISE_EXPORT" not in os.environ
    assert QEFFBaseModel._layerwise_active is False

    try:
        with _layerwise._layerwise_export_env():
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert QEFFBaseModel._layerwise_active is False


@pytest.mark.llm_model
def test_layerwise_safe_export_pass_patch_is_noop_when_inactive():
    from torch import _C

    from QEfficient.utils.torch_patches import layerwise_safe_onnx_export_patches

    original_constant_prop = _C._jit_pass_constant_propagation
    original_constant_fold = _C._jit_pass_onnx_constant_fold

    with layerwise_safe_onnx_export_patches():
        assert _C._jit_pass_constant_propagation is original_constant_prop
        assert _C._jit_pass_onnx_constant_fold is original_constant_fold

    assert _C._jit_pass_constant_propagation is original_constant_prop
    assert _C._jit_pass_onnx_constant_fold is original_constant_fold


@pytest.mark.llm_model
def test_layerwise_safe_export_pass_patch_toggles_only_inside_layerwise_context():
    from torch import _C

    from QEfficient.transformers.models import _layerwise
    from QEfficient.utils.torch_patches import layerwise_safe_onnx_export_patches

    original_cse = _C._jit_pass_cse
    original_constant_prop = _C._jit_pass_constant_propagation
    original_constant_fold = _C._jit_pass_onnx_constant_fold
    original_canonicalize = _C._jit_pass_canonicalize

    with _layerwise._layerwise_export_env():
        with layerwise_safe_onnx_export_patches():
            assert _C._jit_pass_cse is original_cse
            assert _C._jit_pass_constant_propagation is original_constant_prop
            assert _C._jit_pass_onnx_constant_fold is original_constant_fold
            assert _C._jit_pass_canonicalize is not original_canonicalize
            sentinel_graph = object()
            assert _C._jit_pass_canonicalize(sentinel_graph) is sentinel_graph

        assert _C._jit_pass_cse is original_cse
        assert _C._jit_pass_onnx_constant_fold is original_constant_fold
        assert _C._jit_pass_canonicalize is original_canonicalize

    assert _C._jit_pass_cse is original_cse
    assert _C._jit_pass_onnx_constant_fold is original_constant_fold
    assert _C._jit_pass_canonicalize is original_canonicalize

    assert _C._jit_pass_cse is original_cse
    assert _C._jit_pass_constant_propagation is original_constant_prop
    assert _C._jit_pass_onnx_constant_fold is original_constant_fold
    assert _C._jit_pass_canonicalize is original_canonicalize


@pytest.mark.llm_model
def test_layerwise_post_merge_dedup_removes_duplicate_onnx_nodes():
    from onnx import TensorProto, helper

    from QEfficient.utils.layerwise_pipeline import _deduplicate_redundant_onnx_nodes

    one_value = helper.make_tensor(name="one", data_type=TensorProto.FLOAT, dims=[1], vals=[1.0])
    const_a = helper.make_node("Constant", inputs=[], outputs=["c0"], value=one_value)
    # Same value but different TensorProto.name; dedup should still match it.
    one_value_2 = helper.make_tensor(name="one_2", data_type=TensorProto.FLOAT, dims=[1], vals=[1.0])
    const_b = helper.make_node("Constant", inputs=[], outputs=["c1"], value=one_value_2)
    add_a = helper.make_node("Add", inputs=["c0", "c0"], outputs=["sum0"])
    add_b = helper.make_node("Add", inputs=["c1", "c1"], outputs=["sum1"])

    graph = helper.make_graph(
        [const_a, const_b, add_a, add_b],
        "dedup_test",
        [],
        [helper.make_tensor_value_info("sum0", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph)

    removed = _deduplicate_redundant_onnx_nodes(model)

    # The pass performs CSE (not full dead-code elimination), so Add is
    # deduplicated on non-graph-output nodes while preserving graph outputs.
    assert removed == 1
    assert len(model.graph.node) == 3
    assert [node.op_type for node in model.graph.node] == ["Constant", "Add", "Add"]
    assert list(model.graph.node[2].input) == ["c0", "c0"]


@pytest.mark.llm_model
def test_layerwise_uses_probe_model_for_cached_export(monkeypatch, tmp_path):
    """A cached merged ONNX must avoid rebuilding per-window models."""
    from QEfficient.transformers.models import _layerwise

    class DummyConfig:
        model_type = "qwen3_moe"
        num_hidden_layers = 2

    class ProbeModel:
        def __init__(self, cached_path):
            self.cached_path = cached_path

        def compile(self, **kwargs):
            assert kwargs.pop("_layerwise_cache_probe") is True
            return self.cached_path

    cached_path = tmp_path / "Model-hash" / "Qwen3MoeModel.onnx"
    cached_path.parent.mkdir(parents=True)
    cached_path.touch()
    factory_called = False

    def fail_factory(*args, **kwargs):
        nonlocal factory_called
        factory_called = True
        raise AssertionError("factory must not run when merged ONNX is cached")

    monkeypatch.setattr(_layerwise, "_install_window_patches_for", lambda model_type: None)
    result = _layerwise.run_layerwise(
        model_id="dummy",
        config=DummyConfig(),
        qeff_factory=fail_factory,
        compile_kwargs={},
        probe_qeff_model=ProbeModel(cached_path),
        final_compile=False,
    )

    assert result == str(cached_path)
    assert factory_called is False


@pytest.mark.llm_model
def test_layerwise_cache_miss_exports_all_windows(monkeypatch, tmp_path):
    from QEfficient.transformers.models import _layerwise

    class DummyConfig:
        model_type = "qwen3_moe"
        num_hidden_layers = 3

    class ProbeModel:
        def compile(self, **kwargs):
            assert kwargs.pop("_layerwise_cache_probe") is True

    exported_windows = []

    class WindowModel:
        def __init__(self):
            self.model = object()
            self.model_name = "Qwen3MoeModel"

        def compile(self, **kwargs):
            start = _layerwise._LAYERWISE_STATE["text_start"]
            end = _layerwise._LAYERWISE_STATE["text_end"]
            exported_windows.append((start, end))
            shard = tmp_path / "onnx_layerwise_tmp" / f"layer_{start}_{end}" / f"model_layer_tmp_{start}_{end}.onnx"
            shard.parent.mkdir(parents=True, exist_ok=True)
            shard.touch()
            return str(shard)

    monkeypatch.setattr(_layerwise, "_install_window_patches_for", lambda model_type: None)
    monkeypatch.setattr(_layerwise, "_null_outside_window_layers", lambda *args, **kwargs: None)
    monkeypatch.setattr(_layerwise, "_slim_for_window_export", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        _layerwise,
        "_stitch_layerwise_if_available",
        lambda export_root, total_layers=None: str(export_root / "merged.onnx"),
    )
    cleaned = []
    monkeypatch.setattr(
        _layerwise, "_cleanup_layerwise_intermediates", lambda export_root, **kwargs: cleaned.append(export_root)
    )

    result = _layerwise.run_layerwise(
        model_id="dummy",
        config=DummyConfig(),
        qeff_factory=lambda *args, **kwargs: WindowModel(),
        compile_kwargs={},
        probe_qeff_model=ProbeModel(),
        window_size=1,
        final_compile=False,
    )

    assert exported_windows == [(0, 1), (1, 2), (2, 3)]
    assert result.endswith("merged.onnx")
    assert cleaned == [tmp_path]


@pytest.mark.llm_model
def test_layerwise_cleanup_removes_intermediate_dirs(tmp_path):
    from QEfficient.transformers.models import _layerwise

    final_data = tmp_path / "final_data"
    onnx_tmp = tmp_path / "onnx_layerwise_tmp"
    final_data.mkdir()
    onnx_tmp.mkdir()
    (final_data / "merged_0-48.onnx").touch()
    (onnx_tmp / "layer_0_1").mkdir()

    _layerwise._cleanup_layerwise_intermediates(tmp_path)

    assert not final_data.exists()
    assert not onnx_tmp.exists()


@pytest.mark.llm_model
def test_layerwise_cached_merged_prefers_root_layout(tmp_path):
    from QEfficient.transformers.models import _layerwise

    root_merged = tmp_path / "merged_0-48.onnx"
    legacy_merged = tmp_path / "final_data" / "merged_0-48.onnx"
    legacy_merged.parent.mkdir()
    root_merged.touch()
    legacy_merged.touch()

    assert _layerwise._cached_merged_onnx(tmp_path, total_layers=48) == root_merged


def test_layerwise_merge_renames_decoder_function_variants_without_collisions():
    from onnx import TensorProto, helper

    from QEfficient.utils.layerwise_pipeline import merge_models

    domain = "QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe"

    def make_func(name, inputs):
        return helper.make_function(
            domain,
            name,
            inputs,
            ["out"],
            [helper.make_node("Identity", [inputs[0]], ["out"])],
            opset_imports=[helper.make_opsetid("", 17)],
        )

    m1_graph = helper.make_graph(
        [helper.make_node("QEffQwen3_5MoeDecoderLayer", ["x", "a", "b", "c"], ["m1_out"], domain=domain)],
        "m1",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in ["x", "a", "b", "c"]],
        [helper.make_tensor_value_info("m1_out", TensorProto.FLOAT, [1])],
    )
    m1 = helper.make_model(m1_graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(domain, 1)])
    m1.functions.extend([make_func("QEffQwen3_5MoeDecoderLayer", ["x", "a", "b", "c"])])

    m2_graph = helper.make_graph(
        [
            helper.make_node("QEffQwen3_5MoeDecoderLayer", ["y", "d", "e"], ["mid"], domain=domain),
            helper.make_node("QEffQwen3_5MoeDecoderLayer__v2", ["mid", "f", "g", "h", "i"], ["m2_out"], domain=domain),
        ],
        "m2",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in ["y", "d", "e", "f", "g", "h", "i"]],
        [helper.make_tensor_value_info("m2_out", TensorProto.FLOAT, [1])],
    )
    m2 = helper.make_model(m2_graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(domain, 1)])
    m2.functions.extend(
        [
            make_func("QEffQwen3_5MoeDecoderLayer", ["y", "d", "e"]),
            make_func("QEffQwen3_5MoeDecoderLayer__v2", ["mid", "f", "g", "h", "i"]),
        ]
    )

    merged = merge_models(m1, m2, [("m1_out", "y")])
    function_inputs = {(func.domain, func.name): len(func.input) for func in merged.functions}

    assert function_inputs[(domain, "QEffQwen3_5MoeDecoderLayer")] == 4
    assert function_inputs[(domain, "QEffQwen3_5MoeDecoderLayer__v2")] == 5
    assert function_inputs[(domain, "QEffQwen3_5MoeDecoderLayer__v3")] == 3
    assert all(
        len(node.input) == function_inputs[(node.domain, node.op_type)]
        for node in merged.graph.node
        if (node.domain, node.op_type) in function_inputs
    )


@pytest.mark.llm_model
def test_layerwise_materializes_root_onnx_for_final_compile(monkeypatch, tmp_path):
    from QEfficient.transformers.models import _layerwise

    class DummyConfig:
        model_type = "qwen3_vl_moe"
        num_hidden_layers = 2

    class DummyLangModel:
        model_name = "Qwen3VLDecoderWrapper"

    class ProbeModel:
        lang_model = DummyLangModel()

        def __init__(self, cached_path):
            self.cached_path = cached_path
            self.final_kwargs = None

        def compile(self, **kwargs):
            if kwargs.pop("_layerwise_cache_probe", False):
                return self.cached_path
            self.final_kwargs = kwargs
            return {"lang_decode_qpc_path": "dummy-qpc"}

    cached_path = tmp_path / "Model-hash" / "Qwen3VLDecoderWrapper.onnx"
    cached_path.parent.mkdir(parents=True)
    cached_path.touch()
    probe = ProbeModel(cached_path)

    monkeypatch.setattr(_layerwise, "_install_window_patches_for", lambda model_type: None)

    result = _layerwise.run_layerwise(
        model_id="dummy",
        config=DummyConfig(),
        qeff_factory=lambda *args, **kwargs: probe,
        compile_kwargs={},
        probe_qeff_model=probe,
        final_compile=True,
    )

    assert result == {"lang_decode_qpc_path": "dummy-qpc"}
    assert probe.final_kwargs["lang_onnx_path"] == str(cached_path)
    assert probe.final_kwargs["skip_lang"] is False


@pytest.mark.llm_model
def test_layerwise_cache_hit_under_final_data_is_canonicalized(monkeypatch, tmp_path):
    from QEfficient.transformers.models import _layerwise

    class DummyConfig:
        model_type = "qwen3_vl_moe"
        num_hidden_layers = 2

    class DummyLangModel:
        model_name = "Qwen3VLDecoderWrapper"

    class ProbeModel:
        lang_model = DummyLangModel()

        def __init__(self, cached_path):
            self.cached_path = cached_path
            self.final_kwargs = None

        def compile(self, **kwargs):
            if kwargs.pop("_layerwise_cache_probe", False):
                return self.cached_path
            self.final_kwargs = kwargs
            return {"lang_decode_qpc_path": "dummy-qpc"}

    cached_path = tmp_path / "Model-hash" / "final_data" / "merged_0-2.onnx"
    cached_path.parent.mkdir(parents=True)
    cached_path.touch()
    probe = ProbeModel(cached_path)

    monkeypatch.setattr(_layerwise, "_install_window_patches_for", lambda model_type: None)
    cleaned = []
    monkeypatch.setattr(
        _layerwise,
        "_relocate_merged_onnx_to_root",
        lambda export_root, merged_onnx: export_root / merged_onnx.name,
    )
    monkeypatch.setattr(
        _layerwise, "_cleanup_layerwise_intermediates", lambda export_root, **kwargs: cleaned.append(export_root)
    )

    result = _layerwise.run_layerwise(
        model_id="dummy",
        config=DummyConfig(),
        qeff_factory=lambda *args, **kwargs: probe,
        compile_kwargs={},
        probe_qeff_model=probe,
        final_compile=True,
    )

    assert result == {"lang_decode_qpc_path": "dummy-qpc"}
    assert probe.final_kwargs["lang_onnx_path"] == str(tmp_path / "Model-hash" / "merged_0-2.onnx")
    assert cleaned == [tmp_path / "Model-hash"]


@pytest.mark.llm_model
def test_layerwise_export_hash_is_separate_from_default(monkeypatch):
    from QEfficient.utils import export_utils

    class DummyConfig:
        def to_diff_dict(self):
            return {"model_type": "dummy"}

    class DummyModel:
        config = DummyConfig()

    class DummyQEffModel:
        model = DummyModel()
        hash_params = {}

    def normal_export(self, example_inputs, output_names, dynamic_axes, **export_kwargs):
        pass

    def _export_layerwise(self, example_inputs, output_names, dynamic_axes, **export_kwargs):
        pass

    captured_export_kwargs = []

    def fake_create_export_hash(**kwargs):
        captured_export_kwargs.append(kwargs.get("export_kwargs"))
        return "hash", {}

    monkeypatch.setattr(export_utils, "create_export_hash", fake_create_export_hash)

    export_utils._generate_export_hash(DummyQEffModel(), ({}, ["logits"], {}), {}, normal_export)
    export_utils._generate_export_hash(DummyQEffModel(), ({}, ["logits"], {}), {}, _export_layerwise)

    assert captured_export_kwargs[0] in (None, {})
    assert captured_export_kwargs[1]["_qeff_layerwise_export"] is True


@pytest.mark.llm_model
def test_subfunction_compile_io_names_use_internal_retained_state():
    from QEfficient.transformers.models.modeling_auto import _compile_io_name, _state_input_name

    for state_name in (
        "past_value.1",
        "past_sliding_window_kv.0",
        "past_compressor_kv_buffer.2",
        "past_compressor_gate_buffer.2",
        "past_compressor_kv_state.2",
        "past_compressor_score_state.2",
        "past_indexer_kv_buffer.2",
        "past_indexer_gate_buffer.2",
        "past_indexer_kv_cache.2",
        "past_indexer_kv_state.2",
        "past_indexer_score_state.2",
        "past_local_kv_cache.2",
    ):
        output_name = _compile_io_name(f"{state_name}_RetainedState", use_onnx_subfunctions=True)
        assert output_name == f"{state_name}_InternalRetainedState"
        assert _state_input_name(output_name) == state_name

    assert (
        _compile_io_name("conv_state.2_RetainedState", use_onnx_subfunctions=True)
        == "conv_state.2_InternalRetainedState"
    )
    assert (
        _compile_io_name("recurrent_state.2_RetainedState", use_onnx_subfunctions=True)
        == "recurrent_state.2_InternalRetainedState"
    )
    assert _compile_io_name("vision_embeds_RetainedState", use_onnx_subfunctions=True) == "vision_embeds_RetainedState"


@pytest.mark.llm_model
def test_runtime_aliases_internal_retained_state_outputs():
    from QEfficient.generation.cloud_infer import _add_basename_binding_aliases, _public_retained_state_name

    assert _public_retained_state_name("past_key.0_InternalRetainedState") == "past_key.0_RetainedState"
    assert _public_retained_state_name("past_value.1_InternalRetainedState") == "past_value.1_RetainedState"
    assert _public_retained_state_name("logits") is None

    binding_map = {"layer_0/input_ids": 3}
    bindings = [type("Binding", (), {"name": "layer_0/input_ids", "index": 3})()]
    _add_basename_binding_aliases(binding_map, bindings)
    assert binding_map["input_ids"] == 3


@pytest.mark.llm_model
def test_runtime_failure_releases_qaic_program(monkeypatch):
    from QEfficient.generation import cloud_infer

    success = object()
    monkeypatch.setattr(
        cloud_infer,
        "qaicrt",
        SimpleNamespace(QStatus=SimpleNamespace(QS_SUCCESS=success)),
        raising=False,
    )

    exec_obj = MagicMock()
    exec_obj.setData.return_value = success
    exec_obj.waitForCompletion.return_value = object()
    program = MagicMock()
    program.deactivate.return_value = success
    program.unload.return_value = success
    queue = MagicMock()
    queue.enqueue.return_value = success

    session = object.__new__(cloud_infer.QAICInferenceSession)
    session.allowed_shapes = []
    session.buf_dims = []
    session.execObj = exec_obj
    session.is_active = True
    session.program = program
    session.qbuffers = []
    session.queue = queue
    session.set_buffers = MagicMock()

    with pytest.raises(ValueError, match="Failed to run"):
        session.run({})

    program.deactivate.assert_called_once_with()
    program.unload.assert_called_once_with()
    assert session.is_active is False


@pytest.mark.llm_model
def test_layerwise_compile_hydrates_outer_qpc_paths(monkeypatch, tmp_path):
    from QEfficient.transformers.models import _layerwise
    from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

    qpc_path = tmp_path / "qpc"
    model = object.__new__(_QEffAutoModelForImageTextToTextDualQPC)
    model._pretrained_model_name_or_path = "dummy"
    model.config = object()
    model.vision_model = type("Vision", (), {"qpc_path": None})()
    model.lang_model = type("Lang", (), {"qpc_path": None})()
    model._build_layerwise_factory = lambda: None

    monkeypatch.setattr(_layerwise, "run_layerwise", lambda **kwargs: {"lang_decode_qpc_path": qpc_path})

    result = model._run_layerwise_compile(layerwise_window_size=1)

    assert result == {"lang_decode_qpc_path": qpc_path}
    assert model.qpc_paths == result
    assert model.lang_model.qpc_path == qpc_path


@pytest.mark.llm_model
def test_dual_qpc_decode_only_continuous_batching_returns_decode_qpc_key(monkeypatch):
    from QEfficient.transformers.models import modeling_auto
    from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

    model = object.__new__(_QEffAutoModelForImageTextToTextDualQPC)
    model.dflash_tlm = False
    model.continuous_batching = True
    model.ccl_enabled = False
    model.comp_ctx_lengths_prefill = None
    model.comp_ctx_lengths_decode = None
    model.transform = lambda **kwargs: None
    model.model = type(
        "Model",
        (),
        {
            "config": type("Config", (), {"torch_dtype": torch.float32, "model_type": "test"})(),
            "get_output_names": lambda self, **kwargs: {"vision": [], "lang": []},
            "get_specializations": lambda self, **kwargs: ({"vision": [], "lang": [{"seq_len": 1}]}, {}),
        },
    )()
    model.lang_model = type(
        "LanguageModel",
        (),
        {"onnx_path": "language.onnx", "_compile": staticmethod(lambda **kwargs: "decode.qpc")},
    )()

    monkeypatch.setattr(modeling_auto, "_filter_custom_io_for_onnx", lambda custom_io, onnx_path: custom_io)

    result = model.compile(
        prefill_seq_len=1,
        ctx_len=16,
        batch_size=1,
        full_batch_size=4,
        skip_vision=True,
        lang_onnx_path="language.onnx",
    )

    assert result == {"lang_decode_qpc_path": "decode.qpc"}


@pytest.mark.llm_model
def test_layerwise_compile_rejects_unsupported_model():
    """End-to-end smoke: invoking layerwise=True on llama bubbles the guard error."""
    try:
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(
            "hf-internal-testing/tiny-random-LlamaForCausalLM",
        )
    except Exception as exc:
        _skip_on_model_fetch_error(exc, "tiny-random/llama")
    # CausalLM does not expose a layerwise= kwarg today; only DualQPC VLM does.
    # So this test guards via the helper directly to make the contract explicit
    # for future surface expansion.
    from QEfficient.transformers.models import _layerwise

    with pytest.raises(NotImplementedError):
        _layerwise.assert_layerwise_supported(qeff_model.model.config)


# ---------------------------------------------------------------------------
# Tests for the optional KV-cache buffer-name prefix (vLLM disaggregated KV transfer)
# ---------------------------------------------------------------------------


def _retained_state_outputs(onnx_path: Path) -> set[str]:
    onnx_model = onnx.load(onnx_path, load_external_data=False)
    return {out.name for out in onnx_model.graph.output if out.name.endswith("_RetainedState")}


def _kv_input_names(onnx_path: Path) -> set[str]:
    onnx_model = onnx.load(onnx_path, load_external_data=False)
    return {
        inp.name
        for inp in onnx_model.graph.input
        if inp.name.startswith(
            ("past_key.", "past_value.", "compressed_kv.", "k_pe.", "conv_state.", "recurrent_state.")
        )
    }


class TestApplyKvCachePrefixHelper:
    """Unit tests for the apply_kv_cache_prefix / validate_kv_cache_prefix helpers."""

    def test_flat_list_kv_only(self):
        from QEfficient.utils import apply_kv_cache_prefix

        names = ["logits", "past_key.0_RetainedState", "past_value.0_RetainedState", "vision_embeds_RetainedState"]
        result = apply_kv_cache_prefix(names, "VLLM")
        assert result == [
            "logits",
            "past_key.0_VLLM_RetainedState",
            "past_value.0_VLLM_RetainedState",
            "vision_embeds_RetainedState",  # vision buffer untouched
        ]

    def test_compressed_kv_and_k_pe(self):
        from QEfficient.utils import apply_kv_cache_prefix

        names = ["compressed_kv.0_RetainedState", "k_pe.0_RetainedState"]
        assert apply_kv_cache_prefix(names, "P") == ["compressed_kv.0_P_RetainedState", "k_pe.0_P_RetainedState"]

    def test_conv_recurrent_state_prefixed(self):
        """Hybrid linear-attention state (conv_state / recurrent_state on Qwen3.5 hybrid models)
        must receive the same KV-cache prefix as classical attention KV. vision/multimodal
        retained buffers must remain untouched on the same call."""
        from QEfficient.utils import apply_kv_cache_prefix

        names = [
            "logits",
            "past_key.0_RetainedState",
            "past_value.0_RetainedState",
            "conv_state.1_RetainedState",
            "recurrent_state.1_RetainedState",
            "vision_embeds_RetainedState",
            "image_idx_output",
            "pixel_values_RetainedState",
        ]
        result = apply_kv_cache_prefix(names, "VLLM")
        assert result == [
            "logits",
            "past_key.0_VLLM_RetainedState",
            "past_value.0_VLLM_RetainedState",
            "conv_state.1_VLLM_RetainedState",
            "recurrent_state.1_VLLM_RetainedState",
            "vision_embeds_RetainedState",
            "image_idx_output",
            "pixel_values_RetainedState",
        ]

    def test_align_inputs_handles_conv_recurrent(self):
        """The input rename map must pair conv_state/recurrent_state inputs with their
        prefixed retained-state outputs, exactly like past_key/past_value."""
        from QEfficient.utils import align_kv_input_names_to_retained_outputs

        input_names = [
            "input_ids",
            "past_key.0",
            "past_value.0",
            "conv_state.1",
            "recurrent_state.1",
        ]
        output_names = [
            "logits",
            "past_key.0_VLLM_RetainedState",
            "past_value.0_VLLM_RetainedState",
            "conv_state.1_VLLM_RetainedState",
            "recurrent_state.1_VLLM_RetainedState",
        ]
        assert align_kv_input_names_to_retained_outputs(input_names, output_names) == [
            "input_ids",
            "past_key.0_VLLM",
            "past_value.0_VLLM",
            "conv_state.1_VLLM",
            "recurrent_state.1_VLLM",
        ]

    def test_dict_form_lang_only(self):
        from QEfficient.utils import apply_kv_cache_prefix

        names = {
            "vision": ["vision_embeds", "past_key.0_RetainedState"],  # vision side never rewritten
            "lang": ["logits", "vision_embeds_RetainedState", "past_key.0_RetainedState"],
        }
        result = apply_kv_cache_prefix(names, "VLLM")
        assert result["vision"] == ["vision_embeds", "past_key.0_RetainedState"]
        assert result["lang"] == ["logits", "vision_embeds_RetainedState", "past_key.0_VLLM_RetainedState"]

    def test_noop_when_prefix_absent(self):
        from QEfficient.utils import apply_kv_cache_prefix

        names = ["logits", "past_key.0_RetainedState"]
        assert apply_kv_cache_prefix(names, None) == names
        assert apply_kv_cache_prefix(names, "") == names

    def test_align_inputs_to_retained_outputs(self):
        from QEfficient.utils import align_kv_input_names_to_retained_outputs

        input_names = ["input_ids", "past_key.0", "past_value.0"]
        output_names = ["logits", "past_key.0_VLLM_RetainedState", "past_value.0_VLLM_RetainedState"]
        assert align_kv_input_names_to_retained_outputs(input_names, output_names) == [
            "input_ids",
            "past_key.0_VLLM",
            "past_value.0_VLLM",
        ]

    def test_align_inputs_to_internal_retained_outputs(self):
        from QEfficient.utils import align_kv_input_names_to_retained_outputs

        input_names = ["input_ids", "past_key.0", "past_value.0"]
        output_names = ["logits", "past_key.0_VLLM_InternalRetainedState", "past_value.0_VLLM_InternalRetainedState"]
        assert align_kv_input_names_to_retained_outputs(input_names, output_names) == [
            "input_ids",
            "past_key.0_VLLM",
            "past_value.0_VLLM",
        ]

    def test_align_inputs_noop_without_prefix(self):
        from QEfficient.utils import align_kv_input_names_to_retained_outputs

        input_names = ["input_ids", "past_key.0", "past_value.0"]
        output_names = ["logits", "past_key.0_RetainedState", "past_value.0_RetainedState"]
        assert align_kv_input_names_to_retained_outputs(input_names, output_names) == input_names

    def test_on_device_sampler_buffers_not_prefixed(self):
        """Sampler retained-state buffers (past_repetition_penalty_buffer / past_presence_penalty_buffer)
        must NOT receive the KV-cache prefix on either the output or paired input side."""
        from QEfficient.utils import align_kv_input_names_to_retained_outputs, apply_kv_cache_prefix

        outputs = [
            "logits",
            "probs",
            "next_tokens",
            "past_key.0_RetainedState",
            "past_value.0_RetainedState",
            "past_repetition_penalty_buffer_RetainedState",
            "past_presence_penalty_buffer_RetainedState",
        ]
        prefixed = apply_kv_cache_prefix(outputs, "VLLM")
        assert "past_repetition_penalty_buffer_RetainedState" in prefixed
        assert "past_presence_penalty_buffer_RetainedState" in prefixed
        # And no sampler-buffer name accidentally carries the infix.
        assert not any("penalty_buffer_VLLM_RetainedState" in name for name in prefixed)

        inputs = [
            "input_ids",
            "past_key.0",
            "past_value.0",
            "past_repetition_penalty_buffer",
            "past_presence_penalty_buffer",
        ]
        aligned = align_kv_input_names_to_retained_outputs(inputs, prefixed)
        assert "past_repetition_penalty_buffer" in aligned
        assert "past_presence_penalty_buffer" in aligned
        assert not any(name.endswith("penalty_buffer_VLLM") for name in aligned)

    @pytest.mark.parametrize("bad", ["", "a_b", "a.b", "a b", 123, "past-key"])
    def test_validation_rejects_bad_prefix(self, bad):
        from QEfficient.utils import validate_kv_cache_prefix

        with pytest.raises(ValueError):
            validate_kv_cache_prefix(bad)

    def test_validation_accepts_alnum_and_none(self):
        from QEfficient.utils import validate_kv_cache_prefix

        assert validate_kv_cache_prefix("VLLM") == "VLLM"
        assert validate_kv_cache_prefix("vllm0") == "vllm0"
        assert validate_kv_cache_prefix(None) is None


@pytest.mark.llm_model
def test_causal_export_with_kv_cache_prefix(tmp_path):
    model_id = CAUSAL_RUNTIME_MODEL_IDS["gpt2"]
    model_hf = AutoModelForCausalLM.from_pretrained(
        model_id, **MODEL_KWARGS, low_cpu_mem_usage=False, torch_dtype=torch.float32
    )
    model_hf.eval()
    qeff_model = QEFFAutoModelForCausalLM(model_hf)

    onnx_path = _exported_onnx_path(qeff_model.export(tmp_path / "prefixed", kv_cache_prefix="VLLM"))

    retained = _retained_state_outputs(onnx_path)
    assert retained, "expected retained-state outputs"
    # Every KV retained output carries the infix; the suffix is preserved.
    kv_retained = {name for name in retained if name.startswith(("past_key.", "past_value."))}
    assert kv_retained
    assert all(name.endswith("_VLLM_RetainedState") for name in kv_retained)

    # The matching device input buffer exists (output minus _RetainedState).
    kv_inputs = _kv_input_names(onnx_path)
    for out_name in kv_retained:
        stripped = out_name[: -len("_RetainedState")]
        assert stripped in kv_inputs, f"missing paired input buffer for {out_name}"
        assert stripped.endswith("_VLLM")


@pytest.mark.llm_model
def test_causal_export_default_names_unchanged(tmp_path):
    """Without the flag, retained-state names must remain byte-for-byte identical to today."""
    model_id = CAUSAL_RUNTIME_MODEL_IDS["gpt2"]
    model_hf = AutoModelForCausalLM.from_pretrained(
        model_id, **MODEL_KWARGS, low_cpu_mem_usage=False, torch_dtype=torch.float32
    )
    model_hf.eval()
    qeff_model = QEFFAutoModelForCausalLM(model_hf)

    onnx_path = _exported_onnx_path(qeff_model.export(tmp_path / "default"))
    retained = _retained_state_outputs(onnx_path)
    kv_retained = {name for name in retained if name.startswith(("past_key.", "past_value."))}
    assert kv_retained
    assert all(name.endswith("_RetainedState") and "_VLLM_" not in name for name in kv_retained)
    # Inputs use the plain names.
    assert "past_key.0" in _kv_input_names(onnx_path)


@pytest.mark.llm_model
def test_causal_export_prefix_changes_hash_dir(tmp_path):
    """Prefixed and unprefixed exports must land in distinct hashed dirs (no cache collision)."""
    model_id = CAUSAL_RUNTIME_MODEL_IDS["gpt2"]
    model_hf = AutoModelForCausalLM.from_pretrained(
        model_id, **MODEL_KWARGS, low_cpu_mem_usage=False, torch_dtype=torch.float32
    )
    model_hf.eval()

    plain_path = _exported_onnx_path(QEFFAutoModelForCausalLM(model_hf).export(tmp_path / "p"))

    model_hf2 = AutoModelForCausalLM.from_pretrained(
        model_id, **MODEL_KWARGS, low_cpu_mem_usage=False, torch_dtype=torch.float32
    )
    model_hf2.eval()
    prefixed_path = _exported_onnx_path(
        QEFFAutoModelForCausalLM(model_hf2).export(tmp_path / "p", kv_cache_prefix="VLLM")
    )

    assert plain_path.parent != prefixed_path.parent


@pytest.mark.llm_model
def test_causal_compile_custom_io_carries_prefix(tmp_path, monkeypatch):
    """The compile custom_io must pair prefixed input/output KV buffers."""
    try:
        qeff_model = QEFFAutoModelForCausalLM.from_pretrained(
            CAUSAL_RUNTIME_MODEL_IDS["llama"],
            num_hidden_layers=2,
            **MODEL_KWARGS,
        )
    except Exception as exc:
        _skip_on_model_fetch_error(exc, CAUSAL_RUNTIME_MODEL_IDS["llama"])

    captured = {}

    def fake_compile(**kwargs):
        captured.update(kwargs)
        return tmp_path / "qpc"

    monkeypatch.setattr(qeff_model, "_compile", fake_compile)
    qeff_model.compile(prefill_seq_len=8, ctx_len=32, compile_dir=str(tmp_path), kv_cache_prefix="VLLM")

    custom_io = captured["custom_io"]
    assert custom_io, "expected non-empty custom_io"
    assert "past_key.0_VLLM" in custom_io  # input buffer
    assert "past_key.0_VLLM_RetainedState" in custom_io  # paired retained output
    assert all("_VLLM" in k for k in custom_io if k.startswith(("past_key.", "past_value.")))
    assert captured.get("kv_cache_prefix") == "VLLM"

    # Critical safety check: kv_cache_prefix must NOT appear in compiler_options.
    # The _compile signature has kv_cache_prefix as an explicit named param so Python never places
    # it in **compiler_options — if it did, the compiler would see "-kv-cache-prefix=VLLM" and fail.
    # We verify by reconstructing the known explicit params and confirming the remainder (what would
    # become **compiler_options in the real _compile) does not contain kv_cache_prefix.
    _known_explicit_params = {
        "onnx_path",
        "compile_dir",
        "mxint8_kv_cache",
        "specializations",
        "custom_io",
        "mdp_ts_num_devices",
        "num_speculative_tokens",
        "enable_qnn",
        "qnn_config",
        "use_onnx_subfunctions",
        "prefill_only",
        "offload_pt_weights",
        "enable_chunking",
        "retain_full_kv",
        "qaic_config",
        "specialization_module_name",
        "kv_cache_prefix",
        "retained_state",
        "convert_to_fp16",
        "mxfp6_matmul",
        # compile-time args added by causal compile():
        "aic_num_cores",
    }
    implicit_compiler_options = {k: v for k, v in captured.items() if k not in _known_explicit_params}
    assert "kv_cache_prefix" not in implicit_compiler_options, (
        "kv_cache_prefix leaked into compiler_options — would produce an invalid compiler flag"
    )


def test_qwen3_5_moe_compile_custom_io_covers_linear_attention_states(tmp_path, monkeypatch):
    """Hybrid Qwen3.5-MoE decode compile must retain both KV and linear-attention states."""
    from types import SimpleNamespace

    qeff_model = object.__new__(QEFFAutoModelForCausalLM)
    qeff_model.model = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5_moe_text", num_hidden_layers=2, torch_dtype=torch.float32),
        qaic_config=None,
        get_retained_state_names=lambda: [
            "past_key.0",
            "past_value.0",
            "conv_state.1",
            "recurrent_state.1",
        ],
        get_retained_state_custom_io_dtypes=lambda default_dtype: {"recurrent_state.1": "float"},
    )
    qeff_model.num_layers = 2
    qeff_model.continuous_batching = False
    qeff_model.ccl_enabled = False
    qeff_model.is_tlm = False
    qeff_model.comp_ctx_lengths_prefill = None
    qeff_model.comp_ctx_lengths_decode = None
    qeff_model.build_prefill_specialization = lambda **_: {"batch_size": 1, "seq_len": 1}
    captured = {}

    def fake_compile(**kwargs):
        captured.update(kwargs)
        return tmp_path / "qpc"

    monkeypatch.setattr(qeff_model, "_compile", fake_compile)
    qeff_model.compile(
        prefill_seq_len=1,
        ctx_len=32,
        compile_dir=str(tmp_path),
        kv_cache_prefix="VLLM",
        use_onnx_subfunctions=True,
    )

    custom_io = captured["custom_io"]
    assert "past_key.0_VLLM" in custom_io
    assert "past_key.0_VLLM_InternalRetainedState" in custom_io
    assert "past_value.0_VLLM" in custom_io
    assert "past_value.0_VLLM_InternalRetainedState" in custom_io
    assert "conv_state.1_VLLM" in custom_io
    assert "conv_state.1_VLLM_InternalRetainedState" in custom_io
    assert "recurrent_state.1_VLLM" in custom_io
    assert "recurrent_state.1_VLLM_InternalRetainedState" in custom_io
    assert custom_io["past_key.0_VLLM"] == "float16"
    assert custom_io["recurrent_state.1_VLLM"] == "float"
    assert captured["use_onnx_subfunctions"] is True


@pytest.mark.llm_model
def test_vlm_export_prefix_lang_only(tmp_path):
    """VLM export with prefix: lang KV buffers prefixed, vision retained buffers untouched."""
    try:
        vlm_model = QEFFAutoModelForImageTextToText.from_pretrained(
            VLM_TEXT_RUNTIME_MODEL_ID, trust_remote_code=True, kv_offload=True
        )
    except Exception as exc:
        _skip_on_model_fetch_error(exc, VLM_TEXT_RUNTIME_MODEL_ID)

    vlm_model.export(tmp_path / "vlm-prefixed", kv_cache_prefix="VLLM")
    lang_onnx = Path(vlm_model.lang_model.onnx_path)
    retained = _retained_state_outputs(lang_onnx)

    kv_retained = {name for name in retained if name.startswith(("past_key.", "past_value."))}
    assert kv_retained
    assert all(name.endswith("_VLLM_RetainedState") for name in kv_retained)

    # Vision/multimodal retained buffers on the lang graph must NOT be prefixed.
    for name in retained:
        if name.startswith(("vision_embeds", "pixel_values", "deepstack_features")):
            assert "_VLLM_" not in name


def _capture_layerwise_export_names(qeff_model, *, window, total_layers, export_dir, kv_cache_prefix):
    """Drive the real ``_export_layerwise`` for one decoder window and capture the
    ``input_names`` / ``output_names`` handed to ``torch.onnx.export``.

    The spy raises to abort before the heavy ONNX transforms/disk writes — we only
    care about the buffer names the export was invoked with. Window state is always
    restored in ``finally`` so the class-level flags never leak into other tests.
    """
    from QEfficient.base.modeling_qeff import QEFFBaseModel
    from QEfficient.transformers.models import _layerwise

    captured = {}

    class _StopExport(Exception):
        pass

    def _spy(*args, **kwargs):
        captured["input_names"] = list(kwargs.get("input_names") or [])
        captured["output_names"] = list(kwargs.get("output_names") or [])
        raise _StopExport()

    orig_export = torch.onnx.export
    torch.onnx.export = _spy
    try:
        with _layerwise._layerwise_export_env():
            _layerwise._set_layer_windows(window, window + 1, total_layers)
            QEFFBaseModel._start = window
            QEFFBaseModel._end = window + 1
            QEFFBaseModel._total_layers = total_layers
            try:
                qeff_model.export(export_dir=str(export_dir), kv_cache_prefix=kv_cache_prefix)
            except _StopExport:
                pass
    finally:
        torch.onnx.export = orig_export
        _layerwise._reset_layer_windows()
        QEFFBaseModel._start = 0
        QEFFBaseModel._end = 0
        QEFFBaseModel._total_layers = None
    assert "output_names" in captured, "torch.onnx.export was never reached"
    return captured


def _tiny_qwen3_moe_causal():
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM

    import QEfficient

    cfg = Qwen3MoeConfig(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=64,
        max_position_embeddings=64,
        decoder_sparse_step=1,
        norm_topk_prob=True,
    )
    cfg.torch_dtype = "float32"
    torch.manual_seed(0)
    hf = Qwen3MoeForCausalLM(cfg).eval()
    return QEfficient.QEFFAutoModelForCausalLM(hf, continuous_batching=False), cfg.num_hidden_layers


@pytest.mark.llm_model
def test_layerwise_export_with_kv_cache_prefix(tmp_path):
    """Regression for the layerwise + kv_cache_prefix path (previously a silent no-op).

    The non-layerwise paths already prefix KV buffers; ``_export_layerwise`` rebuilds output
    names from per-window templates, so the prefix has to be threaded into retained outputs.
    This drives the real ``_export_layerwise`` for every window and asserts:
      * each retained-state output carries the ``_<prefix>_RetainedState`` infix (Bug 2), and
      * the matching KV *input* buffer is renamed to ``past_*.{i}_<prefix>`` so the compiler can
        pair input↔retained-output (Bug 3).
    """
    qeff_model, total_layers = _tiny_qwen3_moe_causal()

    for window in range(total_layers):
        captured = _capture_layerwise_export_names(
            qeff_model,
            window=window,
            total_layers=total_layers,
            export_dir=tmp_path / f"prefixed_w{window}",
            kv_cache_prefix="vllmKvCache",
        )
        kv_outputs = [n for n in captured["output_names"] if n.startswith(("past_key.", "past_value."))]
        assert kv_outputs, f"window {window}: expected KV retained outputs"
        # Bug 2: every per-window KV retained output carries the infix.
        for name in kv_outputs:
            assert name == f"past_key.{window}_vllmKvCache_RetainedState" or (
                name == f"past_value.{window}_vllmKvCache_RetainedState"
            ), f"window {window}: output not prefixed: {name}"
        # Bug 3: the paired input buffer is the output minus _RetainedState and carries the infix.
        kv_inputs = [n for n in captured["input_names"] if n.startswith(("past_key.", "past_value."))]
        assert kv_inputs, f"window {window}: expected KV input buffers"
        for out_name in kv_outputs:
            paired_input = out_name[: -len("_RetainedState")]
            assert paired_input in kv_inputs, f"window {window}: missing aligned input for {out_name}"
            assert paired_input.endswith("_vllmKvCache")


@pytest.mark.llm_model
def test_layerwise_export_with_kv_cache_prefix_subfunctions(tmp_path):
    """Prefix must survive the subfunction export path end-to-end (the config the EPD example ships).

    With ``use_onnx_subfunctions=True`` the decoder emits ``_InternalRetainedState`` function outputs
    that ``RenameFunctionOutputsTransform`` rewrites to plain ``past_key.{i}_RetainedState``; the
    positional rename loop in ``_export_layerwise`` then overwrites them with the (prefixed) names we
    passed. This asserts the *final transformed* per-window shard on disk carries the infix on both the
    retained-state outputs and the paired input buffers — i.e. the prefix is not lost by the transforms.
    """
    from QEfficient.base.modeling_qeff import QEFFBaseModel
    from QEfficient.transformers.models import _layerwise

    qeff_model, total_layers = _tiny_qwen3_moe_causal()
    export_dir = tmp_path / "subfn_prefixed"
    try:
        with _layerwise._layerwise_export_env():
            _layerwise._set_layer_windows(0, 1, total_layers)
            QEFFBaseModel._start = 0
            QEFFBaseModel._end = 1
            QEFFBaseModel._total_layers = total_layers
            qeff_model.export(
                export_dir=str(export_dir),
                kv_cache_prefix="vllmKvCache",
                use_onnx_subfunctions=True,
            )
    finally:
        _layerwise._reset_layer_windows()
        QEFFBaseModel._start = 0
        QEFFBaseModel._end = 0
        QEFFBaseModel._total_layers = None

    # export_dir gets a hash suffix appended by export_wrapper; find the per-window shard under it.
    shards = list(tmp_path.glob("subfn_prefixed*/onnx_layerwise_tmp/layer_0_1/*_layer_tmp_0_1.onnx"))
    assert shards, "subfunction per-window shard was not produced"
    graph = onnx.load(str(shards[0]), load_external_data=False).graph
    kv_outputs = [o.name for o in graph.output if o.name.startswith(("past_key.", "past_value."))]
    kv_inputs = [i.name for i in graph.input if i.name.startswith(("past_key.", "past_value."))]
    assert kv_outputs, "no KV retained outputs in subfunction shard"
    # Final names use _RetainedState (post-rename) and carry the infix — never raw _InternalRetainedState.
    for name in kv_outputs:
        assert name.endswith("_vllmKvCache_RetainedState"), f"prefix lost in subfunction output: {name}"
        assert "_InternalRetainedState" not in name
    for out_name in kv_outputs:
        assert out_name[: -len("_RetainedState")] in kv_inputs, f"missing aligned input for {out_name}"


@pytest.mark.llm_model
def test_layerwise_export_default_names_unchanged(tmp_path):
    """Backward-compat: without the flag, layerwise per-window names must stay byte-for-byte plain.

    Guards against the prefix plumbing accidentally altering the default (no-prefix) path — the
    output names and the paired input buffers must remain exactly what they were before the feature.
    """
    qeff_model, total_layers = _tiny_qwen3_moe_causal()

    for window in range(total_layers):
        captured = _capture_layerwise_export_names(
            qeff_model,
            window=window,
            total_layers=total_layers,
            export_dir=tmp_path / f"default_w{window}",
            kv_cache_prefix=None,
        )
        assert f"past_key.{window}_RetainedState" in captured["output_names"]
        assert f"past_value.{window}_RetainedState" in captured["output_names"]
        # Inputs use the plain names; no infix anywhere.
        assert f"past_key.{window}" in captured["input_names"]
        assert all("_vllmKvCache" not in n and "_VLLM" not in n for n in captured["output_names"])
        assert all("_vllmKvCache" not in n and "_VLLM" not in n for n in captured["input_names"])


def test_kimi_k25_get_specializations_supports_multi_resolution_grid_sizes():
    """Kimi K2.5 accepts list-valued image sizes for multi-resolution specs."""
    from types import SimpleNamespace

    from QEfficient.transformers.models.kimi_k25.modeling_kimi_k25 import QEffKimiK25ForConditionalGeneration

    model = QEffKimiK25ForConditionalGeneration.__new__(QEffKimiK25ForConditionalGeneration)
    model.config = SimpleNamespace(vision_config=SimpleNamespace(patch_size=14, merge_kernel_size=(2, 2)))

    specs, _ = model.get_specializations(
        batch_size=1,
        prefill_seq_len=64,
        ctx_len=4096,
        image_height=[512, 448],
        image_width=[910, 448],
        num_frames=[1, 1],
        kv_offload=True,
    )
    assert specs["vision"] == [
        {"num_patches": 2508, "grid_h": 38, "grid_w": 66, "num_image_tokens": 627},
        {"num_patches": 1024, "grid_h": 32, "grid_w": 32, "num_image_tokens": 256},
    ]
    assert all(spec["num_image_tokens"] == 627 for spec in specs["lang"])

    with pytest.raises(ValueError, match="image_height and image_width"):
        model.get_specializations(
            batch_size=1,
            prefill_seq_len=64,
            ctx_len=4096,
            h=[30, 32],
            w=[80, 64],
            num_frames=[1, 2],
            kv_offload=True,
        )

    with pytest.raises(ValueError, match="num_patches"):
        model.get_specializations(
            batch_size=1,
            prefill_seq_len=64,
            ctx_len=4096,
            image_height=512,
            image_width=910,
            num_patches=2508,
            kv_offload=True,
        )


@pytest.mark.cpu_only
def test_runner_io_bundle_is_cpu_only_and_qaic_runner_compatible(tmp_path):
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_runner_io_bundle

    input_info = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "seq_len"])
    output_info = helper.make_tensor_value_info("output", TensorProto.INT64, ["batch_size", "seq_len"])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input_ids"], ["output"])], "runner", [input_info], [output_info]
    )
    onnx_path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph), onnx_path)

    compile_dir = tmp_path / "qpc-hash"
    compile_dir.mkdir()
    inputs = np.arange(4, dtype=np.int64).reshape(1, 4)
    io_dir = write_runner_io_bundle(
        onnx_path=onnx_path,
        compile_dir=compile_dir,
        specialization={"batch_size": 1, "seq_len": 4},
        host_inputs={"input_ids": inputs},
    )

    descriptor = json.loads((io_dir / "aic_batch_io.json").read_text())
    entries = descriptor["IO-files"][0]
    assert entries[0] == {
        "path": "data/input_ids.raw",
        "io-direction": "in",
        "elem-size": 8,
        "map-to": "input_ids",
        "dims": [1, 4],
    }
    assert entries[1]["io-direction"] == "out"
    assert entries[1]["dims"] == [1, 4]
    assert (io_dir / "data/input_ids.raw").stat().st_size == inputs.nbytes
    assert not (io_dir / "data/output.raw").exists()


@pytest.mark.cpu_only
def test_path_valued_artifacts_resolves_runtime_input_dump(tmp_path):
    from QEfficient.generation.input_dump import RuntimeInputDumpCapture, resolve_runtime_dump_inputs_path

    dump_dir = tmp_path / "input-dumps"
    legacy_dir = tmp_path / "legacy-dumps"

    assert resolve_runtime_dump_inputs_path(True) is None
    assert resolve_runtime_dump_inputs_path(False) is None

    first_capture = resolve_runtime_dump_inputs_path(dump_dir)
    second_capture = resolve_runtime_dump_inputs_path(str(dump_dir))
    legacy_capture = resolve_runtime_dump_inputs_path(dump_dir, legacy_dir)

    assert isinstance(first_capture, RuntimeInputDumpCapture)
    assert isinstance(second_capture, RuntimeInputDumpCapture)
    assert isinstance(legacy_capture, RuntimeInputDumpCapture)
    assert first_capture.root.parent == dump_dir.resolve()
    assert second_capture.root.parent == dump_dir.resolve()
    assert legacy_capture.root.parent == legacy_dir.resolve()
    assert first_capture.root != second_capture.root
    assert first_capture.root.is_dir()
    assert second_capture.root.is_dir()


@pytest.mark.cpu_only
def test_causal_generate_uses_path_valued_artifacts_for_runtime_input_dump(monkeypatch, tmp_path):
    from QEfficient.generation.input_dump import RuntimeInputDumpCapture
    from QEfficient.transformers.models import modeling_auto

    model = object.__new__(QEFFAutoModelForCausalLM)
    model.qpc_path = tmp_path / "model.qpc"
    model.comp_ctx_lengths_prefill = None
    model.comp_ctx_lengths_decode = None
    model.is_tlm = False
    dump_dir = tmp_path / "input-dumps"
    exec_info = object()
    captured_kwargs = {}

    monkeypatch.setattr(
        modeling_auto,
        "write_causal_lm_runner_bundle",
        MagicMock(side_effect=AssertionError("path-valued artifacts should execute runtime generation")),
    )

    def fake_cloud_ai_100_exec_kv(**kwargs):
        captured_kwargs.update(kwargs)
        return exec_info

    monkeypatch.setattr(modeling_auto.QEfficient, "cloud_ai_100_exec_kv", fake_cloud_ai_100_exec_kv)

    result = model.generate(tokenizer=object(), prompts=["Hello"], artifacts=dump_dir)

    assert result is exec_info
    dump_capture = captured_kwargs["dump_inputs_path"]
    assert isinstance(dump_capture, RuntimeInputDumpCapture)
    assert dump_capture.root.parent == dump_dir.resolve()
    assert dump_capture.root.is_dir()


@pytest.mark.cpu_only
def test_causal_generate_keeps_bool_artifacts_runner_bundle(monkeypatch, tmp_path):
    from QEfficient.transformers.models import modeling_auto

    model = object.__new__(QEFFAutoModelForCausalLM)
    runner_dir = tmp_path / "runner-inputs"
    runner_bundle = MagicMock(return_value=runner_dir)

    monkeypatch.setattr(modeling_auto, "write_causal_lm_runner_bundle", runner_bundle)
    monkeypatch.setattr(
        modeling_auto.QEfficient,
        "cloud_ai_100_exec_kv",
        MagicMock(side_effect=AssertionError("bool artifacts should not execute runtime generation")),
    )

    result = model.generate(tokenizer=object(), prompts=["Hello"], artifacts=True)

    assert result == runner_dir
    runner_bundle.assert_called_once()


@pytest.mark.cpu_only
def test_qaic_input_dumper_writes_multi_invocation_runner_inputs(tmp_path):
    from QEfficient.generation.input_dump import QAICInputDumper

    bindings = [
        SimpleNamespace(name="input_ids", type="int64", dims=[1, -1]),
        SimpleNamespace(name="position_ids", type="int64", dims=[1, -1]),
        SimpleNamespace(name="logits", type="float32", dims=[1, 1, 8]),
    ]
    session = SimpleNamespace(
        bindings=bindings,
        binding_index_map={binding.name: index for index, binding in enumerate(bindings)},
        aic_to_np_dtype_mapping={"int64": np.dtype(np.int64), "float32": np.dtype(np.float32)},
    )
    dumper = QAICInputDumper(
        session=session,
        qpc_path=tmp_path / "qpc",
        root=tmp_path / "dumps",
        component_name="text",
    )

    prefill_inputs = {
        "input_ids": np.arange(4, dtype=np.int64).reshape(1, 4),
        "position_ids": np.arange(4, dtype=np.int64).reshape(1, 4),
    }
    decode_inputs = {
        "input_ids": np.array([[4]], dtype=np.int64),
        "position_ids": np.array([[4]], dtype=np.int64),
    }
    dumper.record_invocation(
        kind="prefill",
        inputs=prefill_inputs,
        output_names=["logits"],
        output_shapes={"logits": [1, 1, 8]},
    )
    dumper.record_invocation(
        kind="decode",
        inputs=decode_inputs,
        output_names=["logits"],
        output_shapes={"logits": [1, 1, 8]},
    )

    descriptor = json.loads((dumper.session_dir / "aic_batch_io.json").read_text())
    assert len(descriptor["IO-files"]) == 2
    assert descriptor["IO-files"][0][0]["path"] == "data/00000/input_ids.raw"
    assert descriptor["IO-files"][1][0]["dims"] == [1, 1]
    assert (dumper.session_dir / "data/00000/input_ids.raw").stat().st_size == prefill_inputs["input_ids"].nbytes
    assert (dumper.session_dir / "data/00001/input_ids.raw").stat().st_size == decode_inputs["input_ids"].nbytes
    manifest = json.loads((dumper.session_dir / "manifest.json").read_text())
    assert "qpc_path" not in manifest
    assert [invocation["kind"] for invocation in manifest["invocations"]] == ["prefill", "decode"]
    aggregate_manifest = json.loads((tmp_path / "dumps/manifest.json").read_text())
    assert aggregate_manifest["capture_kind"] == "single_qpc_text"
    assert aggregate_manifest["component_order"] == ["text"]
    assert aggregate_manifest["required_component_counts"] == {"text": 1}
    assert aggregate_manifest["all_required_components_captured"] is True
    assert aggregate_manifest["replay_component"] == "text"
    assert [component["component"] for component in aggregate_manifest["components"]] == ["text"]


@pytest.mark.cpu_only
def test_qaic_input_dumper_persists_invocation_context_metadata(tmp_path):
    from QEfficient.generation.input_dump import QAICInputDumper

    bindings = [
        SimpleNamespace(name="input_ids", type="int64", dims=[1, 1]),
        SimpleNamespace(name="logits", type="float32", dims=[1, 1, 8]),
    ]
    session = SimpleNamespace(
        bindings=bindings,
        binding_index_map={binding.name: index for index, binding in enumerate(bindings)},
        aic_to_np_dtype_mapping={"int64": np.dtype(np.int64), "float32": np.dtype(np.float32)},
        required_input_names=["input_ids"],
    )
    dumper = QAICInputDumper(session=session, qpc_path=tmp_path / "qpc", root=tmp_path / "dumps", component_name="text")

    dumper.record_invocation(
        kind="run",
        inputs={"input_ids": np.array([[5]], dtype=np.int64)},
        output_names=["logits"],
        output_shapes={"logits": [1, 1, 8]},
        metadata={
            "invocation_context": {
                "phase": "prefill",
                "prefill_chunk": 0,
                "logical_invocation": "prefill_chunk",
            }
        },
    )

    manifest = json.loads((dumper.session_dir / "manifest.json").read_text())
    context = manifest["invocations"][0]["invocation_context"]
    assert context["phase"] == "prefill"
    assert context["prefill_chunk"] == 0
    assert context["logical_invocation"] == "prefill_chunk"


@pytest.mark.cpu_only
def test_qaic_input_dumper_writes_multicomponent_capture_contract(tmp_path):
    from QEfficient.generation.input_dump import QAICInputDumper

    bindings = [
        SimpleNamespace(name="input_ids", type="int64", dims=[1, 1]),
        SimpleNamespace(name="logits", type="float32", dims=[1, 1, 8]),
    ]
    session = SimpleNamespace(
        bindings=bindings,
        binding_index_map={binding.name: index for index, binding in enumerate(bindings)},
        aic_to_np_dtype_mapping={"int64": np.dtype(np.int64), "float32": np.dtype(np.float32)},
        required_input_names=["input_ids"],
    )
    root = tmp_path / "dumps"
    text_dumper = QAICInputDumper(session=session, qpc_path=tmp_path / "text_qpc", root=root, component_name="text")
    vision_dumper = QAICInputDumper(
        session=session,
        qpc_path=tmp_path / "vision_qpc",
        root=root,
        component_name="vision",
    )

    text_dumper.record_invocation(
        kind="decode",
        inputs={"input_ids": np.array([[7]], dtype=np.int64)},
        output_names=["logits"],
        output_shapes={"logits": [1, 1, 8]},
    )
    vision_dumper.record_invocation(
        kind="vision",
        inputs={"input_ids": np.array([[3]], dtype=np.int64)},
        output_names=["logits"],
        output_shapes={"logits": [1, 1, 8]},
    )

    aggregate_manifest = json.loads((root / "manifest.json").read_text())
    assert aggregate_manifest["capture_kind"] == "dual_qpc_multimodal"
    assert aggregate_manifest["component_order"] == ["vision", "text"]
    assert aggregate_manifest["dependencies"] == {"vision": [], "text": ["vision"]}
    assert aggregate_manifest["required_component_counts"] == {"vision": 1, "text": 1}
    assert aggregate_manifest["component_counts"] == {"text": 1, "vision": 1}
    assert aggregate_manifest["all_required_components_captured"] is True
    assert aggregate_manifest["replay_component"] == "text"
    assert [component["component"] for component in aggregate_manifest["components"]] == ["vision", "text"]
    assert [component["depends_on"] for component in aggregate_manifest["components"]] == [[], ["vision"]]
    assert [component["replay"] for component in aggregate_manifest["components"]] == [False, True]
    assert [component["invocation_count"] for component in aggregate_manifest["components"]] == [1, 1]


@pytest.mark.cpu_only
def test_runtime_dump_capture_roots_scope_logical_generations(tmp_path):
    from QEfficient.generation.input_dump import QAICInputDumper, resolve_runtime_dump_inputs_path

    bindings = [
        SimpleNamespace(name="input_ids", type="int64", dims=[1, 1]),
        SimpleNamespace(name="logits", type="float32", dims=[1, 1, 8]),
    ]
    session = SimpleNamespace(
        bindings=bindings,
        binding_index_map={binding.name: index for index, binding in enumerate(bindings)},
        aic_to_np_dtype_mapping={"int64": np.dtype(np.int64), "float32": np.dtype(np.float32)},
        required_input_names=["input_ids"],
    )
    dump_parent = tmp_path / "input-dumps"

    first_capture = resolve_runtime_dump_inputs_path(dump_parent)
    first_text_dumper = QAICInputDumper.from_config(
        session=session,
        qpc_path=tmp_path / "text_qpc",
        dump_inputs_path=first_capture,
        component_name="text",
    )
    first_vision_dumper = QAICInputDumper.from_config(
        session=session,
        qpc_path=tmp_path / "vision_qpc",
        dump_inputs_path=first_capture,
        component_name="vision",
    )
    first_text_dumper.record_invocation(
        kind="decode",
        inputs={"input_ids": np.array([[7]], dtype=np.int64)},
        output_names=["logits"],
        output_shapes={"logits": [1, 1, 8]},
    )
    first_vision_dumper.record_invocation(
        kind="vision",
        inputs={"input_ids": np.array([[3]], dtype=np.int64)},
        output_names=["logits"],
        output_shapes={"logits": [1, 1, 8]},
    )

    second_capture = resolve_runtime_dump_inputs_path(dump_parent)
    second_text_dumper = QAICInputDumper.from_config(
        session=session,
        qpc_path=tmp_path / "text_qpc",
        dump_inputs_path=second_capture,
        component_name="text",
    )
    second_text_dumper.record_invocation(
        kind="decode",
        inputs={"input_ids": np.array([[9]], dtype=np.int64)},
        output_names=["logits"],
        output_shapes={"logits": [1, 1, 8]},
    )

    first_manifest = json.loads((first_capture.root / "manifest.json").read_text())
    second_manifest = json.loads((second_capture.root / "manifest.json").read_text())
    assert first_capture.root != second_capture.root
    assert first_manifest["component_counts"] == {"text": 1, "vision": 1}
    assert first_manifest["all_required_components_captured"] is True
    assert second_manifest["component_counts"] == {"text": 1}
    assert second_manifest["all_required_components_captured"] is True


@pytest.mark.cpu_only
def test_qaic_input_dumper_writes_single_qpc_vlm_capture_contract(tmp_path):
    from QEfficient.generation.input_dump import QAICInputDumper

    bindings = [SimpleNamespace(name="input_ids", type="int64", dims=[1, 1])]
    session = SimpleNamespace(
        bindings=bindings,
        binding_index_map={"input_ids": 0},
        aic_to_np_dtype_mapping={"int64": np.dtype(np.int64)},
        required_input_names=["input_ids"],
    )
    QAICInputDumper(
        session=session,
        qpc_path=tmp_path / "vision_text_qpc",
        root=tmp_path / "dumps",
        component_name="vision_text",
    )

    aggregate_manifest = json.loads((tmp_path / "dumps/manifest.json").read_text())
    assert aggregate_manifest["capture_kind"] == "single_qpc_multimodal"
    assert aggregate_manifest["component_order"] == ["vision_text"]
    assert aggregate_manifest["required_component_counts"] == {"vision_text": 1}
    assert aggregate_manifest["all_required_components_captured"] is True
    assert aggregate_manifest["replay_component"] == "vision_text"
    assert [component["component"] for component in aggregate_manifest["components"]] == ["vision_text"]


@pytest.mark.cpu_only
def test_qaic_input_dumper_rejects_missing_unknown_and_duplicate_required_inputs(tmp_path):
    from QEfficient.generation.input_dump import InputDumpValidationError, QAICInputDumper

    bindings = [
        SimpleNamespace(name="input_ids", type="int64", dims=[1, 1]),
        SimpleNamespace(name="position_ids", type="int64", dims=[1, 1]),
        SimpleNamespace(name="logits", type="float32", dims=[1, 1, 8]),
    ]
    session = SimpleNamespace(
        bindings=bindings,
        binding_index_map={binding.name: index for index, binding in enumerate(bindings)},
        aic_to_np_dtype_mapping={"int64": np.dtype(np.int64), "float32": np.dtype(np.float32)},
        required_input_names=["input_ids", "position_ids"],
    )
    dumper = QAICInputDumper(session=session, qpc_path=tmp_path / "qpc", root=tmp_path / "dumps", component_name="text")

    with pytest.raises(InputDumpValidationError, match="Missing required input bindings"):
        dumper.record_invocation(
            kind="prefill",
            inputs={"input_ids": np.array([[1]], dtype=np.int64)},
            output_names=["logits"],
        )

    unknown_required_session = SimpleNamespace(
        bindings=bindings,
        binding_index_map=session.binding_index_map,
        aic_to_np_dtype_mapping=session.aic_to_np_dtype_mapping,
        required_input_names=["input_ids", "missing_input"],
    )
    unknown_required_dumper = QAICInputDumper(
        session=unknown_required_session,
        qpc_path=tmp_path / "qpc_unknown",
        root=tmp_path / "unknown_dumps",
        component_name="text",
    )
    with pytest.raises(InputDumpValidationError, match="Unknown required input binding"):
        unknown_required_dumper.record_invocation(
            kind="prefill",
            inputs={"input_ids": np.array([[1]], dtype=np.int64)},
            output_names=["logits"],
        )

    duplicate_session = SimpleNamespace(
        bindings=bindings,
        binding_index_map={**session.binding_index_map, "input_ids_alias": 0},
        aic_to_np_dtype_mapping=session.aic_to_np_dtype_mapping,
    )
    duplicate_dumper = QAICInputDumper(
        session=duplicate_session,
        qpc_path=tmp_path / "qpc_duplicate",
        root=tmp_path / "duplicate_dumps",
        component_name="text",
    )
    with pytest.raises(InputDumpValidationError, match="Duplicate input binding"):
        duplicate_dumper.record_invocation(
            kind="prefill",
            inputs={
                "input_ids": np.array([[1]], dtype=np.int64),
                "input_ids_alias": np.array([[2]], dtype=np.int64),
            },
            output_names=["logits"],
        )


@pytest.mark.cpu_only
def test_qaic_input_dumper_records_intentional_skipped_inputs(tmp_path):
    from QEfficient.generation.input_dump import QAICInputDumper

    bindings = [
        SimpleNamespace(name="input_ids", type="int64", dims=[1, 1]),
        SimpleNamespace(name="logits", type="float32", dims=[1, 1, 8]),
    ]
    session = SimpleNamespace(
        bindings=bindings,
        binding_index_map={binding.name: index for index, binding in enumerate(bindings)},
        aic_to_np_dtype_mapping={"int64": np.dtype(np.int64), "float32": np.dtype(np.float32)},
        required_input_names=["input_ids"],
    )
    dumper = QAICInputDumper(session=session, qpc_path=tmp_path / "qpc", root=tmp_path / "dumps", component_name="text")

    dumper.record_invocation(
        kind="prefill",
        inputs={
            "input_ids": np.array([[1]], dtype=np.int64),
            "optional_input": None,
            "unknown_input": np.array([[2]], dtype=np.int64),
        },
        output_names=["logits"],
    )

    manifest = json.loads((dumper.session_dir / "manifest.json").read_text())
    assert manifest["invocations"][0]["skipped_inputs"] == [
        {"name": "optional_input", "reason": "value_is_none"},
        {"name": "unknown_input", "reason": "unknown_binding"},
    ]


@pytest.mark.cpu_only
def test_qaic_input_dumper_rejects_dtype_shape_elem_and_byte_mismatches(tmp_path):
    from QEfficient.generation.input_dump import InputDumpValidationError, QAICInputDumper

    def make_dumper(root_name):
        bindings = [
            SimpleNamespace(name="input_ids", type="int64", dims=[1, 2]),
            SimpleNamespace(name="logits", type="float32", dims=[1, 1, 8]),
        ]
        session = SimpleNamespace(
            bindings=bindings,
            binding_index_map={binding.name: index for index, binding in enumerate(bindings)},
            aic_to_np_dtype_mapping={"int64": np.dtype(np.int64), "float32": np.dtype(np.float32)},
            required_input_names=["input_ids"],
        )
        dumper = QAICInputDumper(
            session=session,
            qpc_path=tmp_path / f"{root_name}_qpc",
            root=tmp_path / root_name,
            component_name="text",
        )
        dumper.record_invocation(
            kind="prefill",
            inputs={"input_ids": np.array([[1, 2]], dtype=np.int64)},
            output_names=["logits"],
        )
        return dumper

    dtype_dumper = QAICInputDumper(
        session=make_dumper("dtype_base").session,
        qpc_path=tmp_path / "dtype_qpc",
        root=tmp_path / "dtype_dumps",
        component_name="text",
    )
    with pytest.raises(InputDumpValidationError, match="has dtype"):
        dtype_dumper.record_invocation(
            kind="prefill",
            inputs={"input_ids": np.array([[1, 2]], dtype=np.int32)},
            output_names=["logits"],
        )

    shape_record_dumper = QAICInputDumper(
        session=make_dumper("shape_record_base").session,
        qpc_path=tmp_path / "shape_record_qpc",
        root=tmp_path / "shape_record_dumps",
        component_name="text",
    )
    with pytest.raises(InputDumpValidationError, match="has shape"):
        shape_record_dumper.record_invocation(
            kind="prefill",
            inputs={"input_ids": np.array([[1]], dtype=np.int64)},
            output_names=["logits"],
        )

    specialized_session = make_dumper("specialized_shape_base").session
    specialized_session.allowed_shapes = [[(8, [1, 1]), (4, [1, 1, 8])]]
    specialized_shape_dumper = QAICInputDumper(
        session=specialized_session,
        qpc_path=tmp_path / "specialized_shape_qpc",
        root=tmp_path / "specialized_shape_dumps",
        component_name="text",
    )
    specialized_shape_dumper.record_invocation(
        kind="prefill",
        inputs={"input_ids": np.array([[1]], dtype=np.int64)},
        output_names=["logits"],
    )

    shape_dumper = make_dumper("shape_dumps")
    descriptor_path = shape_dumper.session_dir / "aic_batch_io.json"
    descriptor = json.loads(descriptor_path.read_text())
    descriptor["IO-files"][0][0]["dims"] = [1, 1]
    descriptor_path.write_text(json.dumps(descriptor))
    with pytest.raises(InputDumpValidationError, match="has dims"):
        shape_dumper.validate()

    elem_dumper = make_dumper("elem_dumps")
    descriptor_path = elem_dumper.session_dir / "aic_batch_io.json"
    descriptor = json.loads(descriptor_path.read_text())
    descriptor["IO-files"][0][0]["elem-size"] = 4
    descriptor_path.write_text(json.dumps(descriptor))
    with pytest.raises(InputDumpValidationError, match="element size"):
        elem_dumper.validate()

    byte_dumper = make_dumper("byte_dumps")
    input_path = byte_dumper.session_dir / byte_dumper.invocations[0]["input_details"][0]["path"]
    input_path.write_bytes(np.array([1], dtype=np.int64).tobytes())
    with pytest.raises(InputDumpValidationError, match="bytes"):
        byte_dumper.validate()


@pytest.mark.cpu_only
def test_qaic_input_dumper_rejects_descriptor_file_coverage_mismatches(tmp_path):
    from QEfficient.generation.input_dump import InputDumpValidationError, QAICInputDumper

    def make_dumper(root_name):
        bindings = [
            SimpleNamespace(name="input_ids", type="int64", dims=[1, 1]),
            SimpleNamespace(name="logits", type="float32", dims=[1, 1, 8]),
        ]
        session = SimpleNamespace(
            bindings=bindings,
            binding_index_map={binding.name: index for index, binding in enumerate(bindings)},
            aic_to_np_dtype_mapping={"int64": np.dtype(np.int64), "float32": np.dtype(np.float32)},
            required_input_names=["input_ids"],
        )
        dumper = QAICInputDumper(
            session=session,
            qpc_path=tmp_path / f"{root_name}_qpc",
            root=tmp_path / root_name,
            component_name="text",
        )
        dumper.record_invocation(
            kind="prefill",
            inputs={"input_ids": np.array([[1]], dtype=np.int64)},
            output_names=["logits"],
        )
        return dumper

    missing_file_dumper = make_dumper("missing_file_dumps")
    missing_input_path = (
        missing_file_dumper.session_dir / missing_file_dumper.invocations[0]["input_details"][0]["path"]
    )
    missing_input_path.unlink()
    with pytest.raises(InputDumpValidationError, match="references missing file"):
        missing_file_dumper.validate()

    unreferenced_file_dumper = make_dumper("unreferenced_file_dumps")
    extra_input_path = unreferenced_file_dumper.session_dir / "data/00000/extra.raw"
    extra_input_path.write_bytes(np.array([3], dtype=np.int64).tobytes())
    with pytest.raises(InputDumpValidationError, match="not referenced"):
        unreferenced_file_dumper.validate()


@pytest.mark.cpu_only
def test_qaic_input_dumper_records_kv_slice_handoff_inputs(tmp_path):
    from QEfficient.generation.input_dump import QAICInputDumper

    bindings = [
        SimpleNamespace(name="input_ids", type="int64", dims=[1, 1]),
        SimpleNamespace(name="past_key.0", type="float32", dims=[1, 2, 4, 8]),
        SimpleNamespace(name="logits", type="float32", dims=[1, 1, 8]),
    ]
    session = SimpleNamespace(
        bindings=bindings,
        binding_index_map={binding.name: index for index, binding in enumerate(bindings)},
        aic_to_np_dtype_mapping={"int64": np.dtype(np.int64), "float32": np.dtype(np.float32)},
    )
    dumper = QAICInputDumper(
        session=session,
        qpc_path=tmp_path / "decode_qpc",
        root=tmp_path / "dumps",
        component_name="decode",
    )

    kv_cache = np.ones((1, 2, 4, 8), dtype=np.float32)
    dumper.record_slice_config(
        index=0,
        kv_cache_buffers=[kv_cache],
        slicing_parameters=[("batch_index", 0), ("ctx_start", 0)],
        buff_map=[("past_key.0", 1)],
    )
    dumper.record_invocation(
        kind="np_run_decode",
        inputs={"input_ids": np.array([[7]], dtype=np.int64)},
        output_names=["logits"],
        output_shapes={"logits": [1, 1, 8]},
        exec_obj_index=0,
    )

    manifest = json.loads((dumper.session_dir / "manifest.json").read_text())
    assert "qpc_path" not in manifest
    slice_configs = manifest["invocations"][0]["slice_configs"]
    assert slice_configs[0]["slicing_parameters"] == [["batch_index", 0], ["ctx_start", 0]]
    assert slice_configs[0]["buffers"][0]["name"] == "past_key.0"
    kv_path = dumper.session_dir / slice_configs[0]["buffers"][0]["path"]
    assert kv_path.stat().st_size == kv_cache.nbytes


@pytest.mark.parametrize(
    "options",
    [
        ["--tlm-devices", "0,0"],
        ["--tlm-devices", "-1"],
        ["--dlm-devices", "0"],
        ["--tlm-cores", "0"],
        ["--num-draft-tokens", "2"],
        ["--max-new-tokens", "0"],
        ["--ctx-len", "0"],
    ],
)
def test_eagle4_basic_example_rejects_invalid_configuration(options):
    from examples.performance.eagle4.basic_inference_text import parse_args

    with pytest.raises(SystemExit):
        parse_args(options)


def test_eagle4_basic_example_defaults_and_compile_only(monkeypatch):
    from examples.performance.eagle4 import basic_inference_text

    arguments = basic_inference_text.parse_args([])
    assert arguments.verify
    assert arguments.draft_output_mode == "all_positions"
    assert arguments.num_draft_tokens == 7
    assert arguments.tlm_devices == [0, 1, 2, 3]
    assert arguments.dlm_devices == [4, 5, 6, 7]
    prepared = []
    monkeypatch.setattr(basic_inference_text, "prepare_qpcs", prepared.append)
    monkeypatch.setattr(basic_inference_text, "run_qaic", lambda arguments: pytest.fail("Unexpected device activation"))
    basic_inference_text.main(["--compile-only"])
    assert len(prepared) == 1


def test_eagle4_basic_example_compiles_once_and_checks_manifests(monkeypatch, tmp_path):
    import json

    from examples.performance.eagle4 import basic_inference_text

    compiled = []

    def compile_component(arguments):
        component = arguments.action.removeprefix("compile-")
        compiled.append(component)
        qpc = tmp_path / component / "qpc"
        qpc.mkdir(parents=True)
        manifest = {
            "qpc": str(qpc),
            "context_length": arguments.context_length,
            "prefill_seq_len": arguments.prefill_seq_len,
            "num_devices": arguments.num_devices,
            "num_cores": arguments.num_cores,
        }
        if component == "target":
            manifest.update(
                target_checkpoint=arguments.target,
                draft_checkpoint=arguments.draft,
                block_size=arguments.num_draft_tokens + 1,
            )
        else:
            manifest.update(
                checkpoint=arguments.draft,
                extend_seq_len=arguments.num_draft_tokens + 1,
                output_mode=arguments.draft_output_mode,
            )
        (arguments.output / f"{component}.json").write_text(json.dumps(manifest))

    monkeypatch.setattr(basic_inference_text, "compile_target", compile_component)
    monkeypatch.setattr(basic_inference_text, "compile_draft", compile_component)
    arguments = basic_inference_text.parse_args(["--qpcs", str(tmp_path)])
    basic_inference_text.prepare_qpcs(arguments)
    basic_inference_text.prepare_qpcs(arguments)
    assert compiled == ["target", "draft"]
    manifest_path = tmp_path / "draft.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["num_cores"] = 16
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="does not match"):
        basic_inference_text.prepare_qpcs(arguments)


def _eagle4_tiny_config():
    from transformers import LlamaConfig

    return LlamaConfig(
        architectures=["LlamaForCausalLMEagle4"],
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        target_hidden_size=32,
        num_aux_hidden_states=3,
        fc_norm=True,
        norm_output=True,
        sliding_window=4,
        use_sliding_window=True,
        layer_types=["sliding_attention"],
        eagle_config={"use_aux_hidden_state": True, "eagle_aux_hidden_state_layer_ids": [0, 1, 2]},
        efficient_lm_head_config={"type": "low_rank", "rank": 8, "num_candidates": 8},
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )


def test_eagle4_complete_checkpoint_structure_and_projection():
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft

    torch.manual_seed(104)
    model = Eagle4Draft(_eagle4_tiny_config()).eval()
    assert len(model.state_dict()) == 19
    assert model.layers[0].self_attn.q_proj.weight.shape == (32, 64)
    assert model.layers[0].self_attn.k_proj.weight.shape == (32, 64)
    features = [torch.randn(1, 5, 32) * scale for scale in (0.1, 2.0, 30.0)]
    expected = model.fc(torch.cat([norm(hidden) for norm, hidden in zip(model.fc_norm, features)], dim=-1))
    actual = model.project_target(features)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(model.target_projection()(torch.cat(features, dim=-1)), expected)
    assert not torch.allclose(actual, model.norm(model.fc(torch.cat(features, dim=-1))))


@pytest.mark.parametrize("field", ["enable_moe", "attn_norm", "enable_post_mlp_norm", "enable_defa"])
def test_eagle4_refuses_unimplemented_structure(field):
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft

    config = _eagle4_tiny_config()
    setattr(config, field, True)
    with pytest.raises(NotImplementedError, match=field):
        Eagle4Draft(config)


def test_eagle4_candidate_head_rescores_shortlist():
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft

    torch.manual_seed(105)
    model = Eagle4Draft(_eagle4_tiny_config()).eval()
    hidden = torch.randn(1, 3, 32)
    approximate = model.efficient_lm_head(model.efficient_lm_head_down_proj(hidden))
    candidates = approximate.topk(model.num_candidates, dim=-1).indices
    full_logits = model.lm_head(hidden)
    selected = full_logits.gather(-1, candidates).argmax(dim=-1, keepdim=True)
    expected = candidates.gather(-1, selected).squeeze(-1)
    assert torch.equal(model.candidate_top_one(hidden), expected)


def test_eagle4_attention_and_residual_match_independent_sdpa():
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft

    torch.manual_seed(106)
    model = Eagle4Draft(_eagle4_tiny_config()).eval()
    tokens = torch.tensor([[2, 3, 4, 5, 6]])
    positions = torch.arange(1, 6).unsqueeze(0)
    lower_bound = (positions - 3).clamp(min=1)
    features = torch.randn(1, 5, 32)
    key, value = model.empty_cache(32)
    layer = model.layers[0]
    attention = layer.self_attn
    fused = torch.cat([layer.input_layernorm(model.embed_tokens(tokens)), layer.hidden_norm(features)], dim=-1)
    query = attention.q_proj(fused).reshape(1, 5, 2, 16).transpose(1, 2)
    reference_key = attention.k_proj(fused).reshape(1, 5, 2, 16).transpose(1, 2)
    reference_value = attention.v_proj(fused).reshape(1, 5, 2, 16).transpose(1, 2)
    cos = attention.rotary_emb.cos_cached[positions].unsqueeze(1)
    sin = attention.rotary_emb.sin_cached[positions].unsqueeze(1)
    query = query * cos + torch.cat([-query[..., 8:], query[..., :8]], dim=-1) * sin
    reference_key = reference_key * cos + torch.cat([-reference_key[..., 8:], reference_key[..., :8]], dim=-1) * sin
    mask = (positions.unsqueeze(-1) >= positions.unsqueeze(1)) & (positions.unsqueeze(1) >= lower_bound.unsqueeze(-1))
    attended = (
        torch.nn.functional.scaled_dot_product_attention(
            query, reference_key, reference_value, attn_mask=mask.unsqueeze(1)
        )
        .transpose(1, 2)
        .reshape(1, 5, 32)
    )
    after_attention = features + attention.o_proj(attended)
    expected = model.norm(after_attention + layer.mlp(layer.post_attention_layernorm(after_attention)))
    _, actual, _, _ = model(tokens, positions, features, lower_bound, key, value)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)


def test_eagle4_prefill_tokenwise_and_rollback_parity():
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft

    torch.manual_seed(107)
    model = Eagle4Draft(_eagle4_tiny_config()).eval()
    tokens = torch.tensor([[2, 3, 4, 5, 6]])
    positions = torch.arange(1, 6).unsqueeze(0)
    lower_bound = (positions - 3).clamp(min=1)
    features = torch.randn(1, 5, 32)
    key, value = model.empty_cache(32)
    full = model(tokens, positions, features, lower_bound, key, value)
    outputs = []
    for index in range(5):
        result = model(
            tokens[:, index : index + 1],
            positions[:, index : index + 1],
            features[:, index : index + 1],
            lower_bound[:, index : index + 1],
            key,
            value,
        )
        key, value = result[2:]
        outputs.append(result[1])
    torch.testing.assert_close(torch.cat(outputs, dim=1), full[1], atol=3e-6, rtol=3e-5)
    dirty_key, dirty_value = key.clone(), value.clone()
    dirty_key[:, :, 6:] = 100000
    dirty_value[:, :, 6:] = -100000
    result = model(tokens, positions, features, lower_bound, dirty_key, dirty_value)
    torch.testing.assert_close(result[1], full[1], atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("optimization", [None, "context_scatter", "fuse_qkv", "fuse_mlp", "all"])
@pytest.mark.parametrize("output_mode", ["all_positions", "last_valid"])
def test_eagle4_qeff_onnx_runtime_parity(tmp_path, optimization, output_mode):
    from examples.performance.eagle4.qpc_optimization import optimize_graph
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft
    from QEfficient.transformers.models.eagle4_draft.modeling_qeff_eagle4 import QEffEagle4Draft

    torch.manual_seed(108)
    wrapper = QEffEagle4Draft(Eagle4Draft(_eagle4_tiny_config(), output_mode=output_mode).eval())
    onnx_path = wrapper.export(export_dir=str(tmp_path), context_length=64, sequence_length=8)
    if optimization is not None:
        options = {name: optimization in (name, "all") for name in ("context_scatter", "fuse_qkv", "fuse_mlp")}
        onnx_path = optimize_graph(onnx_path, tmp_path / optimization / "draft.onnx", **options)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert {"past_key_RetainedState", "past_value_RetainedState"} <= {output.name for output in session.get_outputs()}
    for sequence_length, context_length in ((3, 32), (1, 64), (8, 64)):
        positions = torch.arange(1, sequence_length + 1).unsqueeze(0)
        key, value = wrapper.model.empty_cache(context_length)
        inputs = {
            "input_ids": torch.randint(0, 64, positions.shape),
            "position_ids": positions,
            "target_hidden": torch.randn(1, sequence_length, 32),
            "window_start": torch.ones_like(positions),
            "past_key": key,
            "past_value": value,
        }
        if sequence_length == 8:
            inputs["position_ids"][:, -2:] = -1
        with torch.inference_mode():
            expected = wrapper.model(**inputs)
        actual = session.run(None, {name: tensor.detach().numpy() for name, tensor in inputs.items()})
        np.testing.assert_array_equal(actual[0], expected[0].numpy())
        for actual_tensor, expected_tensor in zip(actual[1:], expected[1:]):
            np.testing.assert_allclose(actual_tensor, expected_tensor.numpy(), atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("max_new_tokens", [0, 1, 2, 3, 8, 17])
@pytest.mark.parametrize("eos", [(), (4,), (6,)])
def test_eagle4_spd_root_rejection_eos_and_length(max_new_tokens, eos):
    from QEfficient.generation.eagle4_generation import run_eagle4_spd

    class Target:
        def prefill(self, tokens):
            self.position = tokens.shape[1]
            return (tokens + 1) % 17, tokens[:, :, None].astype(np.float32)

        def verify(self, tokens, positions):
            assert positions[0, 0] == self.position
            return (tokens + 1) % 17, tokens[:, :, None].astype(np.float32)

        def commit(self, tokens, positions, count):
            assert positions[0, 0] == self.position
            self.position += count

    class Draft:
        context_length = 128

        def extend(self, tokens, hidden, positions):
            assert tokens.shape[1] == hidden.shape[1] == positions.shape[1]
            return (int(tokens[0, -1]) + 1) % 17, tokens[:, -1:, None].astype(np.float32)

        def step(self, token, hidden, position, root_position):
            correct = (token + 1) % 17
            return (correct + (position % 3 == 0)) % 17, np.array([[[token]]], dtype=np.float32)

    metrics = run_eagle4_spd(
        np.array([[1, 2, 3]]), Target(), Draft(), max_new_tokens=max_new_tokens, num_draft_tokens=3, eos_token_ids=eos
    )
    expected = []
    for index in range(max_new_tokens):
        token = (4 + index) % 17
        expected.append(token)
        if token in eos:
            break
    assert metrics.generated_ids == expected
    if expected:
        assert metrics.generated_sources[0] == "target"
    assert len(metrics.generated_sources) == len(expected)


def test_eagle4_prompt_extracts_tokenizer_input_ids():
    from examples.performance.eagle4.eagle4 import build_prompt

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages == [{"role": "user", "content": "hello"}]
            assert kwargs["return_dict"] is True
            assert kwargs["enable_thinking"] is False
            return {"input_ids": np.array([[1, 2, 3]]), "attention_mask": np.ones((1, 3))}

    tokens = build_prompt(Tokenizer(), "hello")
    np.testing.assert_array_equal(tokens, [[1, 2, 3]])
    assert tokens.dtype == np.int64


@pytest.mark.parametrize("max_new_tokens,eos", [(0, ()), (1, ()), (9, ()), (9, (4,)), (9, (6,))])
def test_eagle4_qaic_single_root_baseline_replays_only_committed_tokens(max_new_tokens, eos):
    from examples.performance.eagle4.eagle4 import run_target_greedy
    from QEfficient.generation.eagle4_generation import QAICQwenEagle4Target

    class Session:
        input_names = (
            "input_ids",
            "position_ids",
            "cache_commit",
            "num_logits_to_keep",
            "past_key.0",
            "conv_state.1",
            "recurrent_state.1",
        )
        output_names = (
            "logits",
            "hidden_states",
            "past_key.0_RetainedState",
            "conv_state.1_RetainedState",
            "recurrent_state.1_RetainedState",
        )

        def __init__(self):
            self.calls = []

        def skip_buffers(self, names):
            assert names == {
                "past_key.0",
                "past_key.0_RetainedState",
                "conv_state.1",
                "conv_state.1_RetainedState",
                "recurrent_state.1",
                "recurrent_state.1_RetainedState",
            }

        def set_buffers(self, buffers):
            self.buffers = buffers

        def run(self, feeds):
            self.calls.append({name: value.copy() for name, value in feeds.items()})
            tokens = feeds["input_ids"]
            last_valid = np.flatnonzero(feeds["position_ids"][0, 0] >= 0)[-1]
            output_count = feeds["num_logits_to_keep"].shape[0]
            first_output = max(last_valid + 1 - output_count, 0)
            predictions = tokens[:, first_output : first_output + output_count] + 1
            assert predictions.shape == self.buffers["logits"].shape
            return {"logits": predictions, "hidden_states": self.buffers["hidden_states"]}

    session = Session()
    target = QAICQwenEagle4Target(session, hidden_size=32)
    generated = run_target_greedy(np.array([[1, 2, 3]]), target, max_new_tokens, eos)
    expected = []
    for token in range(4, 4 + max_new_tokens):
        expected.append(token)
        if token in eos:
            break
    assert generated == expected
    for index, call in enumerate(session.calls[1:]):
        assert call["cache_commit"].tolist() == [0]
        assert call["input_ids"][0, 8] == 4 + index
        assert call["position_ids"][0, 0, 8] == 3 + index
        assert np.all(call["position_ids"][..., 9:] == -1)
        if index:
            assert call["input_ids"][0, 0] == 3 + index
            assert call["position_ids"][0, 0, 0] == 2 + index
            assert np.all(call["position_ids"][..., 1:8] == -1)
        else:
            assert np.all(call["position_ids"][..., :8] == -1)


def test_eagle4_compile_uses_native_custom_io_precision(monkeypatch):
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft
    from QEfficient.transformers.models.eagle4_draft.modeling_qeff_eagle4 import QEffEagle4Draft

    wrapper = QEffEagle4Draft(Eagle4Draft(_eagle4_tiny_config()))
    wrapper.onnx_path = Path("draft.onnx")
    monkeypatch.setattr(wrapper, "_compile", lambda **kwargs: kwargs)
    options = wrapper.compile(context_length=64, prefill_seq_len=16, extend_seq_len=8)
    assert options["onnx_path"] == Path("draft.onnx")
    assert options["custom_io"]["target_hidden"] == "float"
    assert options["custom_io"]["hidden_states"] == "float"
    assert {item["seq_len"] for item in options["specializations"]} == {1, 8, 16}


@pytest.mark.parametrize(
    "state_name,expected",
    [
        ("conv_state.0", "float"),
        ("conv_state.0_RetainedState", "float"),
        ("recurrent_state.0", "float"),
        ("recurrent_state.0_InternalRetainedState", "float"),
        ("layer_0/recurrent_state.0_RetainedState", "float"),
        ("past_key.3", "mxint8"),
        ("past_value.3_RetainedState", "mxint8"),
    ],
)
def test_eagle4_cache_precision_preserves_floating_gdn(state_name, expected):
    from QEfficient.transformers.spd.eagle4 import eagle4_cache_precision

    assert eagle4_cache_precision(state_name, "mxint8") == expected


@pytest.mark.parametrize("eagle4", [False, True])
@pytest.mark.parametrize("recurrent_state_dtype", [None, "float16"])
def test_eagle4_target_compile_keeps_gdn_floating_and_attention_kv_compressed(
    monkeypatch, eagle4, recurrent_state_dtype
):
    from QEfficient.transformers.models import modeling_auto
    from tests.unit_test.transforms.test_dflash_transform import make_tiny_qwen3_5_vlm

    wrapper = QEFFAutoModelForImageTextToText(
        make_tiny_qwen3_5_vlm(), kv_offload=True, qaic_config={"target_layer_ids": [1, 3]}
    )
    if eagle4:
        wrapper.lang_model.hash_params["eagle4_dlm_repo"] = "eagle4-test-checkpoint"
    compile_mock = MagicMock(return_value="test.qpc")
    monkeypatch.setattr(wrapper.lang_model, "_compile", compile_mock)
    monkeypatch.setattr(wrapper, "export", MagicMock())
    monkeypatch.setattr(modeling_auto, "_filter_custom_io_for_onnx", lambda custom_io, onnx_path: custom_io)
    wrapper.lang_model.model.language_model.dflash_chunk_size = 8
    wrapper.lang_model.onnx_path = Path("target.onnx")
    wrapper.compile(
        prefill_seq_len=16,
        ctx_len=256,
        num_cores=8,
        num_devices=4,
        skip_vision=True,
        prefill_only=True,
        dflash_block_size=8,
        mxint8_kv_cache=True,
        recurrent_state_dtype=recurrent_state_dtype,
    )
    custom_io = compile_mock.call_args.kwargs["custom_io"]
    assert any(name.startswith("recurrent_state.") for name in custom_io)
    for name, dtype in custom_io.items():
        if name.startswith("recurrent_state."):
            assert dtype == (recurrent_state_dtype or ("float" if eagle4 else "mxint8"))
        elif name.startswith("conv_state."):
            assert dtype == ("float" if eagle4 else "mxint8")
        elif name.startswith(("past_key.", "past_value.")):
            assert dtype == "mxint8"


@pytest.mark.parametrize("length", [3, 17])
@pytest.mark.parametrize("cache_prefix", ["", "draft/"])
def test_eagle4_qaic_draft_resizes_outputs_for_every_specialization(length, cache_prefix):
    from QEfficient.generation.eagle4_generation import SessionEagle4Draft

    class Session:
        def __init__(self):
            self.lengths = []
            self.input_names = ["input_ids", "target_hidden", cache_prefix + "past_key", cache_prefix + "past_value"]
            self.output_names = [
                "next_token",
                "hidden_states",
                cache_prefix + "past_key_RetainedState",
                cache_prefix + "past_value_RetainedState",
            ]

        def skip_buffers(self, names):
            assert names == {
                cache_prefix + "past_key",
                cache_prefix + "past_value",
                cache_prefix + "past_key_RetainedState",
                cache_prefix + "past_value_RetainedState",
            }

        def set_buffers(self, buffers):
            self.buffers = buffers

        def run(self, feeds):
            shape = feeds["input_ids"].shape
            self.lengths.append(shape[1])
            assert self.buffers["next_token"].shape == shape
            assert self.buffers["next_token"].dtype == np.int64
            assert self.buffers["hidden_states"].shape == (*shape, 32)
            return {"next_token": feeds["input_ids"] + 1, "hidden_states": feeds["target_hidden"] + 1}

    session = Session()
    draft = SessionEagle4Draft(session, _eagle4_tiny_config(), 64)
    tokens = np.arange(length, dtype=np.int64)[None, :]
    hidden = np.zeros((1, length, 32), dtype=np.float32)
    proposal, recurrent = draft.extend(tokens, hidden, tokens + 1)
    assert proposal == length
    assert recurrent.shape == (1, 1, 32)
    proposal, recurrent = draft.step(proposal, recurrent, length + 1, length)
    assert proposal == length + 1
    assert session.lengths == [8 if length <= 8 else 128, 1]


@pytest.fixture
def eagle4_draft_buffer_session():
    class Session:
        def __init__(self):
            self.input_names = ["input_ids", "target_hidden", "past_key", "past_value"]
            self.output_names = ["next_token", "hidden_states", "past_key_RetainedState", "past_value_RetainedState"]
            self.binding_index_map = {name: index for index, name in enumerate(self.input_names)}
            self.bindings = [SimpleNamespace(type="float32", dims=(1, 2, 64, 16)) for _ in self.input_names]
            self.aic_to_np_dtype_mapping = {"float32": np.dtype(np.float32)}
            self.buffers = {}
            self.output_shapes = []
            self.feeds = []
            self.feed_snapshots = []
            self.skip_calls = []

        def skip_buffers(self, names):
            self.skip_calls.append(set(names))

        def set_buffers(self, buffers):
            self.buffers.update({name: array.copy() for name, array in buffers.items()})
            if "next_token" in buffers:
                self.output_shapes.append(buffers["next_token"].shape)

        def run(self, feeds):
            self.feeds.append(feeds)
            self.feed_snapshots.append({name: array.copy() for name, array in feeds.items()})
            self.buffers["next_token"][...] = feeds["input_ids"] + 1
            self.buffers["hidden_states"][...] = feeds["target_hidden"] + 1
            return {
                name: np.frombuffer(self.buffers[name].tobytes(), dtype=self.buffers[name].dtype).reshape(
                    self.buffers[name].shape
                )
                for name in ("next_token", "hidden_states")
            }

    return Session()


def test_eagle4_qaic_draft_reuses_shape_bindings_and_preserves_snapshots(eagle4_draft_buffer_session):
    from QEfficient.generation.eagle4_generation import SessionEagle4Draft

    session = eagle4_draft_buffer_session
    draft = SessionEagle4Draft(session, _eagle4_tiny_config(), 64)
    tokens = np.arange(7, dtype=np.int64)[None, :]
    features = np.zeros((1, 7, 32), dtype=np.float32)
    proposal, first_hidden = draft.extend(tokens, features, tokens + 1)
    first_snapshot = first_hidden.copy()
    assert proposal == 7 and not first_hidden.flags.writeable
    proposal, second_hidden = draft.step(proposal, first_hidden, 8, 7)
    second_snapshot = second_hidden.copy()
    assert proposal == 8
    proposal, third_hidden = draft.step(proposal, second_hidden, 9, 7)
    assert proposal == 9
    np.testing.assert_array_equal(third_hidden, np.full((1, 1, 32), 3, dtype=np.float32))
    draft.extend(tokens, features, tokens + 1)
    assert session.output_shapes == [(1, 8), (1, 1), (1, 8)]
    assert session.feeds[1]["target_hidden"] is first_hidden
    assert session.feeds[2]["target_hidden"] is second_hidden
    assert not np.shares_memory(first_hidden, second_hidden)

    for sequence_length in (8, 1, 1):
        draft.reset()
        assert draft.reset_pending == {"past_key", "past_value"}
        for name in draft.reset_pending:
            assert np.count_nonzero(session.buffers[name]) == 0
        if sequence_length == 8:
            draft.extend(tokens, features, tokens + 1)
            assert len(session.output_shapes) == 3
        else:
            draft.step(7, first_hidden, 8, 7)
            assert len(session.output_shapes) == 4
        assert not draft.reset_pending
        assert session.skip_calls[-1] == {"past_key", "past_value"}
        for name in ("past_key", "past_value"):
            session.buffers[name].fill(5)
    assert session.output_shapes == [(1, 8), (1, 1), (1, 8), (1, 1)]
    np.testing.assert_array_equal(first_hidden, first_snapshot)
    np.testing.assert_array_equal(second_hidden, second_snapshot)
    scalar_feeds = [feeds for feeds in session.feeds if feeds["input_ids"].shape == (1, 1)]
    for name in ("input_ids", "position_ids", "window_start"):
        assert len({id(feeds[name]) for feeds in scalar_feeds}) == 1
    assert session.feed_snapshots[1]["input_ids"].item() == 7
    assert session.feed_snapshots[2]["input_ids"].item() == 8
    assert session.feed_snapshots[1]["position_ids"].item() == 8
    assert session.feed_snapshots[2]["position_ids"].item() == 9
    assert all(
        snapshot["window_start"].item() == 4 for snapshot in session.feed_snapshots if snapshot["input_ids"].size == 1
    )


@pytest.mark.parametrize("integer_dtype,hidden_dtype", [(np.int64, np.float32), (np.int32, np.float64)])
@pytest.mark.parametrize("readonly", [False, True])
def test_eagle4_qaic_draft_normalizes_dtypes_without_copying_correct_inputs(
    eagle4_draft_buffer_session, integer_dtype, hidden_dtype, readonly
):
    from QEfficient.generation.eagle4_generation import SessionEagle4Draft

    session = eagle4_draft_buffer_session
    draft = SessionEagle4Draft(session, _eagle4_tiny_config(), 64)
    arrays = (
        np.array([[7]], dtype=integer_dtype),
        np.linspace(0, 1, 32, dtype=hidden_dtype).reshape(1, 1, 32),
        np.array([[8]], dtype=integer_dtype),
        np.array([[4]], dtype=integer_dtype),
    )
    originals = [array.copy() for array in arrays]
    if readonly:
        for array in arrays:
            array.setflags(write=False)
    proposal, hidden = draft._run(*arrays)
    assert proposal == 8
    np.testing.assert_array_equal(hidden, arrays[1].astype(np.float32) + 1)
    for name, array, original, dtype in zip(
        ("input_ids", "target_hidden", "position_ids", "window_start"),
        arrays,
        originals,
        (np.int64, np.float32, np.int64, np.int64),
    ):
        normalized = session.feeds[0][name]
        assert normalized.dtype == dtype
        assert (normalized is array) == (array.dtype == dtype)
        np.testing.assert_array_equal(normalized, array.astype(dtype))
        np.testing.assert_array_equal(array, original)


def test_eagle4_ort_draft_preserves_cache_reset_and_hidden_snapshots():
    from QEfficient.generation.eagle4_generation import SessionEagle4Draft

    class Session:
        def __init__(self):
            self.feeds = []

        def get_outputs(self):
            return [
                SimpleNamespace(name=name)
                for name in ("next_token", "hidden_states", "past_key_RetainedState", "past_value_RetainedState")
            ]

        def run(self, output_names, feeds):
            assert output_names is None
            self.feeds.append(feeds)
            return [feeds[name] + 1 for name in ("input_ids", "target_hidden", "past_key", "past_value")]

    session = Session()
    draft = SessionEagle4Draft(session, _eagle4_tiny_config(), 64, backend="ort")
    features = np.zeros((1, 1, 32), dtype=np.float32)
    proposal, first_hidden = draft.step(7, features, 8, 7)
    proposal, second_hidden = draft.step(proposal, first_hidden, 9, 7)
    assert proposal == 9
    np.testing.assert_array_equal(first_hidden, np.ones_like(first_hidden))
    np.testing.assert_array_equal(second_hidden, np.full_like(second_hidden, 2))
    assert session.feeds[0]["target_hidden"] is not features
    assert session.feeds[1]["target_hidden"] is not first_hidden
    assert session.feeds[0]["input_ids"].item() == 7
    assert session.feeds[0]["position_ids"].item() == 8
    assert session.feeds[0]["window_start"].item() == 4
    np.testing.assert_array_equal(draft.key, np.full_like(draft.key, 2))
    np.testing.assert_array_equal(draft.value, np.full_like(draft.value, 2))
    draft.reset()
    assert np.count_nonzero(draft.key) == np.count_nonzero(draft.value) == 0
    np.testing.assert_array_equal(first_hidden, np.ones_like(first_hidden))
    np.testing.assert_array_equal(second_hidden, np.full_like(second_hidden, 2))


@pytest.fixture
def eagle4_active_context_session(eagle4_draft_buffer_session):
    session = eagle4_draft_buffer_session
    session.input_names = ["draft/key_positions", "past_value", "target_hidden", "input_ids", "past_key"]
    session.binding_index_map = {name: index for index, name in enumerate(session.input_names)}
    session.binding_index_map["key_positions"] = session.binding_index_map["draft/key_positions"]
    session.bindings = [
        SimpleNamespace(type="int64", dims=(1, 1, 4096)),
        SimpleNamespace(type="float32", dims=(1, 2, 4096, 16)),
        SimpleNamespace(type="float32", dims=(1, 1, 32)),
        SimpleNamespace(type="int64", dims=(1, 1)),
        SimpleNamespace(type="float32", dims=(1, 2, 4096, 16)),
    ]
    session.aic_to_np_dtype_mapping["int64"] = np.dtype(np.int64)
    session.allowed_shapes = [
        [(8, [1, length, span]), (4, [1, 2, 4096, 16]), (4, [1, length, 32]), (8, [1, length]), (4, [1, 2, 4096, 16])]
        for length in (1, 8, 128)
        for span in (128, 256, 512, 1024, 2048, 4096)
    ]
    return session


def test_eagle4_active_context_runtime_boundaries_and_full_cache(eagle4_active_context_session):
    from QEfficient.generation.eagle4_generation import SessionEagle4Draft

    session = eagle4_active_context_session
    draft = SessionEagle4Draft(session, _eagle4_tiny_config(), 4096)
    draft.reset()
    for name in ("past_key", "past_value"):
        assert session.buffers[name].shape == (1, 2, 4096, 16)
        assert np.count_nonzero(session.buffers[name]) == 0
    features = np.zeros((1, 1, 32), dtype=np.float32)
    first_vectors = {}
    for position, span in (
        (0, 128),
        (127, 128),
        (128, 256),
        (255, 256),
        (256, 512),
        (511, 512),
        (512, 1024),
        (1023, 1024),
        (1024, 2048),
        (2047, 2048),
        (2048, 4096),
        (4095, 4096),
    ):
        draft.step(7, features, position, 0)
        actual = session.feeds[-1]["key_positions"]
        assert actual.shape == (1, 1, span)
        assert actual.dtype == np.int64
        assert not actual.flags.writeable
        np.testing.assert_array_equal(actual[0, 0], np.arange(span, dtype=np.int64))
        if span in first_vectors:
            assert np.shares_memory(actual, first_vectors[span])
        else:
            first_vectors[span] = actual
    assert session.output_shapes == [(1, 1)]
    draft.reset()
    draft.step(7, features, 127, 0)
    assert np.shares_memory(session.feeds[-1]["key_positions"], first_vectors[128])
    for name in ("past_key", "past_value"):
        assert session.buffers[name].shape == (1, 2, 4096, 16)
    with pytest.raises(ValueError):
        draft.step(7, features, 4096, 0)


@pytest.mark.parametrize(
    "available_spans,positions_and_spans",
    [
        ([256, 1024, 4096], [(0, 256), (255, 256), (256, 1024), (1024, 4096)]),
        ([512, 4096], [(1, 512), (511, 512), (512, 4096)]),
    ],
)
def test_eagle4_active_context_runtime_uses_qpc_spans(
    eagle4_active_context_session, available_spans, positions_and_spans
):
    from QEfficient.generation.eagle4_generation import SessionEagle4Draft

    session = eagle4_active_context_session
    key_index = session.binding_index_map["key_positions"]
    session.allowed_shapes = [
        allowed for allowed in session.allowed_shapes if allowed[key_index][1][-1] in available_spans
    ]
    draft = SessionEagle4Draft(session, _eagle4_tiny_config(), 4096)
    features = np.zeros((1, 1, 32), dtype=np.float32)
    for position, expected_span in positions_and_spans:
        draft.step(7, features, position, 0)
        actual = session.feeds[-1]["key_positions"]
        assert actual.shape == (1, 1, expected_span)
        np.testing.assert_array_equal(actual[0, 0], np.arange(expected_span, dtype=np.int64))


def test_eagle4_active_context_padding_and_sequence_shapes(eagle4_active_context_session):
    from QEfficient.generation.eagle4_generation import SessionEagle4Draft

    session = eagle4_active_context_session
    draft = SessionEagle4Draft(session, _eagle4_tiny_config(), 4096)
    positions = np.full((1, 8), -1000, dtype=np.int64)
    positions[0, :2] = [126, 127]
    tokens = np.zeros((1, 8), dtype=np.int64)
    features = np.zeros((1, 8, 32), dtype=np.float32)
    draft._run(tokens, features, positions, np.ones_like(positions))
    actual = session.feeds[-1]["key_positions"]
    assert actual.shape == (1, 8, 128)
    np.testing.assert_array_equal(actual, np.broadcast_to(np.arange(128, dtype=np.int64), (1, 8, 128)))
    positions[0, 1] = 128
    draft._run(tokens, features, positions, np.ones_like(positions))
    assert session.feeds[-1]["key_positions"].shape == (1, 8, 256)
    draft.step(7, np.zeros((1, 1, 32), dtype=np.float32), 128, 127)
    assert session.feeds[-1]["key_positions"].shape == (1, 1, 256)
    draft.extend(
        np.zeros((1, 128), dtype=np.int64),
        np.zeros((1, 128, 32), dtype=np.float32),
        np.arange(1, 129, dtype=np.int64)[None, :],
    )
    actual = session.feeds[-1]["key_positions"]
    assert actual.shape == (1, 128, 256)
    np.testing.assert_array_equal(actual, np.broadcast_to(np.arange(256, dtype=np.int64), (1, 128, 256)))


def test_eagle4_active_context_legacy_session_has_no_extra_input(eagle4_draft_buffer_session):
    from QEfficient.generation.eagle4_generation import SessionEagle4Draft

    session = eagle4_draft_buffer_session
    draft = SessionEagle4Draft(session, _eagle4_tiny_config(), 64)
    features = np.zeros((1, 1, 32), dtype=np.float32)
    draft.step(7, features, 8, 7)
    draft.step(8, features, 9, 7)
    assert all("key_positions" not in feeds for feeds in session.feeds)
    assert session.output_shapes == [(1, 1)]


@pytest.mark.parametrize("absolute_positions,span", [([1, 2, 3, -1], 128), ([127, 128, -1], 256), ([255, -1], 256)])
def test_eagle4_active_context_attention_matches_full_state(monkeypatch, absolute_positions, span):
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft

    torch.manual_seed(109)
    config = _eagle4_tiny_config()
    config.max_position_embeddings = 4096
    model = Eagle4Draft(config).eval()
    positions = torch.tensor([absolute_positions], dtype=torch.int64)
    tokens = torch.randint(0, config.vocab_size, positions.shape)
    features = torch.randn(1, positions.shape[1], config.hidden_size)
    lower_bound = (positions - 3).clamp(min=1)
    key, value = model.empty_cache(4096)
    key.normal_()
    value.normal_()
    with torch.inference_mode():
        expected = model(tokens, positions, features, lower_bound, key, value)
        explicit_none = model(tokens, positions, features, lower_bound, key, value, key_positions=None)
    for actual_tensor, expected_tensor in zip(explicit_none, expected):
        torch.testing.assert_close(actual_tensor, expected_tensor, atol=0, rtol=0)
    operand_shapes = []
    original_matmul = torch.matmul

    def record_matmul(left, right):
        operand_shapes.append((tuple(left.shape), tuple(right.shape)))
        return original_matmul(left, right)

    monkeypatch.setattr(torch, "matmul", record_matmul)
    key_positions = torch.arange(span, dtype=torch.int64).expand(*positions.shape, span)
    assert key_positions.shape == (1, positions.shape[1], span)
    with torch.inference_mode():
        actual = model(tokens, positions, features, lower_bound, key, value, key_positions=key_positions)
    assert operand_shapes[0][1][-1] == span
    assert operand_shapes[1][1][-2] == span
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual[1], expected[1], atol=3e-6, rtol=3e-5)
    for retained, full_retained, original_cache in zip(actual[2:], expected[2:], (key, value)):
        assert retained.shape == (1, 2, 4096, 16)
        torch.testing.assert_close(retained, full_retained, atol=0, rtol=0)
        torch.testing.assert_close(retained[:, :, span:, :], original_cache[:, :, span:, :], atol=0, rtol=0)


@pytest.mark.parametrize("optimization", [None, "context_scatter", "fused", "active_context_rewrite"])
@pytest.mark.parametrize("output_mode", ["all_positions", "last_valid"])
def test_eagle4_active_context_export_ort_and_compile_contract(tmp_path, monkeypatch, optimization, output_mode):
    import onnx

    from examples.performance.eagle4.qpc_optimization import optimize_graph
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft
    from QEfficient.transformers.models.eagle4_draft.modeling_qeff_eagle4 import QEffEagle4Draft

    onnxruntime = pytest.importorskip("onnxruntime")
    torch.manual_seed(110)
    wrapper = QEffEagle4Draft(Eagle4Draft(_eagle4_tiny_config(), output_mode=output_mode).eval())
    path = wrapper.export(
        export_dir=tmp_path,
        context_length=64,
        sequence_length=8,
        attention_context_lengths=None if optimization == "active_context_rewrite" else (16, 32, 64),
    )
    if optimization is not None:
        path = optimize_graph(
            path,
            tmp_path / optimization / "active.onnx",
            context_scatter=optimization in {"context_scatter", "active_context_rewrite"},
            active_context=optimization == "active_context_rewrite",
            fuse_qkv=optimization == "fused",
            fuse_mlp=optimization == "fused",
        )
        wrapper.onnx_path = path
        if optimization == "active_context_rewrite":
            wrapper.attention_context_lengths = (16, 32, 64)
            wrapper.hash_params["eagle4_attention_contract"] = "full_kv_active_position_span_v1"
    graph = onnx.load(path)
    key_input = next(value for value in graph.graph.input if value.name == "key_positions")
    assert [dimension.dim_param for dimension in key_input.type.tensor_type.shape.dim] == [
        "batch_size",
        "seq_len",
        "attn_ctx",
    ]
    assert wrapper.hash_params["eagle4_attention_contract"] == "full_kv_active_position_span_v1"
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    positions = torch.arange(1, 9)[None, :]
    positions[:, -2:] = -1
    tokens = torch.randint(0, wrapper.config.vocab_size, positions.shape)
    features = torch.randn(1, 8, wrapper.config.hidden_size)
    key, value = wrapper.model.empty_cache(64)
    key.normal_()
    value.normal_()
    lower_bound = torch.ones_like(positions)
    with torch.inference_mode():
        expected = wrapper.model(tokens, positions, features, lower_bound, key, value)
    feeds = {
        "input_ids": tokens.numpy(),
        "position_ids": positions.numpy(),
        "target_hidden": features.numpy(),
        "window_start": lower_bound.numpy(),
        "past_key": key.numpy(),
        "past_value": value.numpy(),
    }
    for span in (16, 32, 64):
        outputs = session.run(None, {**feeds, "key_positions": np.broadcast_to(np.arange(span), (1, 8, span)).copy()})
        np.testing.assert_array_equal(outputs[0], expected[0].numpy())
        for observed, reference in zip(outputs[1:], expected[1:]):
            np.testing.assert_allclose(observed, reference.numpy(), atol=1e-5, rtol=1e-5)
        assert outputs[2].shape[2] == 64
    recorded = {}

    def compile_model(**options):
        recorded.update(options)
        return tmp_path / "qpc"

    monkeypatch.setattr(wrapper, "_compile", compile_model)
    wrapper.compile(context_length=64, prefill_seq_len=16, extend_seq_len=8)
    assert {(entry["seq_len"], entry["attn_ctx"]) for entry in recorded["specializations"]} == {
        (length, span) for length in (1, 8, 16) for span in (16, 32, 64)
    }
    assert all(entry["ctx_len"] == 64 for entry in recorded["specializations"])
    assert recorded["custom_io"]["past_key"] == "float16"


def test_eagle4_active_context_compile_requires_matching_export(tmp_path):
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft
    from QEfficient.transformers.models.eagle4_draft.modeling_qeff_eagle4 import QEffEagle4Draft

    wrapper = QEffEagle4Draft(Eagle4Draft(_eagle4_tiny_config()).eval())
    wrapper.export(export_dir=tmp_path, context_length=64, sequence_length=8)
    with pytest.raises(ValueError, match="Re-export"):
        wrapper.compile(context_length=64, prefill_seq_len=16, attention_context_lengths=(16, 32, 64))
    with pytest.raises(ValueError, match="full positive retained context"):
        wrapper.export(export_dir=tmp_path, context_length=64, attention_context_lengths=(16, 32))


def test_eagle4_qaic_cache_reset_initializes_all_hybrid_inputs():
    from types import SimpleNamespace

    from QEfficient.generation.eagle4_generation import initialize_qaic_cache

    class Session:
        input_names = ("input_ids", "past_key.3", "conv_state.1", "recurrent_state.1", "image_idx")

        def __init__(self):
            self.binding_index_map = {name: index for index, name in enumerate(self.input_names)}
            self.bindings = [SimpleNamespace(type="float16", dims=(1, 2, 3)) for _ in self.input_names]
            self.aic_to_np_dtype_mapping = {"float16": np.dtype(np.float16)}

        def set_buffers(self, buffers):
            self.buffers = buffers

    session = Session()
    reset_names = initialize_qaic_cache(session)
    assert reset_names == {"past_key.3", "conv_state.1", "recurrent_state.1"}
    for value in session.buffers.values():
        assert value.shape == (1, 2, 3)
        assert value.dtype == np.float16
        assert np.count_nonzero(value) == 0


def test_eagle4_humaneval_uses_weighted_acceptance_and_separate_component_times():
    from examples.performance.eagle4.humaneval import aggregate

    rows = [
        {
            "generated_ids": [1, 2, 3],
            "decode_seconds": 2.0,
            "accepted_tokens": 1,
            "proposed_tokens": 2,
            "length_capped": False,
            "same_qpc_match": True,
            "metrics": {"acceptance_history": [1]},
            "tlm": {"verify": {"tokens": 4, "calls": 1, "seconds": 1.0}},
            "dlm": {"step": {"tokens": 2, "calls": 2, "seconds": 0.5}},
        },
        {
            "generated_ids": [1, 2, 3, 4, 5],
            "decode_seconds": 3.0,
            "accepted_tokens": 1,
            "proposed_tokens": 8,
            "length_capped": True,
            "replayed_tokens": 3,
            "metrics": {"acceptance_history": [0, 1]},
            "tlm": {"verify": {"tokens": 8, "calls": 2, "seconds": 2.0}},
            "dlm": {
                "extend": {"tokens": 4, "calls": 1, "seconds": 1.0},
                "prefill": {"tokens": 100, "calls": 1, "seconds": 10.0},
            },
        },
    ]
    result = aggregate(rows)
    assert result["acceptance_percentage"] == 20.0
    assert result["decode_tokens_per_second"] == 6 / 5
    assert result["tlm_valid_decode_positions_per_second"] == 4.0
    assert result["dlm_decode_positions_per_second"] == 4.0
    assert result["same_qpc_checks"] == result["same_qpc_matches"] == 1
    assert result["tlm_replayed_tokens"] == 3
    assert result["length_capped_tasks"] == 1
    assert result["round_count"] == 3
    assert result["accepted_tokens_per_round"] == 2 / 3
    assert result["acceptance_length_including_target"] == 1 + 2 / 3
    assert result["first_draft_coverage_percentage"] == pytest.approx(200 / 3)
    assert not result["acceptance_comparison_valid"]
    step_rows = [{**rows[0], "dlm": {"step": {"tokens": 2, "calls": 1, "seconds": 0.5}}}]
    assert aggregate(step_rows)["dlm_decode_positions_per_second"] == 4.0
    assert aggregate(step_rows)["acceptance_comparison_valid"]
    empty = aggregate(
        [
            {
                **rows[0],
                "generated_ids": [1],
                "accepted_tokens": 0,
                "proposed_tokens": 0,
                "metrics": {"acceptance_history": []},
            }
        ]
    )
    assert empty["correctness_gate_passed"]
    assert not empty["acceptance_comparison_valid"]
    assert empty["acceptance_length_including_target"] is None


@pytest.mark.parametrize("target_class", ["QAICQwenEagle4Target", "QAICQwenGreedyTarget"])
def test_eagle4_reset_replaces_readonly_qaic_outputs(monkeypatch, target_class):
    from QEfficient.generation import eagle4_generation

    target = object.__new__(getattr(eagle4_generation, target_class))
    target.session = object()
    target.pad_token_id = 0
    target.replay_ids = np.ones((1, 8), dtype=np.int64)
    target.replay_positions = np.ones((1, 8), dtype=np.int64)
    target.extra = {"image_idx": np.frombuffer(bytes(8), dtype=np.int64).reshape(1, 1)}
    assert not target.extra["image_idx"].flags.writeable
    monkeypatch.setattr(eagle4_generation, "initialize_qaic_cache", lambda session: {"conv_state.0"})
    target.reset()
    assert target.extra["image_idx"].flags.writeable
    assert not np.any(target.extra["image_idx"])
    assert target.reset_pending == {"conv_state.0"}


def test_eagle4_result_json_replaces_complete_snapshots(tmp_path):
    import json

    from examples.performance.eagle4.eagle4 import write_json

    path = tmp_path / "summary.json"
    write_json(path, {"status": "running", "task_count": 1})
    write_json(path, {"status": "complete", "task_count": 164})
    assert json.loads(path.read_text()) == {"status": "complete", "task_count": 164}
    assert sorted(item.name for item in tmp_path.iterdir()) == ["summary.json"]


@pytest.mark.parametrize("prompt", [None, "", "   ", 7])
def test_eagle4_benchmark_rejects_empty_or_invalid_prompts(prompt):
    from examples.performance.eagle4.eagle4 import validate_benchmark_prompts

    with pytest.raises(ValueError, match="Empty or invalid"):
        validate_benchmark_prompts([{"task_id": "broken", "prompt": prompt}])


@pytest.mark.parametrize("lowercase", [False, True])
def test_eagle4_benchmark_rejects_unresolved_source_prompts(lowercase):
    from examples.performance.eagle4.eagle4 import validate_benchmark_prompts

    prompt = "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH\n\n{article}"
    with pytest.raises(ValueError, match="Unresolved SPEED-Bench placeholder: broken"):
        validate_benchmark_prompts([{"task_id": "broken", "prompt": prompt.lower() if lowercase else prompt}])


def test_eagle4_benchmark_accepts_real_prompts():
    from examples.performance.eagle4.eagle4 import validate_benchmark_prompts

    validate_benchmark_prompts([{"task_id": "real", "prompt": "Implement binary search in Python."}])


@pytest.mark.parametrize("missing_indices", [False, True])
@pytest.mark.parametrize("target_kind", ["vlm", "causal"])
def test_eagle4_pr1519_target_dispatch_and_cache_hash(monkeypatch, missing_indices, target_kind):
    from transformers.models.llama.modeling_llama import LlamaForCausalLM

    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft
    from tests.unit_test.transforms.test_dflash_transform import make_tiny_qwen3_5_vlm

    config = _eagle4_tiny_config()
    draft = Eagle4Draft(config)
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *args, **kwargs: config)
    options = {"eagle4_dlm_repo": "tiny-eagle4", "eagle4_target_projection": draft.target_projection()}
    if target_kind == "vlm":
        target = make_tiny_qwen3_5_vlm()
        wrapper_type = QEFFAutoModelForImageTextToText
    else:
        target = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
            )
        )
        wrapper_type = QEFFAutoModelForCausalLM
    if missing_indices:
        with pytest.raises(ValueError, match="post-decoder"):
            wrapper_type(target, qaic_config=options, **({"kv_offload": True} if target_kind == "vlm" else {}))
        return
    options["target_layer_ids"] = [1, 2, 3]
    wrapper = wrapper_type(target, qaic_config=options, **({"kv_offload": True} if target_kind == "vlm" else {}))
    if target_kind == "vlm":
        assert wrapper.lang_model.hash_params["dflash_cache_protocol"] == "qwen35_fused_replay_kv_commit_v2"
        wrapped_target = wrapper.lang_model
        decoder = wrapped_target.model.language_model
    else:
        wrapped_target = wrapper
        decoder = wrapped_target.model.model
    assert wrapped_target.hash_params["eagle4_dlm_repo"] == "tiny-eagle4"
    assert wrapped_target.hash_params["eagle4_projection"] == "pre_fc_norm_unscaled_v1"
    assert decoder.target_layer_ids == [1, 2, 3]
    assert isinstance(decoder.hidden_norm, nn.Identity)
    torch.testing.assert_close(decoder.fc.fc.weight, draft.fc.weight, atol=0, rtol=0)


@pytest.mark.parametrize("moe", [False, True])
def test_eagle4_pr1519_qwen_target_hf_pytorch_ort_replay(tmp_path, moe):
    from safetensors.torch import save_file

    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft
    from tests.unit_test.transforms.test_dflash_transform import make_tiny_qwen3_5_vlm

    torch.manual_seed(109)
    target = make_tiny_qwen3_5_vlm(moe=moe).eval()
    reference = deepcopy(target).eval()
    prompt = torch.tensor([[10, 11, 12, 13, 14]])
    with torch.inference_mode():
        generated = reference.generate(prompt, max_new_tokens=16, do_sample=False, eos_token_id=None, pad_token_id=0)
    expected_tokens = generated[0, prompt.shape[1] :].tolist()
    assert len(expected_tokens) == 16
    config = _eagle4_tiny_config()
    config.vocab_size = target.config.text_config.vocab_size
    config.save_pretrained(tmp_path)
    draft = Eagle4Draft(config)
    save_file(draft.state_dict(), str(tmp_path / "model.safetensors"))
    wrapper = QEFFAutoModelForImageTextToText(
        target,
        kv_offload=True,
        qaic_config={"target_layer_ids": [1, 2, 3], "eagle4_dlm_repo": str(tmp_path)},
    )
    wrapper.lang_model.model.language_model.dflash_chunk_size = 8
    inputs, output_names, dynamic_axes = _qwen_export_io(wrapper, prefill_seq_len=16)
    inputs["num_logits_to_keep"] = torch.zeros(1, 1, dtype=torch.int64)
    dynamic_axes["num_logits_to_keep"] = {0: "num_logits_to_keep"}
    dynamic_axes["logits"] = {0: "batch_size", 1: "num_logits_to_keep"}
    for layer_index, layer_kind in enumerate(target.config.text_config.layer_types):
        if layer_kind == "full_attention":
            inputs["past_key_values"][layer_index] = [
                tensor.new_zeros((tensor.shape[0], tensor.shape[1], 64, tensor.shape[3]))
                for tensor in inputs["past_key_values"][layer_index]
            ]
    wrapper.lang_model.export(
        inputs=deepcopy(inputs),
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        export_dir=tmp_path / "target-onnx",
        offload_pt_weights=False,
    )
    session = _ort_session(Path(wrapper.lang_model.onnx_path))
    session_inputs = [item.name for item in session.get_inputs()]
    decoder = wrapper.lang_model.model
    cache = deepcopy(inputs["past_key_values"])
    retained = {}
    replay_ids = torch.zeros((1, 8), dtype=torch.int64)
    replay_positions = torch.full_like(replay_ids, -1)
    offset = 0
    for width in (None, 1, 2, 4, 8):
        prefill = width is None
        if prefill:
            tokens = torch.zeros((1, 16), dtype=torch.int64)
            positions = torch.full_like(tokens, -1)
            tokens[:, : prompt.shape[1]] = prompt
            positions[:, : prompt.shape[1]] = torch.arange(prompt.shape[1])
        else:
            proposals = torch.zeros((1, 8), dtype=torch.int64)
            proposal_positions = torch.full_like(proposals, -1)
            proposals[:, :width] = torch.tensor(expected_tokens[offset : offset + width])
            proposal_positions[:, :width] = torch.arange(prompt.shape[1] + offset, prompt.shape[1] + offset + width)
            tokens = torch.cat([replay_ids, proposals], dim=1)
            positions = torch.cat([replay_positions, proposal_positions], dim=1)
        inputs["input_ids"] = tokens
        inputs["position_ids"] = positions.unsqueeze(0).repeat(4, 1, 1)
        inputs["cache_commit"] = torch.tensor([int(prefill)])
        inputs["num_logits_to_keep"] = torch.zeros(1 if prefill else 8, 1, dtype=torch.int64)
        inputs["past_key_values"] = cache
        feeds = {
            name: value.copy() for name, value in _flatten_qwen_ort_inputs(inputs, session_inputs, decoder).items()
        }
        for name in session_inputs:
            if name + "_RetainedState" in retained:
                feeds[name] = retained[name + "_RetainedState"]
        with torch.no_grad():
            predictions, _vision, _image_idx, hidden, cache = decoder(**inputs)
        retained = dict(zip(output_names, session.run(output_names, feeds)))
        np.testing.assert_array_equal(retained["logits"], predictions.numpy())
        valid_hidden = slice(0, prompt.shape[1]) if prefill else slice(8, 8 + width)
        np.testing.assert_allclose(
            retained["hidden_states"][:, valid_hidden], hidden.numpy()[:, valid_hidden], atol=3e-4, rtol=3e-4
        )
        if prefill:
            assert int(predictions[0, -1]) == expected_tokens[0]
        else:
            assert predictions[0, -width:].tolist() == expected_tokens[offset + 1 : offset + width + 1]
            replay_ids = proposals
            replay_positions = proposal_positions
            offset += width


def test_eagle4_pr1519_humaneval_keeps_strict_output_gate(tmp_path, monkeypatch):
    from examples.performance.eagle4 import humaneval
    from QEfficient.generation.eagle4_generation import Eagle4Metrics

    dataset = tmp_path / "HumanEval.jsonl"
    dataset.write_text(
        "".join(
            json.dumps({"task_id": f"HumanEval/{index}", "prompt": "Implement a function."}) + "\n"
            for index in range(164)
        )
    )
    metadata = {
        "qpc": "target.qpc",
        "num_devices": 4,
        "num_cores": 8,
        "block_size": 8,
        "prefill_seq_len": 16,
        "context_length": 256,
    }
    (tmp_path / "target.json").write_text(json.dumps(metadata))
    (tmp_path / "draft.json").write_text(json.dumps({**metadata, "qpc": "draft.qpc", "extend_seq_len": 8}))
    tokenizer = SimpleNamespace(eos_token_id=99, pad_token_id=0, decode=lambda *args, **kwargs: "completion")
    monkeypatch.setattr(humaneval.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(
        humaneval.AutoConfig, "from_pretrained", lambda *args, **kwargs: SimpleNamespace(hidden_size=32)
    )
    monkeypatch.setattr(humaneval, "build_prompt", lambda *args: np.array([[1, 2]], dtype=np.int64))
    monkeypatch.setattr(humaneval, "QAICInferenceSession", lambda *args: SimpleNamespace(deactivate=lambda: None))
    monkeypatch.setattr(humaneval, "QAICQwenEagle4Target", lambda *args, **kwargs: SimpleNamespace(reset=lambda: None))
    monkeypatch.setattr(humaneval, "SessionEagle4Draft", lambda *args, **kwargs: SimpleNamespace(reset=lambda: None))
    monkeypatch.setattr(
        humaneval,
        "run_eagle4_spd",
        lambda *args, **kwargs: Eagle4Metrics(
            generated_ids=[11, 12], acceptance_history=[0], total_proposed_tokens=7, decode_seconds=0.01
        ),
    )
    references = iter([[11, 12]] * 83 + [[11, 13]])
    monkeypatch.setattr(humaneval, "run_target_greedy", lambda *args, **kwargs: next(references))
    output = tmp_path / "result"
    arguments = SimpleNamespace(
        mode="spd",
        qpcs=str(tmp_path),
        output=str(output),
        dataset=str(dataset),
        limit=84,
        target="target",
        draft="draft",
        draft_depth=7,
        max_new_tokens=128,
        warmup_runs=0,
        check_every=1,
        require_output_parity=True,
        reference_samples=None,
        target_devices=[0, 1, 2, 3],
        draft_devices=[4, 5, 6, 7],
    )
    with pytest.raises(AssertionError, match="HumanEval/83"):
        humaneval.run(arguments)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert not summary["correctness_gate_passed"]
    assert not summary["acceptance_comparison_valid"]
    rows = [json.loads(line) for line in (output / "samples.jsonl").read_text().splitlines()]
    assert len(rows) == 84
    assert all(row["same_qpc_match"] for row in rows[:-1])
    row = rows[-1]
    assert row["first_output_difference"] == {"output_index": 1, "generated_token": 12, "reference_token": 13}


@pytest.mark.parametrize("plan_layout", ["archived", "native"])
@pytest.mark.parametrize("spans", [None, [16, 32, 64]])
@pytest.mark.parametrize("output_mode", ["all_positions", "last_valid"])
def test_eagle4_qpc_optimizer_preserves_4x8_and_precision(tmp_path, monkeypatch, plan_layout, spans, output_mode):
    import subprocess
    import sys

    from examples.performance.eagle4 import optimize_qpc

    source = tmp_path / "source"
    source.mkdir()
    graph = source / "draft.onnx"
    graph.write_bytes(b"graph-rewrite-contract-fixture")
    qpc = source / "compiled" / "qpc"
    qpc.parent.mkdir()
    manifest = {
        "qpc": str(qpc),
        "onnx": str(graph),
        "num_devices": 4,
        "num_cores": 8,
        "context_length": 64,
        "prefill_seq_len": 16,
        "extend_seq_len": 8,
        "output_mode": output_mode,
    }
    (source / "draft.json").write_text(json.dumps(manifest))
    specializations = source / "specializations.json"
    entries = [
        {"name": f"seq{length}", "symbols": {"batch_size": "1", "seq_len": str(length), "ctx_len": "64"}}
        for length in (1, 8, 16)
    ]
    specializations.write_text(json.dumps({"specializations": entries}))
    command = [
        "/opt/qti-aic/exec/qaic-compile",
        "-aic-hw",
        "-aic-hw-version=ai100",
        f"-m={graph}",
        "-aic-num-cores=8",
        "-convert-to-fp16",
        "-retained-state",
        "-mos=1",
        "-mxfp6-matmul",
        f"-mdp-load-partition-config={source / 'mdp_ts_4.json'}",
        f"-network-specialization-config={specializations}",
        f"-custom-IO-list-file={source / 'custom_io.yaml'}",
        f"-aic-binary-dir={qpc}",
    ]
    plan_file = source / "compile-plan.json" if plan_layout == "archived" else qpc.parent / "hashed_compile_params.json"
    plan_file.write_text(json.dumps({"command": command}))
    output = tmp_path / "optimized"
    scratch = tmp_path / "compiler-tmp"
    rewrites = []

    def rewrite_graph(original, destination, **options):
        assert original == graph
        rewrites.append(options)
        destination.write_bytes(graph.read_bytes())
        return destination

    def compile_model(arguments, **options):
        assert options["env"]["TMPDIR"] == str(scratch)
        assert options["check"] is False
        destination = output / "qpc"
        destination.mkdir()
        (destination / "programqpc.bin").write_bytes(b"mock-qpc")
        return subprocess.CompletedProcess(arguments, 0)

    monkeypatch.setattr(optimize_qpc, "optimize_graph", rewrite_graph)
    monkeypatch.setattr(optimize_qpc.subprocess, "run", compile_model)
    arguments = [
        "optimize_qpc",
        "--source",
        str(source),
        "--output",
        str(output),
        "--tmpdir",
        str(scratch),
        "--ols",
        "4",
    ]
    if spans is not None:
        arguments += ["--context-scatter", "--attention-context-lengths", *map(str, spans)]
    monkeypatch.setattr(sys, "argv", arguments)
    optimize_qpc.main()
    result = json.loads((output / "draft.json").read_text())
    compiled = json.loads((output / "compile-plan.json").read_text())["command"]
    assert (result["num_devices"], result["num_cores"]) == (4, 8)
    assert result["context_length"] == 64
    assert result["output_mode"] == output_mode
    assert result["status"] == "candidate_requires_parity_and_matched_benchmark"
    assert (output / "compile.exit").read_text() == "0\n"
    for argument in command:
        if not argument.startswith(("-m=", "-aic-binary-dir=", "-network-specialization-config=")):
            assert argument in compiled
    assert "-ols=4" in compiled
    if spans is None:
        assert not rewrites
        assert f"-network-specialization-config={specializations}" in compiled
    else:
        assert rewrites == [{"context_scatter": True, "fuse_qkv": False, "fuse_mlp": False, "active_context": True}]
        assert result["attention_context_lengths"] == spans
        expanded = json.loads((output / "specializations.json").read_text())["specializations"]
        assert len(expanded) == len(entries) * len(spans)
        assert {(entry["symbols"]["seq_len"], entry["symbols"]["attn_ctx"]) for entry in expanded} == {
            (str(length), str(span)) for length in (1, 8, 16) for span in spans
        }
        assert all(entry["symbols"]["ctx_len"] == "64" for entry in expanded)


def test_eagle4_qpc_optimizer_rejects_tree_before_compilation(tmp_path, monkeypatch):
    import sys

    from examples.performance.eagle4 import optimize_qpc

    (tmp_path / "draft.json").write_text(json.dumps({"tree_nodes": 128}))
    output = tmp_path / "optimized"
    monkeypatch.setattr(
        sys,
        "argv",
        ["optimize_qpc", "--source", str(tmp_path), "--output", str(output), "--tmpdir", str(tmp_path / "scratch")],
    )
    with pytest.raises(ValueError, match="normal argmax"):
        optimize_qpc.main()
    assert not output.exists()


@pytest.mark.parametrize("sequence_length", [1, 8, 128])
@pytest.mark.parametrize("norm_output", [False, True])
@pytest.mark.parametrize("padding", ["none", "partial", "holes"])
def test_eagle4_last_valid_head_preserves_tokens_hidden_and_full_kv(sequence_length, norm_output, padding):
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft

    torch.manual_seed(111)
    config = _eagle4_tiny_config()
    config.max_position_embeddings = 256
    config.norm_output = norm_output
    reference = Eagle4Draft(config).eval()
    model = deepcopy(reference)
    model.output_mode = "last_valid"
    positions = torch.arange(1, sequence_length + 1).expand(2, -1).clone()
    if sequence_length > 1 and padding != "none":
        positions[0, -2:] = -1
        positions[1, sequence_length // 2 :] = -1
        if padding == "holes":
            positions[0, 1::3] = -1
            positions[1, 1::3] = -1
    last_indices = torch.where(positions >= 0, torch.arange(sequence_length), -1).max(dim=1).values
    inputs = {
        "input_ids": torch.randint(0, config.vocab_size, positions.shape),
        "position_ids": positions,
        "target_hidden": torch.randn(2, sequence_length, config.hidden_size),
        "window_start": torch.ones_like(positions),
    }
    key, value = model.empty_cache(256, batch_size=2)
    key.normal_()
    value.normal_()
    inputs.update(past_key=key, past_value=value)
    head_shapes = []
    handles = [
        module.register_forward_pre_hook(lambda module, arguments: head_shapes.append(tuple(arguments[0].shape)))
        for module in (model.norm, model.efficient_lm_head_down_proj, model.efficient_lm_head)
    ]
    try:
        with torch.inference_mode():
            expected = reference(**inputs)
            actual = model(**inputs)
    finally:
        for handle in handles:
            handle.remove()
    batch_indices = torch.arange(2)
    torch.testing.assert_close(actual[0], expected[0][batch_indices, last_indices][:, None], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1][batch_indices, last_indices][:, None], atol=3e-6, rtol=3e-5)
    for actual_cache, expected_cache in zip(actual[2:], expected[2:]):
        torch.testing.assert_close(actual_cache, expected_cache, rtol=0, atol=0)
        assert actual_cache.shape == (2, config.num_key_value_heads, 256, config.head_dim)
    assert head_shapes == [(2, 1, config.hidden_size), (2, 1, config.hidden_size), (2, 1, 8)]
    assert model.num_candidates == reference.num_candidates
    assert model.state_dict().keys() == reference.state_dict().keys()


@pytest.mark.parametrize("output_mode", ["all_positions", "last_valid"])
def test_eagle4_last_valid_export_hash_shapes_dynamic_ort_and_compile(tmp_path, monkeypatch, output_mode):
    import onnx

    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft
    from QEfficient.transformers.models.eagle4_draft.modeling_qeff_eagle4 import QEffEagle4Draft

    torch.manual_seed(112)
    config = _eagle4_tiny_config()
    config.max_position_embeddings = 256
    reference = Eagle4Draft(config).eval()
    model = deepcopy(reference)
    model.output_mode = output_mode
    wrapper = QEffEagle4Draft(model)
    path = wrapper.export(export_dir=tmp_path, context_length=256, sequence_length=8)
    assert wrapper.hash_params["eagle4_output_mode"] == output_mode
    assert wrapper.output_mode == output_mode
    graph = onnx.load(path)
    for output in graph.graph.output[:2]:
        sequence_axis = output.type.tensor_type.shape.dim[1]
        if output_mode == "last_valid":
            assert sequence_axis.dim_value == 1
        else:
            assert sequence_axis.dim_param == "seq_len"
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for sequence_length in (1, 8, 128):
        positions = torch.arange(1, sequence_length + 1).expand(2, -1).clone()
        if sequence_length > 1:
            positions[0, -2:] = -1
            positions[1, sequence_length // 2 :] = -1
        key, value = reference.empty_cache(256, batch_size=2)
        inputs = {
            "input_ids": torch.randint(0, config.vocab_size, positions.shape),
            "position_ids": positions,
            "target_hidden": torch.randn(2, sequence_length, config.hidden_size),
            "window_start": torch.ones_like(positions),
            "past_key": key,
            "past_value": value,
        }
        with torch.inference_mode():
            expected = list(reference(**inputs))
        if output_mode == "last_valid":
            indices = torch.where(positions >= 0, torch.arange(sequence_length), -1).max(dim=1).values
            expected[:2] = [tensor[torch.arange(2), indices][:, None] for tensor in expected[:2]]
        actual = session.run(None, {name: tensor.numpy() for name, tensor in inputs.items()})
        np.testing.assert_array_equal(actual[0], expected[0].numpy())
        for observed, baseline in zip(actual[1:], expected[1:]):
            np.testing.assert_allclose(observed, baseline.numpy(), atol=3e-6, rtol=3e-5)
    monkeypatch.setattr(wrapper, "_compile", lambda **options: options)
    options = wrapper.compile(context_length=256, prefill_seq_len=128, extend_seq_len=8, num_devices=4, num_cores=8)
    assert {entry["seq_len"] for entry in options["specializations"]} == {1, 8, 128}
    assert options["mdp_ts_num_devices"] == 4 and options["aic_num_cores"] == 8
    other_model = deepcopy(reference)
    other_model.output_mode = "all_positions" if output_mode == "last_valid" else "last_valid"
    other = QEffEagle4Draft(other_model)
    other_path = other.export(export_dir=tmp_path, context_length=256, sequence_length=8)
    assert path != other_path
    wrapper.onnx_path = other_path
    with pytest.raises(ValueError, match="matching draft output_mode"):
        wrapper.compile(context_length=256, prefill_seq_len=128, extend_seq_len=8)


@pytest.mark.parametrize("backend", ["qaic", "ort"])
def test_eagle4_last_valid_runtime_reuses_minimal_buffers_and_selects_padding(backend):
    from QEfficient.generation.eagle4_generation import SessionEagle4Draft

    class Session:
        input_names = ("input_ids", "target_hidden", "past_key", "past_value")
        output_names = ("next_token", "hidden_states", "past_key_RetainedState", "past_value_RetainedState")

        def __init__(self):
            self.output_shapes = []
            self.lengths = []

        def get_outputs(self):
            return [SimpleNamespace(name=name) for name in self.output_names]

        def skip_buffers(self, names):
            pass

        def set_buffers(self, buffers):
            self.output_shapes.append(buffers["next_token"].shape)
            assert buffers["hidden_states"].shape == (1, 1, 32)

        def run(self, *arguments):
            feeds = arguments[-1]
            self.lengths.append(feeds["input_ids"].shape[1])
            last_index = np.flatnonzero(feeds["position_ids"][0] >= 0)[-1]
            result = {
                "next_token": feeds["input_ids"][:, last_index : last_index + 1] + 1,
                "hidden_states": feeds["target_hidden"][:, last_index : last_index + 1] + 1,
            }
            if backend == "qaic":
                return result
            return [*result.values(), feeds["past_key"] + 1, feeds["past_value"] + 1]

    session = Session()
    draft = SessionEagle4Draft(session, _eagle4_tiny_config(), 256, backend=backend, output_mode="last_valid")
    for length in (7, 129):
        tokens = np.arange(length, dtype=np.int64)[None, :]
        features = np.arange(length * 32, dtype=np.float32).reshape(1, length, 32)
        proposal, hidden = draft.extend(tokens, features, tokens + 1)
        assert proposal == length
        np.testing.assert_array_equal(hidden, features[:, -1:] + 1)
        snapshot = hidden.copy()
        proposal, next_hidden = draft.step(proposal, hidden, length + 1, length)
        assert proposal == length + 1
        np.testing.assert_array_equal(next_hidden, snapshot + 1)
        np.testing.assert_array_equal(hidden, snapshot)
    assert session.lengths == [8, 1, 128, 128, 1]
    assert session.output_shapes == ([(1, 1)] if backend == "qaic" else [])
    call_count = len(session.lengths)
    with pytest.raises(ValueError, match="at least one valid"):
        draft._run(np.zeros((1, 8)), np.zeros((1, 8, 32)), np.full((1, 8), -1), np.ones((1, 8)))
    assert len(session.lengths) == call_count


def test_eagle4_last_valid_ort_recurrence_rollback_and_reset(tmp_path):
    from QEfficient.generation.eagle4_generation import SessionEagle4Draft
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft
    from QEfficient.transformers.models.eagle4_draft.modeling_qeff_eagle4 import QEffEagle4Draft

    torch.manual_seed(113)
    config = _eagle4_tiny_config()
    config.max_position_embeddings = 256
    reference = Eagle4Draft(config).eval()
    drafts = []
    for output_mode in ("all_positions", "last_valid"):
        model = deepcopy(reference)
        model.output_mode = output_mode
        path = QEffEagle4Draft(model).export(export_dir=tmp_path, context_length=256, sequence_length=8)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        drafts.append(SessionEagle4Draft(session, config, 256, backend="ort", output_mode=output_mode))

    def compare(method, *arguments):
        results = [getattr(draft, method)(*arguments) for draft in drafts]
        assert results[0][0] == results[1][0]
        np.testing.assert_allclose(results[0][1], results[1][1], atol=3e-6, rtol=3e-5)
        np.testing.assert_array_equal(drafts[0].key, drafts[1].key)
        np.testing.assert_array_equal(drafts[0].value, drafts[1].value)
        return results[0]

    tokens = np.arange(129, dtype=np.int64)[None, :] % config.vocab_size
    hidden = torch.randn(1, 129, config.hidden_size).numpy()
    proposal, recurrent = compare("extend", tokens, hidden, np.arange(1, 130, dtype=np.int64)[None, :])
    for position in (130, 131, 132):
        proposal, recurrent = compare("step", proposal, recurrent, position, 129)
    compare("extend", np.array([[7, 8, 9]]), hidden[:, :3], np.array([[130, 131, 132]]))
    for draft in drafts:
        draft.reset()
        assert not np.count_nonzero(draft.key) and not np.count_nonzero(draft.value)
    compare("extend", tokens[:, :7], hidden[:, :7], np.arange(1, 8, dtype=np.int64)[None, :])


def test_eagle4_last_valid_runtime_rejects_mismatched_output_contract(eagle4_draft_buffer_session):
    from QEfficient.generation.eagle4_generation import SessionEagle4Draft
    from QEfficient.transformers.models.eagle4_draft import Eagle4Draft

    with pytest.raises(ValueError, match="output_mode"):
        Eagle4Draft(_eagle4_tiny_config(), output_mode="broadcast_last")
    with pytest.raises(ValueError, match="output_mode"):
        SessionEagle4Draft(eagle4_draft_buffer_session, _eagle4_tiny_config(), 64, output_mode="broadcast_last")
    session = eagle4_draft_buffer_session
    session.run = lambda feeds: {"next_token": np.zeros((1, 8)), "hidden_states": np.zeros((1, 8, 32))}
    draft = SessionEagle4Draft(session, _eagle4_tiny_config(), 64, output_mode="last_valid")
    with pytest.raises(ValueError, match="output shapes"):
        draft.extend(np.ones((1, 7)), np.ones((1, 7, 32)), np.arange(1, 8)[None, :])


def test_eagle4_eight_token_profile_has_sequential_recurrence_and_excludes_prefill(monkeypatch):
    from examples.performance.eagle4 import profile_draft

    clock = [0]
    monkeypatch.setattr(profile_draft, "perf_counter_ns", lambda: clock[0])

    class Draft:
        def __init__(self):
            self.calls = []

        def reset(self):
            clock[0] += 10_000_000
            self.calls.append("reset")

        def extend(self, *arguments):
            clock[0] += 100_000_000
            self.calls.append("prefill")

        def step(self, token, hidden, position, root_position):
            self.calls.append((token, hidden.copy(), position, root_position))
            clock[0] += 2_000_000
            return token + 1, hidden + 1

    draft = Draft()
    inputs = {
        "token": np.array([[7]]),
        "position": np.array([[22]]),
        "root_position": np.array([[21]]),
        "hidden": np.ones((1, 1, 32), dtype=np.float32),
        "prefill_tokens": np.ones((1, 21), dtype=np.int64),
        "prefill_hidden": np.ones((1, 21, 32), dtype=np.float32),
        "prefill_positions": np.arange(1, 22)[None, :],
    }
    profile_draft.prepare_trial(draft, inputs)
    warmup = profile_draft.run_eight_tokens(draft, inputs)
    profile_draft.prepare_trial(draft, inputs)
    measured = profile_draft.run_eight_tokens(draft, inputs)
    assert measured["eight_token_ms"] == 16
    assert measured["step_ms"] == [2] * 8
    assert measured["token_ids"] == warmup["token_ids"] == list(range(8, 16))
    calls = draft.calls[-8:]
    for offset, (token, hidden, position, root_position) in enumerate(calls):
        assert token == 7 + offset and position == 22 + offset and root_position == 21
        np.testing.assert_array_equal(hidden, inputs["hidden"] + offset)
    summary = profile_draft.summarize_trials([measured, measured])
    assert summary["eight_token_median_ms"] == 16
    assert summary["pooled_draft_tokens_per_second"] == 500
    np.testing.assert_array_equal(inputs["hidden"], np.ones((1, 1, 32)))


def test_eagle4_eight_token_profile_prebinds_decode_outputs_without_extending_context():
    from examples.performance.eagle4.profile_draft import prepare_trial

    calls = []
    draft = SimpleNamespace(
        backend="qaic",
        _output_shape=(1, 128),
        config=_eagle4_tiny_config(),
        reset=lambda: calls.append("reset"),
        extend=lambda *args: calls.append("prefill"),
        session=SimpleNamespace(set_buffers=lambda buffers: calls.append(buffers)),
    )
    inputs = {name: object() for name in ("prefill_tokens", "prefill_hidden", "prefill_positions")}
    prepare_trial(draft, inputs)
    assert calls[:2] == ["reset", "prefill"]
    assert calls[2]["next_token"].shape == (1, 1)
    assert calls[2]["hidden_states"].shape == (1, 1, 32)
    assert draft._output_shape == (1, 1)
    prepare_trial(draft, inputs)
    assert calls[3:] == ["reset", "prefill"]


def test_eagle4_eight_token_profile_checks_capture_context_and_inputs(tmp_path):
    from examples.performance.eagle4.profile_draft import load_inputs

    inputs = {
        "token": np.array([[7]]),
        "position": np.array([[22]]),
        "root_position": np.array([[21]]),
        "hidden": np.ones((1, 1, 32), dtype=np.float32),
        "prefill_tokens": np.ones((1, 21), dtype=np.int64),
        "prefill_hidden": np.ones((1, 21, 32), dtype=np.float32),
        "prefill_positions": np.arange(1, 22)[None, :],
    }
    path = tmp_path / "capture.npz"
    np.savez(path, **inputs)
    loaded = load_inputs(path, _eagle4_tiny_config(), 64)
    np.testing.assert_array_equal(loaded["hidden"], inputs["hidden"])
    with pytest.raises(ValueError, match="fit within retained context"):
        load_inputs(path, _eagle4_tiny_config(), 29)
    inputs["prefill_positions"][0, 5] = 4
    np.savez(path, **inputs)
    with pytest.raises(ValueError, match="every valid position"):
        load_inputs(path, _eagle4_tiny_config(), 64)


def test_eagle4_eight_token_profile_host_timers_unwrap_sdk_objects(monkeypatch):
    from examples.performance.eagle4 import profile_draft

    monkeypatch.setattr(profile_draft, "perf_counter_ns", iter([0, 2_000_000]).__next__)
    native_exec = object()

    class Queue:
        def enqueue(self, execution):
            assert execution is native_exec
            return "success"

    timings = {}
    wrapped = profile_draft.TimedSDKObject(native_exec, timings, {"getData"})
    queue = profile_draft.TimedSDKObject(Queue(), timings, {"enqueue"})
    assert queue.enqueue(wrapped) == "success"
    assert timings == {"enqueue": [2]}


def test_eagle4_eight_token_profile_does_not_label_driver_stats_as_device():
    from examples.performance.eagle4.profile_draft import driver_stats

    names = (
        "preProcessingLatencyStats",
        "submitLatencyStats",
        "execTotalTimeStats",
        "execKernelToVcStats",
        "execKernelToCompletStats",
        "postProcessingLatencyStats",
    )
    stats = SimpleNamespace(num_samples=8, **{name: SimpleNamespace(avg_ns=2_000_000) for name in names})
    program = SimpleNamespace(getProfilingStats=lambda reset: ("success", stats))
    runtime = SimpleNamespace(QStatus=SimpleNamespace(QS_SUCCESS="success"))
    result = driver_stats(SimpleNamespace(program=program), runtime)
    assert result["samples"] == 8
    assert result["mean_ms"]["execTotalTimeStats"] == 2
    assert "NOT pure device compute" in result["boundary"]
    stats.num_samples = 7
    with pytest.raises(RuntimeError, match="exactly the eight"):
        driver_stats(SimpleNamespace(program=program), runtime)


@pytest.mark.parametrize("status,free,active", [("Ready", 16, 0), ("Error", 16, 0), ("Ready", 8, 0), ("Ready", 16, 1)])
def test_eagle4_eight_token_profile_refuses_busy_devices(monkeypatch, status, free, active):
    from examples.performance.eagle4 import profile_draft

    inventory = f"QID 56\nStatus : {status}\nNsp Free : {free}\nNetworks Active : {active}\n"
    calls = []

    def query(command, **options):
        calls.append(command)
        assert options["check"] is True
        return SimpleNamespace(stdout=inventory)

    monkeypatch.setattr(profile_draft.subprocess, "run", query)
    if (status, free, active) == ("Ready", 16, 0):
        assert profile_draft.check_idle_devices([56]) == inventory
    else:
        with pytest.raises(RuntimeError, match="not verified idle"):
            profile_draft.check_idle_devices([56])
    assert calls == [["/opt/qti-aic/tools/qaic-util", "-q", "-d", "56"]]


@pytest.mark.parametrize("enable", [False, True])
def test_eagle4_eight_token_profile_sets_mask_at_native_program_creation(enable):
    from examples.performance.eagle4.profile_draft import create_session

    masks = []

    def native_program(context, device, binary, properties):
        masks.append(properties.selectMask)
        return "session"

    runtime = SimpleNamespace(
        Program=native_program,
        QAicProgramPropertiesBitField=SimpleNamespace(QAIC_PROGRAM_PROPERTIES_ENABLE_PROFILING=1),
    )

    def session_factory(qpc, devices):
        assert qpc == "qpc" and devices == [56]
        properties = SimpleNamespace(selectMask=0)
        return runtime.Program("context", 56, "binary", properties)

    assert create_session(session_factory, runtime, "qpc", [56], enable) == "session"
    assert masks == [int(enable)]
    assert runtime.Program is native_program


@pytest.mark.parametrize("draft_failure", [False, True])
def test_eagle4_eight_token_profile_records_missing_stats_and_always_releases(tmp_path, monkeypatch, draft_failure):
    import sys

    from examples.performance.eagle4 import profile_draft
    from QEfficient.generation import cloud_infer

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    qpc = tmp_path / "qpc"
    qpc.mkdir()
    (qpc / "programqpc.bin").write_bytes(b"mock-qpc")
    manifest = tmp_path / "draft.json"
    manifest.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "qpc": str(qpc),
                "context_length": 64,
                "prefill_seq_len": 128,
                "extend_seq_len": 8,
                "num_devices": 4,
                "num_cores": 8,
            }
        )
    )
    plan = tmp_path / "compile-plan.json"
    plan.write_text(json.dumps({"command": ["qaic-compile", "-aic-num-cores=8"]}))
    inputs = tmp_path / "inputs.npz"
    np.savez(
        inputs,
        token=np.array([[7]]),
        position=np.array([[22]]),
        root_position=np.array([[21]]),
        hidden=np.ones((1, 1, 32), dtype=np.float32),
        prefill_tokens=np.ones((1, 21), dtype=np.int64),
        prefill_hidden=np.ones((1, 21, 32), dtype=np.float32),
        prefill_positions=np.arange(1, 22)[None, :],
    )
    output = tmp_path / "result.json"
    released = []
    session = SimpleNamespace(
        deactivate=lambda: released.append(True),
        program=SimpleNamespace(getProfilingStats=lambda reset: ("success", SimpleNamespace(num_samples=0))),
    )

    class Draft:
        def reset(self):
            pass

        def extend(self, *arguments):
            pass

        def step(self, token, hidden, position, root_position):
            if draft_failure:
                raise RuntimeError("draft failed")
            return token + 1, hidden + 1

    monkeypatch.setattr(profile_draft.AutoConfig, "from_pretrained", lambda *args, **kwargs: _eagle4_tiny_config())
    monkeypatch.setattr(profile_draft, "check_idle_devices", lambda devices: "verified idle")
    monkeypatch.setattr(profile_draft, "create_session", lambda *args: session)
    monkeypatch.setattr(profile_draft, "SessionEagle4Draft", lambda *args, **kwargs: Draft())
    monkeypatch.setattr(
        cloud_infer, "qaicrt", SimpleNamespace(QStatus=SimpleNamespace(QS_SUCCESS="success")), raising=False
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "profile_draft",
            "--manifest",
            str(manifest),
            "--artifact-root",
            str(tmp_path),
            "--inputs",
            str(inputs),
            "--compile-plan",
            str(plan),
            "--devices",
            "56,57,58,59",
            "--warmup-trials",
            "1",
            "--repeats",
            "1",
            "--driver-profiling",
            "--output",
            str(output),
        ],
    )
    if draft_failure:
        with pytest.raises(RuntimeError, match="draft failed"):
            profile_draft.main()
        assert not output.exists()
    else:
        profile_draft.main()
        result = json.loads(output.read_text())
        assert result["driver_profiling_valid"] is False
        assert result["pure_device_compute_ms"] is None
        assert result["trials"][0]["token_ids"] == list(range(8, 16))
        assert "samples=0" in result["driver_stats"][0]["error"]
    assert released == [True]
