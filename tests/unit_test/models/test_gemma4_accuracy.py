# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""
Tests verify:
  - HF Gemma4 baseline: model runs and returns finite logits/tokens
  - QEff Gemma4 wraps into QEffGemma4ForConditionalGeneration
  - QEff Gemma4 vision encoder path runs and returns valid vision embeddings
  - QEff Gemma4 returns (batch, 1, vocab) for prefill and decode
  - QEff Gemma4 prefill token and probabilities are close to HF
  - QEff Gemma4 writes non-zero KV cache on prefill
  - Real prefill cache is consumed correctly during decode handoff
"""

import copy
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForImageTextToText

CTX_LEN = 32
PREFILL_LEN = 8
VOCAB_SIZE = 500


def _load_gemma4_classes():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4VisionConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    from QEfficient.transformers.models.gemma4.modeling_gemma4 import QEffGemma4ForConditionalGeneration

    try:
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    except ImportError:
        from transformers.models.gemma4.configuration_gemma4 import Gemma4Config as Gemma4TextConfig

    return (
        Gemma4Config,
        Gemma4TextConfig,
        Gemma4VisionConfig,
        Gemma4ForConditionalGeneration,
        QEffGemma4ForConditionalGeneration,
    )


# ---------------------------------------------------------------------------
# Tiny Gemma4 factory
# ---------------------------------------------------------------------------


def _config_hasattr(config, name):
    try:
        return hasattr(config, name)
    except Exception as exc:
        if exc.__class__.__name__ != "AmbiguousGlobalPerLayerAttributeError":
            raise
        return name in getattr(config, "__dict__", {})


def make_tiny_gemma4(layer_types=None, num_kv_shared_layers=0):
    """
    Minimal Gemma4 vision+text config with both sliding and full attention text layers.
    Softcapping is disabled so HF and QEff logits are directly comparable.
    """
    Gemma4Config, Gemma4TextConfig, Gemma4VisionConfig, Gemma4ForConditionalGeneration, _ = _load_gemma4_classes()

    text_cfg = Gemma4TextConfig()
    layer_types = layer_types or ["sliding_attention", "full_attention"]
    text_cfg.num_hidden_layers = len(layer_types)
    text_cfg.num_attention_heads = 2
    text_cfg.num_key_value_heads = 2
    text_cfg.hidden_size = 64
    text_cfg.intermediate_size = 128
    text_cfg.vocab_size = VOCAB_SIZE
    text_cfg.max_position_embeddings = CTX_LEN

    if _config_hasattr(text_cfg, "head_dim"):
        text_cfg.head_dim = 32
    if _config_hasattr(text_cfg, "global_head_dim"):
        text_cfg.global_head_dim = 32
    if _config_hasattr(text_cfg, "num_global_key_value_heads"):
        text_cfg.num_global_key_value_heads = 2
    if _config_hasattr(text_cfg, "attention_k_eq_v"):
        text_cfg.attention_k_eq_v = False

    if _config_hasattr(text_cfg, "sliding_window"):
        text_cfg.sliding_window = 8
    if _config_hasattr(text_cfg, "layer_types"):
        text_cfg.layer_types = layer_types
    if _config_hasattr(text_cfg, "num_kv_shared_layers"):
        text_cfg.num_kv_shared_layers = num_kv_shared_layers
    if _config_hasattr(text_cfg, "_sliding_window_pattern"):
        text_cfg._sliding_window_pattern = 2
    if _config_hasattr(text_cfg, "sliding_window_pattern"):
        text_cfg.sliding_window_pattern = 2

    if _config_hasattr(text_cfg, "final_logit_softcapping"):
        text_cfg.final_logit_softcapping = None
    if _config_hasattr(text_cfg, "attn_logit_softcapping"):
        text_cfg.attn_logit_softcapping = None
    if _config_hasattr(text_cfg, "rope_scaling") and text_cfg.rope_scaling is None:
        text_cfg.rope_scaling = {"rope_type": "default"}

    if _config_hasattr(text_cfg, "num_experts"):
        text_cfg.num_experts = 4
    if _config_hasattr(text_cfg, "num_local_experts"):
        text_cfg.num_local_experts = 4
    if _config_hasattr(text_cfg, "num_experts_per_tok"):
        text_cfg.num_experts_per_tok = 2
    if _config_hasattr(text_cfg, "top_k_experts"):
        text_cfg.top_k_experts = 2
    if _config_hasattr(text_cfg, "moe_intermediate_size"):
        text_cfg.moe_intermediate_size = 64
    if _config_hasattr(text_cfg, "dtype"):
        text_cfg.dtype = torch.float32

    vision_cfg = Gemma4VisionConfig()
    if _config_hasattr(vision_cfg, "hidden_size"):
        vision_cfg.hidden_size = 64
    if _config_hasattr(vision_cfg, "intermediate_size"):
        vision_cfg.intermediate_size = 128
    if _config_hasattr(vision_cfg, "num_hidden_layers"):
        vision_cfg.num_hidden_layers = len(layer_types)
    if _config_hasattr(vision_cfg, "num_attention_heads"):
        vision_cfg.num_attention_heads = 2
    if _config_hasattr(vision_cfg, "num_key_value_heads"):
        vision_cfg.num_key_value_heads = 2
    if _config_hasattr(vision_cfg, "head_dim"):
        vision_cfg.head_dim = 32
    if _config_hasattr(vision_cfg, "default_output_length"):
        vision_cfg.default_output_length = 16
    if _config_hasattr(vision_cfg, "pooling_kernel_size"):
        vision_cfg.pooling_kernel_size = 2
    if _config_hasattr(vision_cfg, "patch_size"):
        vision_cfg.patch_size = 2
    if _config_hasattr(vision_cfg, "dtype"):
        vision_cfg.dtype = torch.float32

    try:
        mm_cfg = Gemma4Config(text_config=text_cfg, vision_config=vision_cfg)
    except TypeError:
        mm_cfg = Gemma4Config()
        if _config_hasattr(mm_cfg, "text_config"):
            mm_cfg.text_config = text_cfg
        if _config_hasattr(mm_cfg, "vision_config"):
            mm_cfg.vision_config = vision_cfg

    if _config_hasattr(mm_cfg, "vocab_size"):
        mm_cfg.vocab_size = VOCAB_SIZE
    if _config_hasattr(mm_cfg, "image_token_id"):
        mm_cfg.image_token_id = VOCAB_SIZE + 5
    if _config_hasattr(mm_cfg, "mm_tokens_per_image"):
        mm_cfg.mm_tokens_per_image = 16
    if getattr(mm_cfg, "text_config", None) is None:
        mm_cfg.text_config = text_cfg
    if getattr(mm_cfg, "vision_config", None) is None:
        mm_cfg.vision_config = vision_cfg
    if _config_hasattr(mm_cfg, "dtype"):
        mm_cfg.dtype = torch.float32
    if _config_hasattr(mm_cfg.text_config, "dtype"):
        mm_cfg.text_config.dtype = torch.float32
    if _config_hasattr(mm_cfg.vision_config, "dtype"):
        mm_cfg.vision_config.dtype = torch.float32

    return Gemma4ForConditionalGeneration(mm_cfg).eval(), text_cfg


@pytest.mark.parametrize("moe", [False, True])
def test_gemma4_dflash_example_subfunction_policy(monkeypatch, moe):
    from examples.performance.dflash import utils

    config = SimpleNamespace(model_type="gemma4", text_config=SimpleNamespace(enable_moe_block=moe))
    text_model = SimpleNamespace(fc=torch.nn.Linear(4, 4, bias=False), hidden_norm=torch.nn.LayerNorm(4))
    options = {}

    def compile_model(**kwargs):
        options.update(kwargs)
        return {"lang_qpc_path": "language-qpc", "vision_qpc_path": "vision-qpc"}

    model = SimpleNamespace(
        lang_model=SimpleNamespace(model=SimpleNamespace(language_model=text_model)), compile=compile_model
    )
    monkeypatch.setattr(utils.AutoConfig, "from_pretrained", lambda *args, **kwargs: config)
    monkeypatch.setattr(utils.QEFFAutoModelForImageTextToText, "from_pretrained", lambda *args, **kwargs: model)
    monkeypatch.setattr(
        utils,
        "read_dlm_meta",
        lambda *args: ({"fc.weight": torch.eye(4), "hidden_norm.weight": torch.ones(4)}, [1], 16),
    )
    result = utils.compile_gemma_vlm_qpcs(
        "target", "draft", prefill_seq_len=128, ctx_len=4096, num_cores=8, num_devices=4
    )
    assert result == ("language-qpc", "vision-qpc")
    assert options["use_onnx_subfunctions"] is True
    assert options["node_precision_info"] is True
    assert options["dflash_block_size"] == 16


@pytest.mark.parametrize("dflash", [False, True])
@pytest.mark.parametrize("enable_chunking", [None, False, True])
def test_gemma4_prefill_chunking_default_is_dflash_only(dflash, enable_chunking):
    model, _ = make_tiny_gemma4()
    qeff = QEFFAutoModelForImageTextToText(
        model, kv_offload=True, qaic_config={"target_layer_ids": [1]} if dflash else None
    )
    options = {} if enable_chunking is None else {"enable_chunking": enable_chunking}
    specs, _ = qeff.model.get_specializations(
        batch_size=1, prefill_seq_len=4, ctx_len=CTX_LEN, img_size=16, kv_offload=True, **options
    )
    chunked = dflash if enable_chunking is None else enable_chunking
    expected_length = 4 if chunked else 4 + qeff.model._get_mm_tokens_per_image()
    assert specs["lang"][0]["seq_len"] == expected_length


@pytest.mark.parametrize("prompt_length", [2, 10, 22])
def test_gemma4_dflash_verification_matches_sequential(prompt_length):
    torch.manual_seed(7)
    model, _ = make_tiny_gemma4()
    qeff = QEFFAutoModelForImageTextToText(
        model, kv_offload=True, qaic_config={"target_layer_ids": [1], "speculative_model_type": "target"}
    )
    wrapper = qeff.lang_model.model
    config = model.config.text_config
    initial_cache = qeff.model.get_dummy_pkv_cache(config, batch_size=1, seq_len=CTX_LEN)
    specs, _ = qeff.model.get_specializations(
        batch_size=1, prefill_seq_len=4, ctx_len=CTX_LEN, img_size=16, kv_offload=True, dflash_block_size=4
    )
    assert specs["lang"][0]["seq_len"] == 4
    capacity = config.sliding_window + 3
    assert all(spec["sliding_window"] == capacity for spec in specs["lang"])
    for index, kind in enumerate(config.layer_types):
        if kind == "sliding_attention":
            initial_cache[index] = tuple(t[:, :, :capacity].clone() for t in initial_cache[index])

    def run(ids, position, cache):
        count = len(ids)
        return wrapper(
            input_ids=torch.tensor([ids]),
            position_ids=torch.arange(position, position + count).view(1, -1),
            vision_embeds=torch.zeros(1, 16, config.hidden_size),
            image_idx=torch.zeros((1, 1), dtype=torch.int64),
            mm_token_type_ids=torch.zeros((1, count), dtype=torch.int64),
            past_key_values=cache,
            num_logits_to_keep=torch.zeros((count, 1), dtype=torch.int64),
        )

    with torch.no_grad():
        cache = initial_cache
        for position in range(prompt_length):
            cache = run([20 + position], position, cache)[3]
        reference_cache = copy.deepcopy(cache)
        block_ids = [40, 41, 42, 43]
        block = run(block_ids, prompt_length, cache)
        rejected_cache = copy.deepcopy(block[3])
        sequential = []
        seed_cache = None
        for offset, token in enumerate(block_ids):
            output = run([token], prompt_length + offset, reference_cache)
            reference_cache = output[3]
            sequential.append(output[0])
            if offset == 0:
                seed_cache = copy.deepcopy(reference_cache)
        # Reject all drafts, then verify a new block after the committed seed.
        next_block = run([60, 61, 62, 63], prompt_length + 1, rejected_cache)
        expected_next = run([60, 61, 62, 63], prompt_length + 1, seed_cache)
    assert block[0].shape == (1, 4, VOCAB_SIZE)
    assert block[4].shape == (1, 4, config.hidden_size)
    torch.testing.assert_close(block[0], torch.cat(sequential, dim=1), atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(next_block[0], expected_next[0], atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("speculation", [None, "dflash", "mtp"])
@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("prefill_only", [False, True, None])
def test_gemma4_block_verification_expert_parallel_policy(speculation, moe, prefill_only):
    """DFlash and MTP targets verify a token block, so their MoE layers use expert parallelism for decode too."""
    from QEfficient.transformers.moe import MoEFlavour

    model, _ = make_tiny_gemma4()
    config = copy.deepcopy(model.config)
    config.text_config.enable_moe_block = moe
    model = type(model)(config).eval()
    qaic_config = {"moe_config": {"cores_per_expert": 2, "tree_reduce": True, "expert_parallel_chunk_size": 16}}
    if speculation == "dflash":
        qaic_config["target_layer_ids"] = [1]
    elif speculation == "mtp":
        qaic_config["mtp_tlm"] = True
    qeff = QEFFAutoModelForImageTextToText(model, kv_offload=True, qaic_config=qaic_config)
    original_config = copy.deepcopy(qaic_config)
    for _ in range(2):
        qeff.transform(
            ctx_len=32,
            seq_len=16,
            bs=1,
            num_devices=4,
            aic_num_cores=8,
            qaic_config=qaic_config,
            prefill_only=prefill_only,
            prefill_seq_len=16,
        )
        assert qaic_config == original_config
        blocks = [
            layer.moe_block for layer in qeff.lang_model.model.language_model.layers if hasattr(layer, "moe_block")
        ]
        if not moe:
            assert not blocks
            assert "moe_prefill_flavour" not in qeff.lang_model.hash_params
            continue
        assert blocks
        expected = MoEFlavour.EXPERT_PARALLEL if speculation or prefill_only else MoEFlavour.DECODE_BMM
        assert qeff.lang_model.hash_params["moe_prefill_flavour"] == expected.value
        for block in blocks:
            assert block._moe_flavour is expected
            if expected is MoEFlavour.EXPERT_PARALLEL:
                assert block.num_devices == 4
                assert block.cores_per_expert == 2
                assert block.tree_reduce is True


def _make_qeff_gemma4(model):
    """
    Use the ImageTextToText auto-wrapper for this Gemma4 test model.
    """
    return QEFFAutoModelForImageTextToText(model)


def _qeff_forward(qeff, **inputs):
    """
    Run the language decoder path for image-text Gemma4 wrappers.
    Returns an object with `.logits` and `.past_key_values` for parity with CausalLM tests.
    """
    if hasattr(qeff, "lang_model"):
        lang_inputs = dict(inputs)
        model_cfg = qeff.model.config
        text_cfg = getattr(model_cfg, "text_config", model_cfg)
        batch_size = int(lang_inputs["input_ids"].shape[0])
        mm_tokens = int(getattr(model_cfg, "mm_tokens_per_image", 256))
        lang_model_cfg = getattr(getattr(qeff.lang_model.model, "language_model", None), "config", None)
        hidden_size = int(
            getattr(
                text_cfg,
                "hidden_size",
                getattr(lang_model_cfg, "hidden_size", 0),
            )
        )
        if hidden_size <= 0:
            hidden_size = int(getattr(qeff.lang_model.model.lm_head, "in_features", 64))
        try:
            dtype = next(qeff.lang_model.model.parameters()).dtype
        except StopIteration:
            dtype = torch.float32

        if "vision_embeds" not in lang_inputs or lang_inputs["vision_embeds"] is None:
            lang_inputs["vision_embeds"] = torch.zeros(
                (batch_size, mm_tokens, hidden_size),
                dtype=dtype,
            )
        if "image_idx" not in lang_inputs or lang_inputs["image_idx"] is None:
            lang_inputs["image_idx"] = torch.zeros((1, 1), dtype=torch.int64)

        logits, vision_embeds, image_idx, past_key_values = qeff.lang_model.model(**lang_inputs)
        return SimpleNamespace(
            logits=logits,
            past_key_values=past_key_values,
            vision_embeds=vision_embeds,
            image_idx=image_idx,
        )

    return qeff.model(**inputs)


def _qeff_vision_inputs(qeff):
    """
    Build vision-only inputs using the model's own dummy-input helper.
    """
    dummy_inputs = qeff.model.get_dummy_inputs(kv_offload=True)
    assert isinstance(dummy_inputs, dict) and "vision" in dummy_inputs, "Missing vision dummy inputs from model"
    return dummy_inputs["vision"]


def _qeff_vision_forward(qeff):
    """
    Run the vision encoder path and return vision embeddings.
    """
    vision_inputs = _qeff_vision_inputs(qeff)
    return qeff.vision_model.model(**vision_inputs)


def _layer_type(config, layer_idx):
    layer_types = getattr(config, "layer_types", None)
    if layer_types is not None and layer_idx < len(layer_types):
        return layer_types[layer_idx]
    return "full_attention"


def _kv_heads_for_layer(config, layer_idx):
    layer_t = _layer_type(config, layer_idx)
    use_alt = bool(getattr(config, "attention_k_eq_v", False))
    if layer_t != "sliding_attention" and use_alt and getattr(config, "num_global_key_value_heads", None) is not None:
        return int(config.num_global_key_value_heads)
    return int(getattr(config, "num_key_value_heads", config.num_attention_heads))


def _head_dim_for_layer(config, layer_idx):
    layer_config = None
    per_layer_config = getattr(config, "per_layer_config", None)
    if per_layer_config is not None and layer_idx < len(per_layer_config):
        layer_config = per_layer_config[layer_idx]

    if layer_config is not None and _config_hasattr(layer_config, "head_dim"):
        return int(layer_config.head_dim)

    layer_t = _layer_type(config, layer_idx)
    global_dim = getattr(config, "global_head_dim", None)
    if layer_t != "sliding_attention" and global_dim is not None:
        return int(global_dim)
    return int(config.__dict__.get("head_dim", config.hidden_size // config.num_attention_heads))


def _ctx_len_for_layer(config, layer_idx, ctx_len):
    if _layer_type(config, layer_idx) != "sliding_attention":
        return int(ctx_len)
    sliding_window = int(getattr(config, "sliding_window", ctx_len))
    return int(min(sliding_window, ctx_len))


def _zero_kv_cache(config, ctx_len=CTX_LEN):
    """Build a zero-initialised past_key_values tuple for Gemma4."""
    n_layers = int(config.num_hidden_layers)
    cache = []
    for i in range(n_layers):
        n_kv = _kv_heads_for_layer(config, i)
        head_dim = _head_dim_for_layer(config, i)
        layer_ctx = _ctx_len_for_layer(config, i, ctx_len)
        cache.append(
            (
                torch.zeros(1, n_kv, layer_ctx, head_dim, dtype=torch.float32),
                torch.zeros(1, n_kv, layer_ctx, head_dim, dtype=torch.float32),
            )
        )
    return tuple(cache)


def _prefill_inputs(input_ids, config, ctx_len=CTX_LEN):
    """Build QEff-style prefill inputs for Gemma4."""
    seq = input_ids.shape[1]
    position_ids = torch.arange(seq, dtype=torch.long).unsqueeze(0)
    return {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "past_key_values": _zero_kv_cache(config, ctx_len),
    }


def _decode_inputs(next_token, decode_position, past_key_values):
    """Build a single-token decode input using the REAL past_key_values."""
    return {
        "input_ids": torch.tensor([[next_token]], dtype=torch.long),
        "position_ids": torch.tensor([[decode_position]], dtype=torch.long),
        "past_key_values": past_key_values,
    }


def _extract_next_token(logits):
    """
    Extract greedy next token. The QEff decoder path returns (batch, 1, vocab),
    so logits[0, -1, :] works for both (batch, seq, vocab) and (batch, 1, vocab).
    """
    return logits[0, -1, :].argmax(-1).item()


# ---------------------------------------------------------------------------
# Tests: HF Gemma4 baseline
# ---------------------------------------------------------------------------


@pytest.mark.causal_lm
class TestHFGemma4Baseline:
    """HF Gemma4 model runs correctly on CPU and produces valid logits."""

    def test_forward_returns_logits_with_expected_shape(self):
        model, cfg = make_tiny_gemma4()
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))
        with torch.no_grad():
            out = model(input_ids=input_ids)
        assert out.logits.shape[0] == 1 and out.logits.shape[-1] == VOCAB_SIZE, (
            f"Unexpected HF Gemma4 logits shape {out.logits.shape}; expected batch=1 and vocab={VOCAB_SIZE}"
        )
        assert out.logits.shape[1] in (1, PREFILL_LEN), (
            f"Unexpected HF Gemma4 sequence logits length {out.logits.shape[1]}; expected 1 or {PREFILL_LEN}"
        )

    def test_logits_are_finite(self):
        model, cfg = make_tiny_gemma4()
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))
        with torch.no_grad():
            out = model(input_ids=input_ids)
        assert torch.isfinite(out.logits).all()


# ---------------------------------------------------------------------------
# Tests: QEff Gemma4 architecture
# ---------------------------------------------------------------------------


@pytest.mark.causal_lm
class TestQEffGemma4Architecture:
    """QEff Gemma4 must use QEffGemma4ForConditionalGeneration after KVCacheTransform."""

    def test_qeff_wraps_without_error(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        assert qeff is not None
        assert hasattr(qeff, "model")

    def test_qeff_model_class_is_qeff_gemma4(self):
        model, cfg = make_tiny_gemma4()
        from QEfficient.transformers.models.gemma4.modeling_gemma4 import (
            QEffGemma4DecoderWrapper,
            QEffGemma4EncoderWrapper,
        )

        qeff = _make_qeff_gemma4(model)
        assert isinstance(qeff.lang_model.model, QEffGemma4DecoderWrapper), (
            f"Expected QEffGemma4DecoderWrapper, got {type(qeff.lang_model.model)}"
        )
        assert isinstance(qeff.vision_model.model, QEffGemma4EncoderWrapper), (
            f"Expected QEffGemma4EncoderWrapper, got {type(qeff.vision_model.model)}"
        )

    def test_qeff_model_is_eval_mode(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        assert not qeff.model.training

    def test_text_rotary_caches_cover_supported_context_and_match_hf(self):
        model, cfg = make_tiny_gemma4()
        hf_text_model = model.model.language_model
        position_ids = torch.tensor([[0, 1, 7, CTX_LEN - 1]], dtype=torch.long)
        hidden_states = torch.zeros(1, position_ids.shape[1], cfg.hidden_size)
        with torch.no_grad():
            expected_embeddings = {
                layer_type: hf_text_model.rotary_emb(hidden_states, position_ids, layer_type)
                for layer_type in ("full_attention", "sliding_attention")
            }

        qeff = _make_qeff_gemma4(model)
        text_model = qeff.lang_model.model.language_model

        for layer_type in ("full_attention", "sliding_attention"):
            for embedding_index, embedding_name in enumerate(("cos", "sin")):
                expected_head_dim = expected_embeddings[layer_type][embedding_index].shape[-1]
                cached_embedding = getattr(text_model, f"{layer_type}_{embedding_name}_cached")
                assert cached_embedding.shape == (text_model.rotary_emb.original_max_seq_len, expected_head_dim)
                torch.testing.assert_close(
                    cached_embedding[position_ids],
                    expected_embeddings[layer_type][embedding_index],
                )

    def test_text_forward_reuses_rotary_caches(self, mocker):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        text_model = qeff.lang_model.model.language_model
        rotary_forward = mocker.spy(text_model.rotary_emb, "forward")
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))

        with torch.no_grad():
            _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))

        rotary_forward.assert_not_called()

    def test_shared_kv_cache_uses_layer_type_key(self):
        model, cfg = make_tiny_gemma4(layer_types=["full_attention", "full_attention"], num_kv_shared_layers=1)
        qeff = _make_qeff_gemma4(model)
        layers = qeff.lang_model.model.language_model.layers
        assert layers[0].self_attn.store_full_length_kv
        assert layers[1].self_attn.is_kv_shared_layer
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))

        with torch.no_grad():
            _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))


# ---------------------------------------------------------------------------
# Tests: QEff Gemma4 logit shape (argmax-based extraction)
# ---------------------------------------------------------------------------


@pytest.mark.causal_lm
@pytest.mark.accuracy
class TestQEffGemma4LogitShape:
    """
    QEff Gemma4 language decoder uses position_ids.argmax to extract a single logit
    per batch item, returning (batch, 1, vocab).
    """

    def test_prefill_logits_shape_is_batch_1_vocab(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))
        with torch.no_grad():
            out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))
        assert out.logits.shape == (1, 1, VOCAB_SIZE), (
            f"QEffGemma4 prefill logits shape: expected (1, 1, {VOCAB_SIZE}), got {out.logits.shape}"
        )

    def test_decode_logits_shape_is_batch_1_vocab(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))
        with torch.no_grad():
            prefill_out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))
        prefill_token = _extract_next_token(prefill_out.logits)
        with torch.no_grad():
            decode_out = _qeff_forward(qeff, **_decode_inputs(prefill_token, PREFILL_LEN, prefill_out.past_key_values))
        assert decode_out.logits.shape == (1, 1, VOCAB_SIZE), (
            f"QEffGemma4 decode logits shape: expected (1, 1, {VOCAB_SIZE}), got {decode_out.logits.shape}"
        )


# ---------------------------------------------------------------------------
# Tests: QEff Gemma4 vision encoder
# ---------------------------------------------------------------------------


@pytest.mark.multimodal
@pytest.mark.accuracy
class TestQEffGemma4VisionEncoder:
    """QEff Gemma4 vision encoder path must produce stable, finite embeddings."""

    def test_encoder_forward_returns_3d_embeddings(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        with torch.no_grad():
            vision_embeds = _qeff_vision_forward(qeff)

        assert isinstance(vision_embeds, torch.Tensor)
        assert vision_embeds.ndim == 3, f"Expected vision_embeds rank=3, got shape={vision_embeds.shape}"
        assert vision_embeds.shape[2] == cfg.hidden_size, (
            f"Expected hidden dim {cfg.hidden_size}, got {vision_embeds.shape[2]}"
        )
        expected_mm_tokens = int(getattr(qeff.model.config, "mm_tokens_per_image", vision_embeds.shape[1]))
        assert vision_embeds.shape[1] == expected_mm_tokens, (
            f"Expected mm_tokens_per_image {expected_mm_tokens}, got {vision_embeds.shape[1]}"
        )

    def test_encoder_embeddings_are_finite(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        with torch.no_grad():
            vision_embeds = _qeff_vision_forward(qeff)
        assert torch.isfinite(vision_embeds).all(), "Gemma4 vision embeddings contain NaN/Inf"


# ---------------------------------------------------------------------------
# Tests: QEff Gemma4 accuracy vs HF
# ---------------------------------------------------------------------------


@pytest.mark.causal_lm
@pytest.mark.accuracy
class TestQEffGemma4AccuracyVsHF:
    """QEff Gemma4 must preserve HF greedy token and stay numerically close."""

    def test_prefill_token_matches_hf(self):
        model, cfg = make_tiny_gemma4()
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))

        with torch.no_grad():
            hf_token = model(input_ids=input_ids).logits[:, -1, :].argmax(-1).item()

        qeff = _make_qeff_gemma4(model)
        with torch.no_grad():
            qeff_out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))
        qeff_token = _extract_next_token(qeff_out.logits)

        assert hf_token == qeff_token, (
            f"Gemma4 prefill token mismatch: HF={hf_token}, QEff={qeff_token}. "
            "KVCacheTransform must not change the greedy prediction."
        )

    def test_prefill_logits_numerically_close_to_hf(self):
        model, cfg = make_tiny_gemma4()
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))

        with torch.no_grad():
            hf_logits = model(input_ids=input_ids).logits[:, -1, :]

        qeff = _make_qeff_gemma4(model)
        with torch.no_grad():
            qeff_out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))
        qeff_logits = qeff_out.logits[:, -1, :]

        hf_probs = F.softmax(hf_logits, dim=-1)
        qeff_probs = F.softmax(qeff_logits, dim=-1)
        max_diff = (hf_probs - qeff_probs).abs().max().item()
        assert max_diff < 1e-3, f"Gemma4 probability distribution mismatch: max_diff={max_diff:.6f} > 1e-3"


# ---------------------------------------------------------------------------
# Tests: QEff Gemma4 KV cache is written during prefill
# ---------------------------------------------------------------------------


@pytest.mark.causal_lm
@pytest.mark.accuracy
class TestQEffGemma4CacheWritten:
    """After prefill, the Gemma4 KV cache must contain non-zero values."""

    def test_past_key_values_not_none_after_prefill(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))
        with torch.no_grad():
            out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))
        assert out.past_key_values is not None, "Gemma4 past_key_values is None after prefill"

    def test_cache_is_non_zero_after_prefill(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))
        with torch.no_grad():
            out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))

        pkv = out.past_key_values
        assert isinstance(pkv, (list, tuple)), f"Gemma4 expected tuple/list past_key_values, got {type(pkv)}"
        assert len(pkv) == cfg.num_hidden_layers, (
            f"Gemma4 expected {cfg.num_hidden_layers} cache layers, got {len(pkv)}"
        )
        layer0_keys = pkv[0][0]
        assert layer0_keys is not None, "Gemma4 layer-0 keys are None after prefill"
        prefill_span = min(PREFILL_LEN, layer0_keys.shape[-2])
        prefill_slice = layer0_keys[0, :, :prefill_span, :]
        assert not torch.all(prefill_slice == 0.0), "Gemma4 KV cache is all-zeros after prefill"


# ---------------------------------------------------------------------------
# Tests: QEff Gemma4 prefill -> decode handoff with REAL cache
# ---------------------------------------------------------------------------


@pytest.mark.causal_lm
@pytest.mark.accuracy
class TestQEffGemma4PrefillDecodeHandoff:
    """Gemma4 prefill -> decode handoff with the REAL cache."""

    def test_decode_with_real_cache_produces_valid_token(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))

        with torch.no_grad():
            prefill_out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))
        prefill_token = _extract_next_token(prefill_out.logits)

        with torch.no_grad():
            decode_out = _qeff_forward(qeff, **_decode_inputs(prefill_token, PREFILL_LEN, prefill_out.past_key_values))

        dec_token = _extract_next_token(decode_out.logits)
        assert 0 <= dec_token < VOCAB_SIZE, f"Gemma4 decode token {dec_token} out of range [0, {VOCAB_SIZE})"

    def test_decode_with_real_cache_returns_finite_logits(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))

        with torch.no_grad():
            prefill_out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))
        prefill_token = _extract_next_token(prefill_out.logits)

        with torch.no_grad():
            decode_out = _qeff_forward(qeff, **_decode_inputs(prefill_token, PREFILL_LEN, prefill_out.past_key_values))

        assert torch.isfinite(decode_out.logits).all(), "Gemma4 decode logits contain NaN/Inf after real-cache handoff"

    def test_three_decode_steps_all_valid(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))

        with torch.no_grad():
            prefill_out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))

        token = _extract_next_token(prefill_out.logits)
        current_past = prefill_out.past_key_values
        decode_pos = PREFILL_LEN
        decode_tokens = []

        for _ in range(3):
            with torch.no_grad():
                out = _qeff_forward(qeff, **_decode_inputs(token, decode_pos, current_past))
            token = _extract_next_token(out.logits)
            decode_tokens.append(token)
            current_past = out.past_key_values
            decode_pos += 1

        assert len(decode_tokens) == 3
        for i, tok in enumerate(decode_tokens):
            assert 0 <= tok < VOCAB_SIZE, f"Gemma4 decode step {i}: token {tok} out of range"

    def test_three_decode_steps_all_finite(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))

        with torch.no_grad():
            prefill_out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))

        token = _extract_next_token(prefill_out.logits)
        current_past = prefill_out.past_key_values
        decode_pos = PREFILL_LEN

        for step in range(3):
            with torch.no_grad():
                out = _qeff_forward(qeff, **_decode_inputs(token, decode_pos, current_past))
            assert torch.isfinite(out.logits).all(), f"Gemma4 decode step {step}: logits contain NaN/Inf"
            token = _extract_next_token(out.logits)
            current_past = out.past_key_values
            decode_pos += 1

    def test_decode_is_deterministic(self):
        import copy

        model, cfg = make_tiny_gemma4()
        model_copy = copy.deepcopy(model)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))

        def _run(m):
            qeff = _make_qeff_gemma4(m)
            with torch.no_grad():
                prefill_out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))
            token = _extract_next_token(prefill_out.logits)
            current_past = prefill_out.past_key_values
            tokens = []
            for pos in range(PREFILL_LEN, PREFILL_LEN + 3):
                with torch.no_grad():
                    out = _qeff_forward(qeff, **_decode_inputs(token, pos, current_past))
                token = _extract_next_token(out.logits)
                tokens.append(token)
                current_past = out.past_key_values
            return tokens

        tokens1 = _run(model)
        tokens2 = _run(model_copy)
        assert tokens1 == tokens2, f"Gemma4 decode is not deterministic: {tokens1} vs {tokens2}"

    def test_real_cache_differs_from_zero_cache(self):
        """
        Decode token using the REAL prefill cache should differ from decode token
        using ZERO cache for at least one seed.
        """
        model, cfg = make_tiny_gemma4()
        found_difference = False

        for seed in range(8):
            torch.manual_seed(seed)
            qeff = _make_qeff_gemma4(model)
            input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))

            with torch.no_grad():
                prefill_out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))
            prefill_token = _extract_next_token(prefill_out.logits)
            real_cache = prefill_out.past_key_values

            with torch.no_grad():
                out_real = _qeff_forward(qeff, **_decode_inputs(prefill_token, PREFILL_LEN, real_cache))
            real_token = _extract_next_token(out_real.logits)

            with torch.no_grad():
                out_zero = _qeff_forward(qeff, **_decode_inputs(prefill_token, PREFILL_LEN, _zero_kv_cache(cfg)))
            zero_token = _extract_next_token(out_zero.logits)

            if real_token != zero_token:
                found_difference = True
                break

        assert found_difference, (
            "Gemma4 real-cache decode always matched zero-cache decode across 8 seeds. "
            "The KV cache may not be influencing output."
        )

    def test_decode_position_advances_strictly(self):
        model, cfg = make_tiny_gemma4()
        qeff = _make_qeff_gemma4(model)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, PREFILL_LEN))

        with torch.no_grad():
            prefill_out = _qeff_forward(qeff, **_prefill_inputs(input_ids, cfg))

        token = _extract_next_token(prefill_out.logits)
        current_past = prefill_out.past_key_values
        positions_used = [PREFILL_LEN - 1]

        for _ in range(4):
            next_pos = positions_used[-1] + 1
            decode_in = _decode_inputs(token, next_pos, current_past)
            assert decode_in["position_ids"].item() == next_pos
            positions_used.append(next_pos)

            with torch.no_grad():
                out = _qeff_forward(qeff, **decode_in)
            token = _extract_next_token(out.logits)
            current_past = out.past_key_values

        for i in range(1, len(positions_used)):
            assert positions_used[i] > positions_used[i - 1], (
                f"Gemma4 positions not strictly increasing: {positions_used}"
            )


# ---------------------------------------------------------------------------
# MTP (multi-token prediction): Gemma4 target + assistant drafter
# ---------------------------------------------------------------------------

MTP_K = 3


def _mtp_target():
    model, _ = make_tiny_gemma4()
    return QEFFAutoModelForImageTextToText(model, kv_offload=True, qaic_config={"mtp_tlm": True})


def _mtp_lang_specs(qeff, prefill_seq_len=PREFILL_LEN, num_speculative_tokens=MTP_K):
    specs, _ = qeff.model.get_specializations(
        batch_size=1,
        prefill_seq_len=prefill_seq_len,
        ctx_len=CTX_LEN,
        img_size=16,
        kv_offload=True,
        num_speculative_tokens=num_speculative_tokens,
    )
    return specs["lang"]


def make_tiny_assistant(target_text_config, num_centroids=10, top_k=2, ordered_embeddings=True):
    """Tiny Gemma4 assistant whose shared-KV geometry (KV heads, head_dim) matches the tiny target.

    ``ordered_embeddings`` selects the centroid-routed output head (as gemma-4-e2b-it-assistant); without it the
    head is a dense lm_head (as gemma-4-31b-it-assistant).
    """
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4_assistant.configuration_gemma4_assistant import Gemma4AssistantConfig
    from transformers.models.gemma4_assistant.modeling_gemma4_assistant import Gemma4AssistantForCausalLM

    text_config = Gemma4TextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=target_text_config.num_key_value_heads,
        head_dim=32,
        global_head_dim=32,
        vocab_size=VOCAB_SIZE,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=target_text_config.sliding_window,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=0,
        max_position_embeddings=CTX_LEN,
    )
    config = Gemma4AssistantConfig(
        text_config=text_config,
        backbone_hidden_size=target_text_config.hidden_size,
        use_ordered_embeddings=ordered_embeddings,
        num_centroids=num_centroids,
        centroid_intermediate_top_k=top_k,
    )
    config.get_text_config()._attn_implementation = "eager"
    model = Gemma4AssistantForCausalLM(config).eval()
    if ordered_embeddings:
        with torch.no_grad():
            model.masked_embedding.token_ordering.copy_(torch.randperm(VOCAB_SIZE))
    return model


def _attach_target_embedding(model, hidden_size):
    model.target_embed_tokens = torch.nn.Embedding(VOCAB_SIZE, hidden_size)
    model.target_embed_scale = float(hidden_size) ** 0.5
    return model


def _ring_case(model, batch, ctx_len, cache_len, valid_lens, seed=0):
    """Shared KV in the target's retained layout plus, per request, the contiguous KV HF's assistant expects.

    In-window keys are small (near-uniform attention, so one wrong boundary key is visible); every other slot is
    garbage standing for stale, rejected or unwritten entries.
    """
    generator = torch.Generator().manual_seed(seed)
    rnd = lambda *shape: torch.randn(*shape, generator=generator)  # noqa: E731
    window = model.config.get_text_config().sliding_window
    shapes = model._shared_kv_shapes(batch, ctx_len, cache_len)
    full_k, full_v = rnd(*shapes["full_attention"]) * 0.05, rnd(*shapes["full_attention"])
    slid_k, slid_v = rnd(*shapes["sliding_attention"]) * 0.05, rnd(*shapes["sliding_attention"])
    true_kv = []
    for b, valid in enumerate(valid_lens):
        full_k[b, :, valid:], full_v[b, :, valid:] = (
            rnd(*full_k[b, :, valid:].shape) * 20,
            rnd(*full_v[b, :, valid:].shape) * 20,
        )
        slots = [p % cache_len for p in range(max(0, valid - window), valid)]
        outside = torch.ones(cache_len, dtype=torch.bool)
        outside[slots] = False
        slid_k[b, :, outside] = rnd(*slid_k[b, :, outside].shape) * 20
        slid_v[b, :, outside] = rnd(*slid_v[b, :, outside].shape) * 20
        true_kv.append(
            (
                full_k[b : b + 1, :, :valid],
                full_v[b : b + 1, :, :valid],
                slid_k[b : b + 1, :, slots],
                slid_v[b : b + 1, :, slots],
            )
        )
    hidden = model.config.backbone_hidden_size
    inputs = {
        "inputs_embeds": rnd(batch, 1, 2 * hidden),
        "position_ids": torch.tensor([[v - 1] for v in valid_lens]),
        "full_attention_key": full_k,
        "full_attention_value": full_v,
        "sliding_attention_key": slid_k,
        "sliding_attention_value": slid_v,
        "shared_kv_valid_len": torch.tensor([[v] for v in valid_lens]),
    }
    return inputs, true_kv


def _hf_draft_reference(hf_model, target_embeddings, inputs, true_kv, steps):
    """transformers' SinglePositionMultiTokenCandidateGenerator loop, per request, on contiguous KV.

    Returns the draft tokens ``[batch, steps]`` and the first step's logits and (projected) hidden state.
    """
    tokens, logits, hidden = [], [], []
    for b, (full_k, full_v, slid_k, slid_v) in enumerate(true_kv):
        embeds, request_tokens = inputs["inputs_embeds"][b : b + 1], []
        for step in range(steps):
            out = hf_model(
                inputs_embeds=embeds,
                position_ids=inputs["position_ids"][b : b + 1],
                shared_kv_states={"full_attention": (full_k, full_v), "sliding_attention": (slid_k, slid_v)},
            )
            token = out.logits.argmax(-1)
            request_tokens.append(token)
            if step == 0:
                logits.append(out.logits)
                hidden.append(out.last_hidden_state)
            embeds = torch.cat([target_embeddings(token), out.last_hidden_state], dim=-1)
        tokens.append(torch.cat(request_tokens, dim=-1))
    return torch.cat(tokens), torch.cat(logits), torch.cat(hidden)


def _qeff_first_step(drafter, inputs):
    """The drafter's first step over the retained ring layout, with the vocabulary-wide logits HF returns."""
    from QEfficient.transformers.models.gemma4_assistant.modeling_gemma4_assistant import build_static_shared_kv_masks

    masks = build_static_shared_kv_masks(
        drafter.config.get_text_config(),
        inputs["inputs_embeds"],
        inputs["shared_kv_valid_len"],
        inputs["full_attention_key"].shape[2],
        inputs["sliding_attention_key"].shape[2],
    )
    hidden = drafter.model(
        input_ids=None,
        inputs_embeds=drafter.pre_projection(inputs["inputs_embeds"]),
        attention_mask=masks,
        position_ids=inputs["position_ids"],
        shared_kv_states={
            "full_attention": (inputs["full_attention_key"], inputs["full_attention_value"]),
            "sliding_attention": (inputs["sliding_attention_key"], inputs["sliding_attention_value"]),
        },
        use_cache=False,
    ).last_hidden_state
    if drafter.config.use_ordered_embeddings:
        logits = drafter.masked_embedding(hidden, drafter.lm_head.weight)
    else:
        logits = drafter.lm_head(hidden)
    return logits, drafter.post_projection(hidden)


def _qeff_drafter(hf_model):
    """QEff drafter built from a copy of ``hf_model`` through the same transform the auto class applies."""
    from QEfficient.transformers.models.pytorch_transforms import MTPDLMTransform

    model, transformed = MTPDLMTransform.apply(copy.deepcopy(hf_model))
    assert transformed
    return _attach_target_embedding(model, model.config.backbone_hidden_size)


def test_gemma4_mtp_tlm_contract():
    from QEfficient.transformers.models.gemma4.modeling_gemma4 import get_block_window_cache_len

    qeff = _mtp_target()
    assert qeff.model.model.language_model.mtp_tlm is True
    assert qeff.lang_model.hash_params["mtp_tlm"] is True
    assert qeff.lang_model.hash_params["mtp_cache_protocol"]
    # like DFlash's dflash_block_size, the speculation depth is a compile option: the exported graph is the same
    assert not any("speculative" in key or "block_size" in key for key in qeff.lang_model.hash_params)

    prefill, decode = _mtp_lang_specs(qeff)
    capacity = get_block_window_cache_len(8, CTX_LEN, PREFILL_LEN, MTP_K + 1)
    # chunked prefill: no room is reserved for image tokens, and the sliding ring is widened by the chunk
    assert (prefill["seq_len"], prefill["num_logits_to_keep"]) == (PREFILL_LEN, 1)
    assert (decode["seq_len"], decode["num_logits_to_keep"]) == (MTP_K + 1, MTP_K + 1)
    assert prefill["sliding_window"] == decode["sliding_window"] == capacity == 15
    assert qeff.model.get_output_names(kv_offload=True)["lang"][-3:] == [
        "target_hidden_states",
        "on_device_sample",
        "on_device_embedding",
    ]

    stock_model, _ = make_tiny_gemma4()
    stock = QEFFAutoModelForImageTextToText(stock_model, kv_offload=True)
    assert not stock.mtp_tlm
    assert _mtp_lang_specs(stock)[1]["seq_len"] == "1"
    assert "on_device_sample" not in stock.model.get_output_names(kv_offload=True)["lang"]


def test_gemma4_mtp_tlm_rejects_unsupported_targets():
    from QEfficient.transformers.models.pytorch_transforms import MTPTLMTransform

    model, _ = make_tiny_gemma4()
    with pytest.raises(ValueError, match="DFlash"):
        QEFFAutoModelForImageTextToText(model, kv_offload=True, qaic_config={"mtp_tlm": True, "target_layer_ids": [1]})
    with pytest.raises(NotImplementedError, match="only supports Gemma4"):
        MTPTLMTransform.apply(SimpleNamespace(config=SimpleNamespace(model_type="llama")), {"mtp_tlm": True})
    assert MTPTLMTransform.apply(model, {"target_layer_ids": [1]}) == (model, False)


@pytest.mark.parametrize(
    "mtp, num_speculative_tokens, message",
    [
        (True, None, "MTP TLM requires an integer num_speculative_tokens"),
        (True, 0, "MTP TLM requires an integer num_speculative_tokens"),
        (True, 2.0, "MTP TLM requires an integer num_speculative_tokens"),
        (False, 3, "only supported for MTP targets"),
    ],
)
def test_gemma4_mtp_compile_validates_num_speculative_tokens(monkeypatch, mtp, num_speculative_tokens, message):
    model, _ = make_tiny_gemma4()
    qeff = QEFFAutoModelForImageTextToText(model, kv_offload=True, qaic_config={"mtp_tlm": True} if mtp else None)
    monkeypatch.setattr(qeff.lang_model, "_compile", lambda **kwargs: pytest.fail("compiled an invalid request"))
    with pytest.raises(ValueError, match=message):
        qeff.compile(
            prefill_seq_len=PREFILL_LEN,
            ctx_len=CTX_LEN,
            skip_vision=True,
            num_cores=16,
            num_speculative_tokens=num_speculative_tokens,
        )


@pytest.mark.parametrize("prompt_length", [2, 10, 22])
def test_gemma4_mtp_verification_matches_sequential(prompt_length):
    torch.manual_seed(7)
    qeff = _mtp_target()
    wrapper = qeff.lang_model.model
    config = qeff.model.config.text_config
    cache = qeff.model.get_dummy_pkv_cache(config, batch_size=1, seq_len=CTX_LEN)
    capacity = _mtp_lang_specs(qeff)[1]["sliding_window"]
    for index, kind in enumerate(config.layer_types):
        if kind == "sliding_attention":
            cache[index] = tuple(t[:, :, :capacity].clone() for t in cache[index])

    def run(ids, position, state, num_logits=None):
        count = len(ids)
        return wrapper(
            input_ids=torch.tensor([ids]),
            position_ids=torch.arange(position, position + count).view(1, -1),
            vision_embeds=torch.zeros(1, 16, config.hidden_size),
            image_idx=torch.zeros((1, 1), dtype=torch.int64),
            mm_token_type_ids=torch.zeros((1, count), dtype=torch.int64),
            past_key_values=state,
            num_logits_to_keep=None if num_logits is None else torch.zeros((num_logits, 1), dtype=torch.int64),
        )

    with torch.no_grad():
        for position in range(prompt_length):
            cache = run([20 + position], position, cache)[3]
        reference_cache = copy.deepcopy(cache)
        block_ids = [40, 41, 42, 43]
        block = run(block_ids, prompt_length, cache, num_logits=MTP_K + 1)
        sequential = []
        for offset, token in enumerate(block_ids):
            output = run([token], prompt_length + offset, reference_cache)
            reference_cache = output[3]
            sequential.append(output)
            if offset == 0:
                seed_cache = copy.deepcopy(reference_cache)
        last_only = run(block_ids, prompt_length, copy.deepcopy(cache), num_logits=1)
        # a padded chunk keeps the last valid position, not the last row
        padded = wrapper(
            input_ids=torch.tensor([block_ids[:2] + [0, 0]]),
            position_ids=torch.tensor([[prompt_length, prompt_length + 1, -1, -1]]),
            vision_embeds=torch.zeros(1, 16, config.hidden_size),
            image_idx=torch.zeros((1, 1), dtype=torch.int64),
            mm_token_type_ids=torch.zeros((1, 4), dtype=torch.int64),
            past_key_values=copy.deepcopy(cache),
            num_logits_to_keep=torch.zeros((1, 1), dtype=torch.int64),
        )

    logits, _, _, retained, hidden, sample, embedding = block
    assert logits.shape == (1, MTP_K + 1, VOCAB_SIZE) and hidden.shape == (1, MTP_K + 1, config.hidden_size)
    torch.testing.assert_close(logits, torch.cat([out[0] for out in sequential], dim=1), atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(hidden, torch.cat([out[4] for out in sequential], dim=1), atol=2e-4, rtol=2e-4)
    assert torch.equal(sample, torch.cat([out[5] for out in sequential], dim=1))
    assert torch.equal(sample, logits.argmax(-1))
    torch.testing.assert_close(embedding, qeff.model.get_input_embeddings()(sample))
    assert last_only[0].shape == (1, 1, VOCAB_SIZE) and last_only[4].shape == (1, 1, config.hidden_size)
    torch.testing.assert_close(last_only[0], logits[:, -1:], atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(padded[0], logits[:, 1:2], atol=2e-4, rtol=2e-4)

    # The drafter reads the retained sliding ring: after a verification block, every in-window key of the
    # committed prefix (up to and including the first block token) must equal the sequentially built one.
    committed = prompt_length  # position of the first block token; its successors are the rejected drafts
    window = config.sliding_window
    for index, kind in enumerate(config.layer_types):
        if kind != "sliding_attention":
            continue
        slots = [p % capacity for p in range(max(0, committed - window + 1), committed + 1)]
        for got, expected in zip(retained[index], seed_cache[index]):
            torch.testing.assert_close(got[:, :, slots], expected[:, :, slots], atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("ordered_embeddings", [True, False], ids=["centroid-head", "dense-head"])
@pytest.mark.parametrize(
    "batch, ctx_len, cache_len, valid_lens",
    [(1, 24, 12, [5]), (1, 32, 15, [20]), (1, 32, 32, [20]), (2, 32, 15, [31, 3])],
)
def test_gemma4_mtp_drafter_matches_hf_on_retained_ring(batch, ctx_len, cache_len, valid_lens, ordered_embeddings):
    """All draft steps of one call match transformers' single-position loop on contiguous KV; the first step's
    continuous outputs match too, so a window-boundary error in the ring masks cannot hide behind the argmax."""
    torch.manual_seed(3)
    hf_model = make_tiny_assistant(make_tiny_gemma4()[1], ordered_embeddings=ordered_embeddings)
    drafter = _qeff_drafter(hf_model)
    drafter.num_draft_steps = MTP_K
    inputs, true_kv = _ring_case(drafter, batch, ctx_len, cache_len, valid_lens)
    with torch.no_grad():
        ref_tokens, ref_logits, ref_hidden = _hf_draft_reference(
            hf_model, drafter.get_target_embeddings, inputs, true_kv, MTP_K
        )
        tokens = drafter(**inputs)
        logits, hidden = _qeff_first_step(drafter, inputs)
        # the same request without its oldest in-window key must differ clearly, or this test could not see a
        # window-boundary error
        full_k, full_v, slid_k, slid_v = true_kv[0]
        if slid_k.shape[2] > 1:
            truncated = hf_model(
                inputs_embeds=inputs["inputs_embeds"][:1],
                position_ids=inputs["position_ids"][:1],
                shared_kv_states={
                    "full_attention": (full_k, full_v),
                    "sliding_attention": (slid_k[:, :, 1:], slid_v[:, :, 1:]),
                },
            )
            assert (truncated.last_hidden_state - ref_hidden[:1]).abs().max() > 20 * 1e-4
    torch.testing.assert_close(logits, ref_logits, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(hidden, ref_hidden, atol=1e-4, rtol=1e-4)
    assert tokens.shape == (batch, MTP_K) and tokens.dtype == torch.int64
    assert torch.equal(tokens, ref_tokens)


def test_gemma4_mtp_greedy_tokens_match_vocabulary_argmax():
    """The drafter finds its greedy token without an ArgMax over the whole vocabulary."""
    from QEfficient.transformers.models.gemma4_assistant.modeling_gemma4_assistant import first_argmax

    torch.manual_seed(1)
    logits = torch.randn(3, 2, 1000)
    logits[0, 0, [10, 700]] = 50.0  # tie across chunks
    logits[1, 1, [256, 257]] = 50.0  # tie inside a chunk
    logits[2, 0, 999] = 50.0  # maximum in the padded last chunk
    for chunk in (64, 256, 300, 1000, 4096):
        assert torch.equal(first_argmax(logits, chunk), logits.argmax(-1)), chunk

    centroid = _qeff_drafter(make_tiny_assistant(make_tiny_gemma4()[1]))
    embedder, weight = centroid.masked_embedding, centroid.lm_head.weight
    hidden = torch.randn(4, 1, centroid.config.get_text_config().hidden_size)
    with torch.no_grad():
        assert torch.equal(embedder.greedy_tokens(hidden, weight), embedder(hidden, weight).argmax(-1))
        # two selected tokens with the same maximum logit: either one is a greedy token
        candidate_logits, token_ids = embedder.candidate_logits(hidden[:1], weight)
        best = token_ids[0, 0, candidate_logits[0, 0].argmax()]
        weight[token_ids[0, 0].min()] = weight[best]
        full = embedder(hidden[:1], weight)
        assert full[0, 0, embedder.greedy_tokens(hidden[:1], weight).item()] == full[0, 0].max()

    dense = _qeff_drafter(make_tiny_assistant(make_tiny_gemma4()[1], ordered_embeddings=False))
    with torch.no_grad():
        assert torch.equal(dense.greedy_tokens(hidden), dense.lm_head(hidden).argmax(-1))


def _save_target_embedding(directory, key, weight):
    from safetensors.torch import save_file

    directory.mkdir()
    save_file({key: weight.contiguous()}, str(directory / "model.safetensors"))
    return str(directory)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_gemma4_mtp_target_embedding_transform(tmp_path, dtype):
    """The injected target table follows the drafter's precision (as DFlash's injected modules do) and every
    unusable checkpoint fails loudly instead of leaving the drafter without its embedding."""
    from QEfficient.transformers.models.pytorch_transforms import MTPDLMTargetEmbeddingTransform, MTPDLMTransform

    text_config = make_tiny_gemma4()[1]
    hidden = text_config.hidden_size
    weight = torch.randn(VOCAB_SIZE, hidden)
    default_repo = _save_target_embedding(tmp_path / "target", "model.language_model.embed_tokens.weight", weight)
    custom_repo = _save_target_embedding(tmp_path / "custom", "custom.embedding", weight)
    wrong_repo = _save_target_embedding(tmp_path / "wrong", "model.embed_tokens.weight", weight[:, :-1])

    drafter = make_tiny_assistant(text_config).to(dtype)
    model, applied = MTPDLMTargetEmbeddingTransform.apply(drafter, {"mtp_tlm_repo": default_repo})
    assert applied and model.target_embed_tokens.weight.dtype == dtype
    torch.testing.assert_close(model.target_embed_tokens.weight, weight.to(dtype))
    assert model.target_embed_scale == hidden**0.5
    custom = {"mtp_tlm_repo": custom_repo, "mtp_tlm_embedding_key": "custom.embedding"}
    assert MTPDLMTargetEmbeddingTransform.apply(make_tiny_assistant(text_config), custom)[1]

    with pytest.raises(ValueError, match="mtp_tlm_repo"):
        MTPDLMTargetEmbeddingTransform.apply(make_tiny_assistant(text_config), {})
    with pytest.raises(ValueError, match="could not load the target embedding"):
        MTPDLMTargetEmbeddingTransform.apply(make_tiny_assistant(text_config), {"mtp_tlm_repo": custom_repo})
    with pytest.raises(ValueError, match="is not the target of this assistant"):
        MTPDLMTargetEmbeddingTransform.apply(make_tiny_assistant(text_config), {"mtp_tlm_repo": wrong_repo})
    bare, _ = MTPDLMTransform.apply(make_tiny_assistant(text_config))
    with pytest.raises(ValueError, match="embedding table is missing"):
        bare.get_target_embeddings(torch.tensor([[1]]))

    # the drafter runs in the precision it was loaded in, injected table included (two steps feed it back)
    drafter, _ = MTPDLMTransform.apply(model)
    drafter.num_draft_steps = 2
    inputs, _ = _ring_case(drafter, batch=1, ctx_len=CTX_LEN, cache_len=15, valid_lens=[20])
    inputs = {name: value.to(dtype) if value.is_floating_point() else value for name, value in inputs.items()}
    with torch.no_grad():
        tokens = drafter(**inputs)
        embedding = drafter.get_target_embeddings(tokens)
    assert tokens.shape == (1, 2) and tokens.dtype == torch.int64
    assert ((tokens >= 0) & (tokens < VOCAB_SIZE)).all()
    assert embedding.dtype == dtype and torch.isfinite(embedding.float()).all()


@pytest.mark.parametrize(
    "prefill_seq_len, num_speculative_tokens, message",
    [(PREFILL_LEN, 0, "num_speculative_tokens"), (PREFILL_LEN, None, "num_speculative_tokens"), (0, MTP_K, "prefill")],
)
def test_gemma4_mtp_drafter_compile_validates_target_values(
    monkeypatch, prefill_seq_len, num_speculative_tokens, message
):
    from QEfficient import QEFFAutoModelForMTPDraft

    drafter = QEFFAutoModelForMTPDraft(_qeff_drafter(make_tiny_assistant(make_tiny_gemma4()[1])))
    monkeypatch.setattr(drafter, "_compile", lambda **kwargs: pytest.fail("compiled an invalid request"))
    with pytest.raises(ValueError, match=message):
        drafter.compile(ctx_len=CTX_LEN, prefill_seq_len=prefill_seq_len, num_speculative_tokens=num_speculative_tokens)


def test_gemma4_mtp_export_hashes_cover_the_mtp_contract(tmp_path):
    """Everything that changes an MTP graph or its injected weights reaches the export hash (see the DFlash TLM/DLM
    hash regressions): the MTP target flag, and the drafter's target-embedding source and tensor name."""
    from QEfficient import QEFFAutoModelForMTPDraft
    from QEfficient.transformers.models.pytorch_transforms import MTPDLMTargetEmbeddingTransform
    from QEfficient.utils.hash_utils import create_export_hash

    def export_hash(params):
        return create_export_hash(model_params=copy.deepcopy(params))[0]

    model, text_config = make_tiny_gemma4()
    stock = QEFFAutoModelForImageTextToText(copy.deepcopy(model), kv_offload=True)
    target = QEFFAutoModelForImageTextToText(model, kv_offload=True, qaic_config={"mtp_tlm": True})
    assert export_hash(stock.lang_model.hash_params) != export_hash(target.lang_model.hash_params)
    assert "mtp_tlm" not in stock.lang_model.hash_params

    weight = torch.randn(VOCAB_SIZE, text_config.hidden_size)
    key = "model.language_model.embed_tokens.weight"
    first = _save_target_embedding(tmp_path / "first", key, weight)
    second = _save_target_embedding(tmp_path / "second", key, weight)

    def drafter_hash(steps=MTP_K, **qaic_config):
        torch.manual_seed(0)
        drafter, _ = MTPDLMTargetEmbeddingTransform.apply(make_tiny_assistant(text_config), qaic_config)
        qeff = QEFFAutoModelForMTPDraft(drafter, qaic_config=qaic_config)
        qeff._set_num_draft_steps(steps)
        return export_hash(qeff.hash_params)

    assert drafter_hash(mtp_tlm_repo=first) == drafter_hash(mtp_tlm_repo=first)
    hashes = {
        drafter_hash(mtp_tlm_repo=first),
        drafter_hash(mtp_tlm_repo=second),
        drafter_hash(mtp_tlm_repo=first, mtp_tlm_embedding_key=key),
        drafter_hash(steps=MTP_K + 1, mtp_tlm_repo=first),  # the draft steps are unrolled in the graph
    }
    assert len(hashes) == 4


def test_gemma4_mtp_drafter_export_fixes_draft_steps(monkeypatch, tmp_path):
    """The draft steps are part of the exported graph: export needs them, and an exported drafter cannot be
    compiled for another number of steps."""
    from QEfficient import QEFFAutoModelForMTPDraft

    drafter = QEFFAutoModelForMTPDraft(_qeff_drafter(make_tiny_assistant(make_tiny_gemma4()[1])))
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        drafter.export(tmp_path / "no-steps")
    drafter.export(tmp_path / "drafter", num_speculative_tokens=MTP_K, offload_pt_weights=False)
    assert drafter.model.num_draft_steps == MTP_K
    monkeypatch.setattr(drafter, "_compile", lambda **kwargs: pytest.fail("compiled a stale graph"))
    with pytest.raises(ValueError, match=f"exported for num_speculative_tokens={MTP_K}"):
        drafter.compile(ctx_len=CTX_LEN, prefill_seq_len=PREFILL_LEN, num_speculative_tokens=MTP_K + 1)


def test_gemma4_mtp_drafter_keeps_hf_classes_untouched():
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    from transformers.models.gemma4_assistant.modeling_gemma4_assistant import Gemma4AssistantMaskedEmbedder

    from QEfficient.transformers.models.gemma4_assistant.modeling_gemma4_assistant import (
        QEffGemma4AssistantMaskedEmbedder,
        QEffGemma4AssistantRMSNorm,
    )

    hf_model = make_tiny_assistant(make_tiny_gemma4()[1])
    drafter = _qeff_drafter(hf_model)
    assert any(type(m) is QEffGemma4AssistantRMSNorm for m in drafter.modules())
    assert type(drafter.masked_embedding) is QEffGemma4AssistantMaskedEmbedder
    # per-instance swap: the source model and the HF classes are unchanged
    assert not any(type(m) is QEffGemma4AssistantRMSNorm for m in hf_model.modules())
    assert type(hf_model.masked_embedding) is Gemma4AssistantMaskedEmbedder
    assert Gemma4RMSNorm._norm is not QEffGemma4AssistantRMSNorm._norm


class _FakeQpcSession:
    """Just enough of QAICInferenceSession for the MTP runtime: bound inputs persist, an empty buffer skips."""

    FLOAT32, INT64 = 1, 2
    aic_to_np_dtype_mapping = {1: "float32", 2: "int64"}

    def __init__(self, bindings, inputs, outputs, allowed_shapes=()):
        import numpy as np

        self._np = np
        self._names = list(bindings)
        self.binding_index_map = {name: i for i, name in enumerate(self._names)}
        self.bindings = [SimpleNamespace(dims=bindings[n][0], type=bindings[n][1]) for n in self._names]
        self._inputs, self._outputs = list(inputs), list(outputs)
        self.allowed_shapes = [
            [(None, shape.get(name, bindings[name][0])) for name in self._names] for shape in allowed_shapes
        ]
        self.bound, self.skipped = {}, set()
        self.bind_counts = Counter()

    input_names = property(lambda self: list(self._inputs))
    output_names = property(lambda self: list(self._outputs))

    def set_buffers(self, buffers):
        for name, array in buffers.items():
            assert name in self.binding_index_map, name
            if array.size == 0:
                self.skipped.add(name)
            else:
                self.skipped.discard(name)
                self.bound[name] = array
                self.bind_counts[name] += 1

    def skip_buffers(self, names):
        self.set_buffers({name: self._np.array([]) for name in names})


class _CpuTlmSession(_FakeQpcSession):
    """The exported language decoder with its KV held 'on device' between calls.

    Mirrors two runtime rules of the compiled QPC: a non-retained output cannot be skipped, and an output whose
    shape has a symbolic axis only carries its real shape in the specialization, not in the default binding.
    """

    PER_POSITION = ("logits", "on_device_sample", "target_hidden_states", "on_device_embedding")

    def __init__(self, qeff, prefill_len, block_size):
        config = qeff.model.config.text_config
        self.wrapper = qeff.lang_model.model
        capacity = _mtp_lang_specs(qeff, prefill_len, block_size - 1)[0]["sliding_window"]
        self.state = qeff.model.get_dummy_pkv_cache(config, batch_size=1, seq_len=CTX_LEN)
        for index, kind in enumerate(config.layer_types):
            if kind == "sliding_attention":
                self.state[index] = [t[:, :, :capacity].clone() for t in self.state[index]]
        hidden, f32, i64 = config.hidden_size, self.FLOAT32, self.INT64
        bindings = {
            "input_ids": ((1, prefill_len), i64),
            "position_ids": ((1, prefill_len), i64),
            "mm_token_type_ids": ((1, prefill_len), i64),
            "vision_embeds": ((1, 16, hidden), f32),
            "image_idx": ((1, 1), i64),
            "num_logits_to_keep": ((1, 1), i64),
            # misleading default dims, like a QPC output with a symbolic axis
            "logits": ((1, 1, block_size * VOCAB_SIZE), f32),
            "image_idx_output": ((1, 1), i64),
            "target_hidden_states": ((1, 1, block_size * hidden), f32),
            "on_device_sample": ((1, block_size), i64),
            "on_device_embedding": ((1, 1, block_size * hidden), f32),
        }
        inputs = ["input_ids", "position_ids", "mm_token_type_ids", "vision_embeds", "image_idx", "num_logits_to_keep"]
        outputs = ["logits", "image_idx_output", "target_hidden_states", "on_device_sample", "on_device_embedding"]
        for index, (key, value) in enumerate(self.state):
            for kind, tensor in (("key", key), ("value", value)):
                bindings[f"past_{kind}.{index}"] = (tuple(tensor.shape), f32)
                bindings[f"past_{kind}.{index}_RetainedState"] = (tuple(tensor.shape), f32)
                inputs.append(f"past_{kind}.{index}")
                outputs.append(f"past_{kind}.{index}_RetainedState")
        sequence = {"input_ids", "position_ids", "mm_token_type_ids"}
        specializations = []
        for length, kept in ((prefill_len, 1), (block_size, block_size)):
            dims = {name: (1, length) for name in sequence}
            dims.update(
                {
                    "num_logits_to_keep": (kept, 1),
                    "logits": (1, kept, VOCAB_SIZE),
                    "on_device_sample": (1, kept),
                    "target_hidden_states": (1, kept, hidden),
                    "on_device_embedding": (1, kept, hidden),
                }
            )
            specializations.append(dims)
        super().__init__(bindings, inputs, outputs, allowed_shapes=specializations)
        self.config = config

    def run(self, feeds):
        merged = {**{k: v for k, v in self.bound.items() if k in self._inputs}, **feeds}
        tensors = {k: torch.from_numpy(self._np.ascontiguousarray(v)) for k, v in merged.items() if k != "logits"}
        with torch.no_grad():
            logits, _, image_idx, retained, hidden, sample, embedding = self.wrapper(
                past_key_values=self.state,
                **{k: tensors[k] for k in ("input_ids", "position_ids", "vision_embeds", "image_idx")},
                mm_token_type_ids=tensors["mm_token_type_ids"],
                num_logits_to_keep=tensors["num_logits_to_keep"],
            )
        # eager fully-masked rows are NaN (-inf masks); the device uses a finite mask
        self.state = [[torch.nan_to_num(k), torch.nan_to_num(v)] for k, v in retained]
        produced = {
            "logits": logits.numpy(),
            "image_idx_output": image_idx.numpy(),
            "target_hidden_states": hidden.numpy(),
            "on_device_sample": sample.numpy(),
            "on_device_embedding": embedding.numpy(),
        }
        for index, (key, value) in enumerate(self.state):
            produced[f"past_key.{index}_RetainedState"] = key.numpy().copy()
            produced[f"past_value.{index}_RetainedState"] = value.numpy().copy()
        for name in self.PER_POSITION:
            if name in self.skipped:
                raise ValueError(f"Partial buffer not allowed for: {name}")
            if name in self.bound and tuple(self.bound[name].shape) != produced[name].shape:
                raise ValueError(f"{name}: bound {tuple(self.bound[name].shape)}, produced {produced[name].shape}")
        return {name: array for name, array in produced.items() if name not in self.skipped}


class _CpuDlmSession(_FakeQpcSession):
    """The exported drafter; ``scripted(position, valid_len, call)`` optionally replaces its draft tokens (an oracle
    for acceptance tests)."""

    def __init__(self, drafter, tlm, scripted=None, kv_type=None):
        """``tlm`` supplies the shared-KV bindings: a correctly compiled drafter matches the target's retained KV."""
        f32, i64 = self.FLOAT32, self.INT64
        names = list(drafter.get_dummy_inputs())
        bindings = {n: ((1,), i64 if n in ("position_ids", "shared_kv_valid_len") else f32) for n in names}
        layer_types = tlm.config.layer_types
        for name in names:
            if name.endswith(("_key", "_value")):
                kind = "full_attention" if name.startswith("full") else "sliding_attention"
                layer = max(i for i, t in enumerate(layer_types) if t == kind)
                tlm_binding = tlm.bindings[tlm.binding_index_map[f"past_{name.rsplit('_', 1)[1]}.{layer}"]]
                bindings[name] = (tlm_binding.dims, tlm_binding.type if kv_type is None else kv_type)
        bindings["draft_tokens"] = ((1, drafter.num_draft_steps), i64)
        super().__init__(bindings, names, drafter.get_output_names())
        self.drafter, self.scripted, self.calls = drafter, scripted, []
        self.kv_inputs = []

    def run(self, feeds):
        self.set_buffers(feeds)
        self.kv_inputs.append(self.bound["full_attention_key"])
        args = {n: torch.from_numpy(self._np.ascontiguousarray(self.bound[n])) for n in self._inputs}
        position, valid = int(args["position_ids"]), int(args["shared_kv_valid_len"])
        if self.scripted is None:
            with torch.no_grad():
                tokens = self.drafter(**args)
        else:
            tokens = torch.tensor([self.scripted(position, valid, len(self.calls))])
        self.calls.append((position, valid))
        return {"draft_tokens": tokens.numpy()}


def _mtp_runtime_setup(prompt_length, new_tokens):
    """Tiny target + drafter behind CPU sessions, plus the target's own greedy continuation as the reference."""
    torch.manual_seed(11)
    model, text_config = make_tiny_gemma4()
    prompt = torch.randint(3, VOCAB_SIZE, (1, prompt_length))
    reference_model = copy.deepcopy(model)
    with torch.no_grad():
        generated = reference_model.generate(prompt, max_new_tokens=new_tokens, do_sample=False, eos_token_id=None)
    reference = generated[0, prompt_length:].tolist()
    qeff = QEFFAutoModelForImageTextToText(model, kv_offload=True, qaic_config={"mtp_tlm": True})
    drafter = _qeff_drafter(make_tiny_assistant(text_config))
    drafter.num_draft_steps = MTP_K
    drafter.target_embed_tokens = copy.deepcopy(qeff.model.get_input_embeddings())
    drafter.target_embed_scale = 1.0  # the target's embedding module already applies its scale
    return qeff, drafter, prompt.numpy(), reference


@pytest.mark.parametrize("prompt_length", [5, 18])
def test_gemma4_mtp_runtime_matches_target_greedy(prompt_length):
    import numpy as np

    from QEfficient.generation.mtp_generation import run_spd_inference_mtp

    # 18 tokens: past the sliding window, the last prefill chunk is padded, and position 14 -- the ring's last
    # slot, where padded writes land -- is still inside the window.
    new_tokens = min(20, CTX_LEN - prompt_length - MTP_K - 1)
    qeff, drafter, prompt, reference = _mtp_runtime_setup(prompt_length, new_tokens)
    tlm = _CpuTlmSession(qeff, PREFILL_LEN, MTP_K + 1)
    dlm = _CpuDlmSession(drafter, tlm)
    metrics = run_spd_inference_mtp(
        tlm,
        dlm,
        prompt,
        layer_types=qeff.model.config.text_config.layer_types,
        num_speculative_tokens=MTP_K,
        generation_len=new_tokens,
        pad_token_id=1,
    )
    assert metrics.generated_ids == reference[: len(metrics.generated_ids)]
    assert len(metrics.generated_ids) == new_tokens
    # every retained KV output but the four the drafter reads stays on the device
    retained = {n for n in tlm.output_names if n.endswith("_RetainedState")}
    assert retained - tlm.skipped == {f"past_{kind}.{i}_RetainedState" for kind in ("key", "value") for i in (0, 1)}
    # the target KV is bound to the drafter once per iteration, not once per draft step
    assert dlm.bind_counts["full_attention_key"] == metrics.num_total_iters
    # vision embeddings are bound once for prefill and skipped for verification
    assert tlm.bind_counts["vision_embeds"] == 1 and "vision_embeds" in tlm.skipped
    # ...and handed over unconverted: an MXINT8 cache is packed int8 that the host must not cast
    assert all(kv.dtype == np.float32 and kv.shape == (1, 2, CTX_LEN, 32) for kv in dlm.kv_inputs)
    # one drafter call per iteration runs all MTP_K draft steps
    assert len(dlm.calls) == metrics.num_total_iters


def test_gemma4_mtp_runtime_accepts_and_rejects_drafts_exactly():
    from QEfficient.generation.mtp_generation import run_spd_inference_mtp

    prompt_length = 18
    new_tokens = CTX_LEN - prompt_length - MTP_K - 1
    qeff, drafter, prompt, reference = _mtp_runtime_setup(prompt_length, new_tokens + MTP_K + 2)

    def oracle(position, valid_len, iteration):
        # newest confirmed token sits at ``position``; draft ``i`` is the target's token ``i + 1`` after it.
        drafts = reference[position - prompt_length + 1 : position - prompt_length + 1 + MTP_K]
        # reject the 2nd draft of every 3rd iteration, so the loop sees full, partial and zero acceptance
        if iteration % 3 == 2:
            drafts[1] = (drafts[1] + 1) % VOCAB_SIZE
        return drafts

    tlm = _CpuTlmSession(qeff, PREFILL_LEN, MTP_K + 1)
    dlm = _CpuDlmSession(drafter, tlm, scripted=oracle)
    metrics = run_spd_inference_mtp(
        tlm,
        dlm,
        prompt,
        layer_types=qeff.model.config.text_config.layer_types,
        num_speculative_tokens=MTP_K,
        generation_len=new_tokens,
        pad_token_id=1,
    )
    assert metrics.generated_ids == reference[:new_tokens]
    assert set(metrics.acceptance_history) >= {1, MTP_K}, metrics.acceptance_history
    assert metrics.total_generated_tokens == new_tokens
    assert metrics.total_accepted_tokens + metrics.num_total_iters + 1 >= new_tokens
    # drafter calls: query at the newest token, valid KV capped by what the target has written
    confirmed = prompt_length + 1
    written = prompt_length
    for iteration in range(metrics.num_total_iters):
        assert dlm.calls[iteration] == (confirmed - 1, min(confirmed, written))
        written = confirmed - 1 + MTP_K + 1
        confirmed += metrics.acceptance_history[iteration] + 1
    assert [s for s in metrics.generated_sources].count("dlm") == metrics.total_accepted_tokens


class _ScriptedTlmSession(_CpuTlmSession):
    """The CPU target with its greedy tokens replaced: ``first`` after prefill, then ``target`` for every block."""

    def __init__(self, qeff, first, target):
        super().__init__(qeff, PREFILL_LEN, MTP_K + 1)
        self.first, self.target, self.verifications = first, target, 0

    def run(self, feeds):
        outputs = super().run(feeds)
        if len(feeds["num_logits_to_keep"]) == 1:
            outputs["on_device_sample"] = self._np.array([[self.first]], dtype=self._np.int64)
        else:
            self.verifications += 1
            outputs["on_device_sample"] = self._np.array([self.target], dtype=self._np.int64)
        return outputs


_MTP_EOS, _MTP_FIRST = 2, 5
# drafts, target tokens per block, generation_len -> generated, sources, acceptance history, rejected drafts
_MTP_STOP_SCENARIOS = {
    "accepted-eos-first-draft": ([_MTP_EOS, 7, 8], [_MTP_EOS, 7, 8, 9], 20, [5, _MTP_EOS], "TD", [1], 0),
    "accepted-eos-middle-draft": ([6, _MTP_EOS, 8], [6, _MTP_EOS, 8, 9], 20, [5, 6, _MTP_EOS], "TDD", [2], 0),
    "accepted-eos-last-draft": ([6, 7, _MTP_EOS], [6, 7, _MTP_EOS, 9], 20, [5, 6, 7, _MTP_EOS], "TDDD", [3], 0),
    "correction-eos": ([6, 7, 8], [6, _MTP_EOS, 8, 9], 20, [5, 6, _MTP_EOS], "TDT", [1], 2),
    "bonus-eos": ([6, 7, 8], [6, 7, 8, _MTP_EOS], 20, [5, 6, 7, 8, _MTP_EOS], "TDDDT", [3], 0),
    "no-eos": ([6, 7, 8], [6, 7, 8, 9], 9, [5, 6, 7, 8, 9, 6, 7, 8, 9], "TDDDTDDDT", [3, 3], 0),
    "length-cap-inside-block": ([6, 7, 8], [6, 7, 8, 9], 3, [5, 6, 7], "TDD", [2], 0),
}


@pytest.mark.parametrize("scenario", list(_MTP_STOP_SCENARIOS))
def test_gemma4_mtp_runtime_stops_like_dflash(scenario):
    """An accepted EOS draft ends generation (no later drafts, no bonus token), and the counters cover only emitted
    tokens: drafts cut off by generation_len are neither accepted nor rejected (see DFlash's EOS scenarios)."""
    from QEfficient.generation.mtp_generation import run_spd_inference_mtp

    drafts, target, generation_len, generated, sources, accepted, rejected = _MTP_STOP_SCENARIOS[scenario]
    qeff, drafter, prompt, _ = _mtp_runtime_setup(prompt_length=5, new_tokens=1)
    tlm = _ScriptedTlmSession(qeff, _MTP_FIRST, target)
    dlm = _CpuDlmSession(drafter, tlm, scripted=lambda position, valid, call: drafts)
    metrics = run_spd_inference_mtp(
        tlm,
        dlm,
        prompt,
        layer_types=qeff.model.config.text_config.layer_types,
        num_speculative_tokens=MTP_K,
        generation_len=generation_len,
        eos_token_ids=[_MTP_EOS],
    )
    assert metrics.generated_ids == generated
    assert metrics.generated_sources == [{"T": "tlm", "D": "dlm"}[source] for source in sources]
    assert metrics.total_generated_tokens == len(generated)
    assert metrics.acceptance_history == accepted
    assert metrics.total_accepted_tokens == sum(accepted)
    assert metrics.total_rejected_tokens == rejected
    assert metrics.num_total_iters == tlm.verifications == len(accepted)


def test_gemma4_mtp_runtime_rejects_unusable_target_qpc():
    from QEfficient.generation.mtp_generation import run_spd_inference_mtp

    qeff, drafter, _, _ = _mtp_runtime_setup(prompt_length=5, new_tokens=1)
    tlm = _CpuTlmSession(qeff, PREFILL_LEN, MTP_K + 1)
    dlm = _CpuDlmSession(drafter, tlm)
    layer_types = qeff.model.config.text_config.layer_types
    with pytest.raises(ValueError, match=f"num_speculative_tokens={MTP_K + 1}"):
        run_spd_inference_mtp(
            tlm, dlm, [[3] * 5], layer_types=layer_types, num_speculative_tokens=MTP_K + 1, generation_len=4
        )
    # a padded prompt that leaves no room for one verification block
    with pytest.raises(ValueError, match="leaves no room"):
        run_spd_inference_mtp(
            tlm, dlm, [[3] * (CTX_LEN - 2)], layer_types=layer_types, num_speculative_tokens=MTP_K, generation_len=4
        )
    # a target QPC that was not built as an MTP target
    plain = _FakeQpcSession({"input_ids": ((1, PREFILL_LEN), _FakeQpcSession.INT64)}, ["input_ids"], [])
    with pytest.raises(ValueError, match="num_logits_to_keep"):
        run_spd_inference_mtp(
            plain, dlm, [[3] * 5], layer_types=layer_types, num_speculative_tokens=MTP_K, generation_len=4
        )
    assert not dlm.calls


def test_gemma4_mtp_runtime_rejects_mismatched_kv_precision():
    from QEfficient.generation.mtp_generation import run_spd_inference_mtp

    qeff, drafter, prompt, _ = _mtp_runtime_setup(prompt_length=5, new_tokens=4)
    tlm = _CpuTlmSession(qeff, PREFILL_LEN, MTP_K + 1)
    # e.g. a drafter compiled without mxint8_kv_cache next to an MXINT8 target
    dlm = _CpuDlmSession(drafter, tlm, kv_type=_FakeQpcSession.INT64)
    with pytest.raises(ValueError, match="mxint8_kv_cache"):
        run_spd_inference_mtp(
            tlm,
            dlm,
            prompt,
            layer_types=qeff.model.config.text_config.layer_types,
            num_speculative_tokens=MTP_K,
            generation_len=4,
        )
    assert not dlm.calls


@pytest.mark.parametrize("mxint8_kv_cache", [False, True])
def test_gemma4_mtp_drafter_kv_custom_io_matches_target(monkeypatch, mxint8_kv_cache):
    """The drafter's shared-KV inputs get the precision the target retains its last full/sliding KV layers in."""
    from QEfficient import QEFFAutoModelForMTPDraft
    from QEfficient.transformers.models.gemma4.modeling_gemma4 import get_block_window_cache_len

    target = _mtp_target()
    text_config = target.model.config.text_config
    captured = {}
    monkeypatch.setattr(target.lang_model, "_compile", lambda **kwargs: captured.setdefault("tlm", kwargs) and "qpc")
    target.compile(
        prefill_seq_len=PREFILL_LEN,
        ctx_len=CTX_LEN,
        skip_vision=True,
        mxint8_kv_cache=mxint8_kv_cache,
        num_cores=16,
        num_speculative_tokens=MTP_K,
    )
    tlm_custom_io = captured["tlm"]["custom_io"]

    drafter = QEFFAutoModelForMTPDraft(_qeff_drafter(make_tiny_assistant(text_config)))
    monkeypatch.setattr(drafter, "_compile", lambda **kwargs: captured.setdefault("dlm", kwargs) and "qpc")
    # the drafter may span a different number of devices than the target (here 4 against 1)
    drafter.compile(
        ctx_len=CTX_LEN,
        prefill_seq_len=PREFILL_LEN,
        num_speculative_tokens=MTP_K,
        mxint8_kv_cache=mxint8_kv_cache,
        num_devices=4,
    )
    dlm_kwargs = captured["dlm"]
    assert dlm_kwargs["mdp_ts_num_devices"] == 4

    full, sliding = (
        max(i for i, t in enumerate(text_config.layer_types) if t == kind)
        for kind in ("full_attention", "sliding_attention")
    )
    expected_dtype = "mxint8" if mxint8_kv_cache else "float16"
    for dlm_name, layer in (("full_attention", full), ("sliding_attention", sliding)):
        for kind in ("key", "value"):
            assert tlm_custom_io[f"past_{kind}.{layer}_RetainedState"] == expected_dtype
            assert dlm_kwargs["custom_io"][f"{dlm_name}_{kind}"] == expected_dtype
    assert set(dlm_kwargs["custom_io"]) == {
        "full_attention_key",
        "full_attention_value",
        "sliding_attention_key",
        "sliding_attention_value",
    }
    assert dlm_kwargs["mxint8_kv_cache"] is mxint8_kv_cache
    # the unrolled draft steps share their weights; depth-first scheduling keeps them streamed (see compile())
    assert dlm_kwargs["aic_enable_depth_first"] is True
    # the drafter reads the target's sliding ring as-is, so both QPCs must agree on its capacity
    assert {spec["sliding_window"] for spec in captured["tlm"]["specializations"]} == {
        dlm_kwargs["specializations"][0]["sliding_window"]
    }
    assert dlm_kwargs["specializations"] == [
        {
            "batch_size": 1,
            "ctx_len": CTX_LEN,
            "sliding_window": get_block_window_cache_len(text_config.sliding_window, CTX_LEN, PREFILL_LEN, MTP_K + 1),
        }
    ]


def _mtp_image_prompt(text_before=1, image_tokens=6, text_after=5):
    """A prompt with one contiguous image block and its mm_token_type_ids (1 marks an image token)."""
    torch.manual_seed(17)
    ids = torch.randint(3, VOCAB_SIZE, (1, text_before + image_tokens + text_after))
    mm = torch.zeros_like(ids)
    mm[:, text_before : text_before + image_tokens] = 1
    return ids.numpy(), mm.numpy()


def test_gemma4_mtp_runtime_with_an_image_matches_target_greedy():
    """An image prompt: the image block sits in one prefill chunk, the vision features are bound for prefill only, and
    the speculative output equals the same target's own greedy decoding (every draft rejected)."""
    import numpy as np

    from QEfficient.generation.mtp_generation import run_spd_inference_mtp

    new_tokens = 12
    prompt, mm_ids = _mtp_image_prompt()
    assert prompt.shape[1] > PREFILL_LEN  # the text after the image goes through a second chunk
    qeff, drafter, _, _ = _mtp_runtime_setup(prompt_length=5, new_tokens=1)
    vision = torch.randn(1, 16, qeff.model.config.text_config.hidden_size).numpy()
    outputs, bound = {}, {}
    for name, scripted in (("speculative", None), ("greedy", lambda position, valid, call: [1] * MTP_K)):
        tlm = _CpuTlmSession(qeff, PREFILL_LEN, MTP_K + 1)
        dlm = _CpuDlmSession(drafter, tlm, scripted=scripted)
        metrics = run_spd_inference_mtp(
            tlm,
            dlm,
            prompt,
            layer_types=qeff.model.config.text_config.layer_types,
            num_speculative_tokens=MTP_K,
            generation_len=new_tokens,
            pad_token_id=1,
            mm_token_type_ids=mm_ids,
            vision_embeds=vision,
        )
        outputs[name], bound[name] = metrics.generated_ids, tlm
    assert outputs["speculative"] == outputs["greedy"] and len(outputs["greedy"]) == new_tokens
    tlm = bound["speculative"]
    assert tlm.bind_counts["vision_embeds"] == 1 and "vision_embeds" in tlm.skipped
    np.testing.assert_array_equal(tlm.bound["vision_embeds"], vision)


def test_gemma4_mtp_runtime_validates_the_image_inputs():
    from QEfficient.generation.mtp_generation import run_spd_inference_mtp

    qeff, drafter, _, _ = _mtp_runtime_setup(prompt_length=5, new_tokens=1)
    hidden = qeff.model.config.text_config.hidden_size

    def run(prompt, mm_ids, vision):
        tlm = _CpuTlmSession(qeff, PREFILL_LEN, MTP_K + 1)
        return run_spd_inference_mtp(
            tlm,
            _CpuDlmSession(drafter, tlm),
            prompt,
            layer_types=qeff.model.config.text_config.layer_types,
            num_speculative_tokens=MTP_K,
            generation_len=2,
            mm_token_type_ids=mm_ids,
            vision_embeds=vision,
        )

    prompt, mm_ids = _mtp_image_prompt()
    vision = torch.randn(1, 16, hidden).numpy()
    with pytest.raises(ValueError, match="no vision_embeds"):
        run(prompt, mm_ids, None)
    with pytest.raises(ValueError, match="vision_embeds has shape"):
        run(prompt, mm_ids, vision[:, :8])
    # the image block (tokens 4-9) crosses the boundary of the first 8-token chunk
    straddling, straddling_mm = _mtp_image_prompt(text_before=4)
    with pytest.raises(ValueError, match="spans prefill chunks of 8 tokens"):
        run(straddling, straddling_mm, vision)
    # a prompt without images needs neither vision features nor a chunk-aligned layout
    assert run(prompt, None, None).generated_ids
