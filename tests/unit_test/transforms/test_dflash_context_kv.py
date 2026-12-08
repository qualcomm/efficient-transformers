# -----------------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# -----------------------------------------------------------------------------
"""CPU parity for retained draft context caches constructed inside the target."""

import copy

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM

from QEfficient import QEFFAutoModelForCausalLM
from QEfficient.customop.rms_norm import CustomRMSNormAIC
from QEfficient.transformers.cache_utils import QEffDynamicCache
from QEfficient.transformers.spd.dflash import DFlashContextKV


def config(layers=2):
    return Qwen3Config(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
        max_position_embeddings=256,
        dtype=torch.float32,
        attention_dropout=0.0,
        attention_bias=False,
    )


def cache(config, batch, length=128):
    shape = (batch, config.num_key_value_heads, length, config.head_dim)
    return tuple((torch.zeros(shape), torch.zeros(shape)) for _ in range(config.num_hidden_layers))


@pytest.fixture(params=[False, True], ids=["dflash", "dflash2"])
def dflash2(request):
    return request.param


def make_draft(cfg, dflash2):
    if not dflash2:
        return Qwen3ForCausalLM(cfg).eval()
    from QEfficient.transformers.models.dflash2_draft.modeling_dflash2_draft import DFlash2ForCausalLM

    cfg.architectures = ["DFlash2DraftModel"]
    cfg.dflash_config = {
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "mask_token_id": 9,
        "selector_rank": 4,
        "selector_top_k": 1,
    }
    model = DFlash2ForCausalLM(cfg).eval()
    for layer in model.model.layers:
        for conv in (layer.attention_conv, layer.mlp_conv):
            torch.nn.init.normal_(conv.base_kernel, std=cfg.initializer_range)
    return model


@pytest.fixture
def models(tmp_path, dflash2):
    torch.manual_seed(71)
    draft = make_draft(config(), dflash2)
    draft.config.save_pretrained(tmp_path)
    weights = {n.removeprefix("model."): v.clone() for n, v in draft.state_dict().items()}
    weights["fc.weight"] = torch.randn(32, 64) * 0.01
    weights["hidden_norm.weight"] = torch.ones(32)
    save_file(weights, tmp_path / "model.safetensors")
    target = Qwen3ForCausalLM(config()).eval()
    cfg = {"target_layer_ids": [0, 1], "dflash_dlm_repo": str(tmp_path), "speculative_model_type": "target"}
    if dflash2:
        cfg["dflash2_checkpoint"] = str(tmp_path)
    baseline = QEFFAutoModelForCausalLM(copy.deepcopy(target), qaic_config=cfg)
    merged = QEFFAutoModelForCausalLM(target, qaic_config={**cfg, "dflash_context_kv": True})
    draft = QEFFAutoModelForCausalLM(draft, qaic_config={"dflash_dlm": True})
    return baseline, merged, draft


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_context_key_norm_reuses_draft_custom_op(models, dtype):
    _, merged, draft = models
    branch = merged.model.model.dflash_context_kv
    assert merged.hash_params["dflash_context_kv"] == "retained_v3_custom_norm"
    for context_layer, draft_layer in zip(branch.layers, draft.model.model.layers, strict=True):
        actual = context_layer.k_norm.to(dtype=dtype)
        expected = draft_layer.self_attn.k_norm.to(dtype=dtype)
        assert type(actual) is type(expected) is CustomRMSNormAIC
        values = torch.randn(1, 7, 2, config().head_dim, dtype=dtype)
        torch.testing.assert_close(actual(values), expected(values), rtol=0, atol=0)


@pytest.mark.parametrize("length", [1, 7, 8, 9, 31, 65])
@pytest.mark.parametrize("batch", [1, 4])
def test_chunked_target_cache_matches_draft(models, length, batch):
    baseline, merged, draft = models
    target_cache = cache(config(), batch)
    merged_cache = target_cache + cache(config(), batch)
    draft_cache = cache(config(), batch)
    ids = torch.randint(0, 64, (1, length))
    # Exercise slot mapping, padding, and repeated chunk writes.
    slot = torch.tensor([[batch - 1]])
    for start in range(0, length, 8):
        width = min(8, length - start)
        positions = torch.full((1, 8), -1, dtype=torch.long)
        positions[0, :width] = torch.arange(start, start + width)
        inputs = torch.zeros((1, 8), dtype=torch.long)
        inputs[0, :width] = ids[0, start : start + width]
        args = dict(
            input_ids=inputs,
            position_ids=positions,
            batch_index=slot,
            num_logits_to_keep=torch.zeros((1, 1), dtype=torch.long),
        )
        with torch.no_grad():
            reference = baseline.model(**args, past_key_values=target_cache)
            actual = merged.model(**args, past_key_values=merged_cache)
            # Ordinary prefill also evaluates a noise block beyond the prompt.
            result = draft.model(
                input_ids=torch.zeros((1, 4), dtype=torch.long),
                position_ids=torch.arange(start + width, start + width + 4).view(1, 4),
                target_hidden=reference.hidden_states,
                position_ids_target=positions,
                batch_index=slot,
                past_key_values=draft_cache,
            )
        target_cache, merged_cache, draft_cache = (
            reference.past_key_values,
            actual.past_key_values,
            result.past_key_values,
        )
        torch.testing.assert_close(actual.logits, reference.logits, rtol=0, atol=0)
        assert actual.hidden_states is None
        for index, (expected, received) in enumerate(zip(target_cache + draft_cache, merged_cache, strict=True)):
            for a, b in zip(expected, received, strict=True):
                if index >= len(target_cache):
                    # Merged prefill writes context only, not the temporary noise block.
                    torch.testing.assert_close(a[:, :, : start + width], b[:, :, : start + width], rtol=0, atol=0)
                    assert torch.count_nonzero(b[:, :, start + width :]) == 0
                else:
                    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("length", [1, 7, 8, 9, 31, 65])
@pytest.mark.parametrize("batch", [1, 4])
def test_first_draft_block_matches_normal_prefill(models, length, batch):
    baseline, merged, draft = models
    target_cache = cache(config(), batch)
    merged_cache = target_cache + cache(config(), batch)
    draft_cache = cache(config(), batch)
    ids = torch.randint(0, 64, (1, length))
    slot = torch.tensor([[batch - 1]])
    for start in range(0, length, 8):
        width = min(8, length - start)
        positions = torch.full((1, 8), -1, dtype=torch.long)
        positions[0, :width] = torch.arange(start, start + width)
        inputs = torch.zeros((1, 8), dtype=torch.long)
        inputs[0, :width] = ids[0, start : start + width]
        args = dict(
            input_ids=inputs, position_ids=positions, batch_index=slot, num_logits_to_keep=torch.tensor([[width - 1]])
        )
        noise = torch.full((1, 4), 9, dtype=torch.long)
        noise_positions = torch.arange(start + width, start + width + 4).view(1, 4)
        with torch.no_grad():
            reference = baseline.model(**args, past_key_values=target_cache)
            actual = merged.model(**args, past_key_values=merged_cache)
            if start + width == length:
                noise[0, 0] = reference.logits[0, -1].argmax()
            # Ordinary prefill writes a noise block after every context chunk.
            expected = draft.model(
                input_ids=noise,
                position_ids=noise_positions,
                target_hidden=reference.hidden_states,
                position_ids_target=positions,
                batch_index=slot,
                past_key_values=draft_cache,
            )
        target_cache = reference.past_key_values
        merged_cache = actual.past_key_values
        draft_cache = expected.past_key_values

    with torch.no_grad():
        received = draft.model(
            input_ids=noise,
            position_ids=noise_positions,
            target_hidden=torch.zeros_like(reference.hidden_states),
            position_ids_target=torch.full_like(positions, -1),
            batch_index=slot,
            past_key_values=merged_cache[config().num_hidden_layers :],
        )
    torch.testing.assert_close(received.logits, expected.logits, rtol=0, atol=0)
    for a, b in zip(received.past_key_values, draft_cache, strict=True):
        for actual_tensor, expected_tensor in zip(a, b, strict=True):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


def test_inactive_slots_and_padding_preserve_state():
    cfg = config()
    branch = DFlashContextKV(cfg, 0)
    initial = tuple((torch.randn(4, 2, 32, 8), torch.randn(4, 2, 32, 8)) for _ in range(2))
    state = QEffDynamicCache.from_legacy_cache(copy.deepcopy(initial))
    with torch.no_grad():
        branch(torch.randn(2, 8, 32), torch.full((2, 8), -1), state, torch.tensor([[2], [-1]]))
    for before, after in zip(initial, state.to_legacy_cache(), strict=True):
        for a, b in zip(before, after, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("operation", ["write_only", "update"])
@pytest.mark.parametrize("layer_type", ["full_attention", "sliding_attention"])
def test_dflash2_padding_keeps_previous_ring_slot(operation, layer_type):
    from QEfficient.transformers.cache_utils import QEffSlidingWindowCache

    cfg = config(layers=1)
    cfg.layer_types = [layer_type]
    cfg._sliding_window_pattern = 1
    initial = cache(cfg, 4, length=32)
    state = QEffSlidingWindowCache.from_legacy_cache(cfg, copy.deepcopy(initial))
    getattr(state, operation)(
        torch.ones(1, 2, 4, 8),
        torch.ones(1, 2, 4, 8),
        0,
        {
            "batch_index": torch.tensor([[3]]),
            "position_ids": torch.tensor([[32 if layer_type == "sliding_attention" else 0, -1, -1, -1]]),
        },
    )
    for buffer in state.to_legacy_cache()[0]:
        assert torch.all(buffer[3, :, 0] == 1)
        assert torch.count_nonzero(buffer[:, :, 1:]) == 0
        assert torch.count_nonzero(buffer[:3]) == 0


def test_default_target_keeps_hidden_output(models):
    from QEfficient.utils.hash_utils import create_export_hash

    baseline, merged, _ = models
    assert not hasattr(baseline.model.model, "dflash_context_kv")
    assert (
        create_export_hash(model_params=baseline.hash_params)[0]
        != create_export_hash(model_params=merged.hash_params)[0]
    )


def test_context_export_requires_prefill_only(models, tmp_path):
    _, merged, _ = models
    with pytest.raises(ValueError, match="prefill-only"):
        merged.export(export_dir=tmp_path / "export", prefill_only=False, offload_pt_weights=False)


def test_missing_context_weights_rejected(tmp_path):
    cfg = config()
    cfg.save_pretrained(tmp_path)
    save_file({"fc.weight": torch.ones(32, 64), "hidden_norm.weight": torch.ones(32)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing context-KV"):
        QEFFAutoModelForCausalLM(
            Qwen3ForCausalLM(cfg),
            qaic_config={
                "target_layer_ids": [0, 1],
                "dflash_dlm_repo": str(tmp_path),
                "dflash_context_kv": True,
            },
        )


def test_export_emits_retained_caches_not_prompt_features(models, tmp_path):
    import onnx

    _, merged, _ = models
    merged.continuous_batching = True
    path = merged.export(
        export_dir=tmp_path / "export",
        prefill_only=True,
        prefill_seq_len=8,
        kv_cache_prefix="vllm",
        offload_pt_weights=False,
    )
    graph = onnx.load(str(path), load_external_data=False).graph
    outputs = {value.name for value in graph.output}
    assert "hidden_states" not in outputs
    for layer in range(4):
        for kind in ("key", "value"):
            assert f"past_{kind}.{layer}_vllm_RetainedState" in outputs


@pytest.fixture(params=[None, "decode_bmm", "expert_parallel"], ids=["dense", "moe-bmm", "moe-ep"])
def qwen35_models(tmp_path, request, dflash2):
    from QEfficient import QEFFAutoModelForImageTextToText

    from .test_dflash_transform import make_tiny_qwen3_5_vlm

    torch.manual_seed(83)
    target = make_tiny_qwen3_5_vlm(moe=request.param is not None)
    target.config.text_config.max_position_embeddings = 256
    draft_config = config()
    draft_config.vocab_size = target.config.text_config.vocab_size
    draft = make_draft(draft_config, dflash2)
    draft.config.save_pretrained(tmp_path)
    weights = {n.removeprefix("model."): v.clone() for n, v in draft.state_dict().items()}
    weights.update({"fc.weight": torch.randn(32, 64) * 0.01, "hidden_norm.weight": torch.ones(32)})
    save_file(weights, tmp_path / "model.safetensors")
    options = {"target_layer_ids": [1, 3], "dflash_dlm_repo": str(tmp_path), "speculative_model_type": "target"}
    if dflash2:
        options["dflash2_checkpoint"] = str(tmp_path)
    if request.param:
        options["moe_config"] = {"flavour": request.param}
    baseline = QEFFAutoModelForImageTextToText(
        copy.deepcopy(target),
        kv_offload=True,
        continuous_batching=True,
        qaic_config=options,
    )
    merged = QEFFAutoModelForImageTextToText(
        target,
        kv_offload=True,
        continuous_batching=True,
        qaic_config={**options, "dflash_context_kv": True},
    )
    if request.param:
        for model in (baseline, merged):
            model.transform(
                ctx_len=256,
                seq_len=32,
                bs=1,
                num_devices=1,
                aic_num_cores=4,
                qaic_config=model.lang_model.model.qaic_config,
                prefill_only=True,
                prefill_seq_len=32,
            )
    draft = QEFFAutoModelForCausalLM(draft, qaic_config={"dflash_dlm": True})
    return baseline, merged, draft


@pytest.mark.parametrize("length", [7, 31, 32, 33, 65, 95])
@pytest.mark.parametrize("layer_types", [["sliding_attention"] * 2, ["sliding_attention", "full_attention"]])
@pytest.mark.parametrize("batch", [1, 4])
@torch.no_grad()
def test_dflash2_context_import_across_window(length, layer_types, batch):
    torch.manual_seed(93)
    cfg = config()
    cfg.layer_types = layer_types
    cfg.sliding_window = 32
    cfg.is_causal = False
    draft = QEFFAutoModelForCausalLM(make_draft(cfg, True), qaic_config={"dflash_dlm": True})
    branch = DFlashContextKV(cfg, 0)
    for context_layer, draft_layer in zip(branch.layers, draft.model.model.layers, strict=True):
        for name in ("k_proj", "v_proj", "k_norm"):
            getattr(context_layer, name).load_state_dict(getattr(draft_layer.self_attn, name).state_dict())
    context = QEffDynamicCache.from_legacy_cache(cache(cfg, batch))
    state = tuple((torch.zeros(batch, 2, 32 if kind == "sliding_attention" else 128, 8),) * 2 for kind in layer_types)
    hidden = torch.randn(1, length, 32)
    slot = torch.tensor([[batch - 1]])
    for start in range(0, length, 8):
        width = min(8, length - start)
        positions = torch.full((1, 8), -1, dtype=torch.long)
        positions[0, :width] = torch.arange(start, start + width)
        features = torch.zeros(1, 8, 32)
        features[:, :width] = hidden[:, start : start + width]
        branch(features, positions, context, slot)
        noise = torch.full((1, 4), 9, dtype=torch.long)
        noise_pos = torch.arange(start + width, start + width + 4).view(1, 4)
        expected = draft.model(
            input_ids=noise,
            position_ids=noise_pos,
            target_hidden=features,
            position_ids_target=positions,
            batch_index=slot,
            past_key_values=state,
        )
        state = expected.past_key_values

    imported = []
    for kind, buffers in zip(layer_types, context.to_legacy_cache(), strict=True):
        capacity = 32 if kind == "sliding_attention" else 128
        positions = torch.arange(max(0, length - capacity), length)
        imported.append(
            tuple(
                torch.zeros(batch, 2, capacity, 8).index_copy_(2, positions % capacity, buffer[:, :, positions])
                for buffer in buffers
            )
        )
    actual = draft.model(
        input_ids=noise,
        position_ids=noise_pos,
        target_hidden=torch.zeros(1, 4, 32),
        position_ids_target=torch.full((1, 4), -1),
        batch_index=slot,
        past_key_values=tuple(imported),
    )
    torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual.logits.argmax(-1), expected.logits.argmax(-1), rtol=0, atol=0)
    # Continue across another verified-prefix update, not only the first block.
    features = torch.randn(1, 2, 32)
    arguments = dict(
        input_ids=noise,
        position_ids=noise_pos + 2,
        target_hidden=features,
        position_ids_target=torch.arange(length, length + 2).view(1, 2),
        batch_index=slot,
    )
    expected = draft.model(**arguments, past_key_values=expected.past_key_values)
    actual = draft.model(**arguments, past_key_values=actual.past_key_values)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual.logits.argmax(-1), expected.logits.argmax(-1), rtol=0, atol=0)


@pytest.mark.parametrize("length", [7, 32, 33, 65])
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("with_image", [False, True])
@torch.no_grad()
def test_qwen35_context_kv_matches_existing_prefill(qwen35_models, length, batch, with_image):
    baseline, merged, draft = qwen35_models
    inputs = baseline.model.get_dummy_inputs(kv_offload=True, continuous_batching=True, ctx_len=128)["lang"]
    target_cache = tuple(
        tuple(torch.zeros((batch, *s.shape[1:]), dtype=s.dtype) for s in layer) for layer in inputs["past_key_values"]
    )
    merged_cache = copy.deepcopy(target_cache) + cache(config(), batch)
    draft_cache = cache(config(), batch)
    slot = torch.tensor([[batch - 1]])
    ids = torch.randint(10, 64, (1, length))
    if with_image:
        ids[:, :2] = baseline.config.image_token_id
    image = torch.randn(1, 2, 32)
    image_index = torch.zeros((1, 1), dtype=torch.long)
    for start in range(0, length, 32):
        width = min(32, length - start)
        positions = torch.full((1, 32), -1, dtype=torch.long)
        positions[:, :width] = torch.arange(start, start + width)
        chunk = torch.zeros((1, 32), dtype=torch.long)
        chunk[:, :width] = ids[:, start : start + width]
        mrope = positions.unsqueeze(0).repeat(4, 1, 1)
        if with_image:
            # Spatial rotary coordinates differ from the draft's text positions.
            mrope[1:, :, :width] //= 2
        args = dict(
            input_ids=chunk,
            position_ids=mrope,
            batch_index=slot,
            vision_embeds=image,
            image_idx=image_index,
            cache_commit=torch.ones(1, dtype=torch.long),
            num_logits_to_keep=torch.zeros((1, 1), dtype=torch.long),
        )
        expected = baseline.lang_model.model(**args, past_key_values=target_cache)
        actual = merged.lang_model.model(**args, past_key_values=merged_cache)
        noise = torch.full((1, 4), 9, dtype=torch.long)
        noise[:, 0] = expected[0][:, -1].argmax(-1)
        noise_pos = torch.arange(start + width, start + width + 4).view(1, 4)
        reference_draft = draft.model(
            input_ids=noise,
            position_ids=noise_pos,
            target_hidden=expected[3],
            position_ids_target=positions,
            batch_index=slot,
            past_key_values=draft_cache,
        )
        target_cache, merged_cache, draft_cache = expected[-1], actual[-1], reference_draft.past_key_values
        assert len(actual) == 4
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        for a, b in zip(merged_cache[:4], target_cache, strict=True):
            for received, reference in zip(a, b, strict=True):
                torch.testing.assert_close(received, reference, rtol=0, atol=0)
        for a, b in zip(merged_cache[4:], draft_cache, strict=True):
            for received, reference in zip(a, b, strict=True):
                torch.testing.assert_close(
                    received[:, :, : start + width], reference[:, :, : start + width], rtol=0, atol=0
                )
                if batch > 1:
                    assert torch.count_nonzero(received[:-1]) == 0
        image_index = expected[2]

    imported = draft.model(
        input_ids=noise,
        position_ids=noise_pos,
        target_hidden=torch.zeros_like(expected[3]),
        position_ids_target=torch.full_like(positions, -1),
        batch_index=slot,
        past_key_values=merged_cache[4:],
    )
    torch.testing.assert_close(imported.logits, reference_draft.logits, rtol=0, atol=0)


def test_qwen35_context_kv_export(qwen35_models, tmp_path):
    import onnx

    from QEfficient.utils.hash_utils import create_export_hash

    baseline, merged, _ = qwen35_models
    assert not hasattr(baseline.lang_model.model.language_model, "dflash_context_kv")
    assert (
        create_export_hash(model_params=baseline.lang_model.hash_params)[0]
        != create_export_hash(model_params=merged.lang_model.hash_params)[0]
    )
    merged.export(
        export_dir=tmp_path / "export",
        skip_vision=True,
        prefill_only=True,
        prefill_seq_len=32,
        ctx_len=128,
        kv_cache_prefix="vllm",
        offload_pt_weights=False,
        _compile_specializations={"lang": [{"batch_size": 1, "seq_len": 32, "ctx_len": 128, "num_logits_to_keep": 1}]},
    )
    graph = onnx.load(str(merged.lang_model.onnx_path), load_external_data=False)
    onnx.checker.check_model(graph)
    branch = merged.model.model.language_model.dflash_context_kv
    norms = [node for node in graph.graph.node if "dflash_context_kv/" in node.name and "/k_norm/" in node.name]
    assert len(norms) == len(branch.layers)
    assert all(node.op_type == "CustomRMSNorm" and node.domain == "com.qti.aisw.onnx" for node in norms)
    assert merged.lang_model.hash_params["dflash_context_kv"] == "retained_v3_custom_norm"
    outputs = {value.name for value in graph.graph.output}
    assert "hidden_states" not in outputs
    for layer, names in enumerate(
        (
            ("conv_state", "recurrent_state"),
            ("past_key", "past_value"),
            ("conv_state", "recurrent_state"),
            ("past_key", "past_value"),
            ("past_key", "past_value"),
            ("past_key", "past_value"),
        )
    ):
        for name in names:
            assert f"{name}.{layer}_vllm_RetainedState" in outputs


@pytest.mark.parametrize("length", [1, 7, 32, 33, 65])
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("with_image", [False, True])
@torch.no_grad()
def test_qwen35_handoff_reuses_prefix_verification(qwen35_models, length, batch, with_image):
    baseline, merged, draft = qwen35_models
    block_size = getattr(baseline.model.model.language_model, "dflash_chunk_size", 16)
    dummy = baseline.model.get_dummy_inputs(kv_offload=True, continuous_batching=True, ctx_len=128)["lang"]
    # Dirty slots exercise the existing position-zero reset, including a one-token prompt.
    target_cache = tuple(
        tuple(torch.full((batch, *s.shape[1:]), 0.01, dtype=s.dtype) for s in layer)
        for layer in dummy["past_key_values"]
    )
    producer_cache = copy.deepcopy(target_cache) + cache(config(), batch)
    draft_cache = cache(config(), batch)
    slot = torch.tensor([[batch - 1]])
    tokens = torch.randint(10, 64, (1, length))
    if with_image and length > 1:
        tokens[:, :2] = baseline.config.image_token_id
    image = torch.randn(1, 2, 32)
    image_index = torch.zeros((1, 1), dtype=torch.long)

    def target_call(model, ids, pos, state, commit, index):
        return model.lang_model.model(
            input_ids=ids,
            position_ids=pos.unsqueeze(0).repeat(4, 1, 1),
            past_key_values=state,
            vision_embeds=image,
            image_idx=index,
            cache_commit=torch.tensor([commit]),
            batch_index=slot,
            num_logits_to_keep=torch.zeros((1 if commit else block_size, 1), dtype=torch.long),
        )

    for start in range(0, length, 32):
        width = min(32, length - start)
        ids, pos = torch.zeros((1, 32), dtype=torch.long), torch.full((1, 32), -1)
        ids[:, :width] = tokens[:, start : start + width]
        pos[:, :width] = torch.arange(start, start + width)
        reference = target_call(baseline, ids, pos, target_cache, 1, image_index)
        producer_pos = pos.clone()
        if start + width == length:
            producer_pos[:, width - 1] = -1
        produced = target_call(merged, ids, producer_pos, producer_cache, 1, image_index)
        target_cache, producer_cache = reference[-1], produced[-1]
        image_index = reference[2]
        noise = torch.full((1, 4), 9, dtype=torch.long)
        noise[:, 0] = reference[0][:, -1].argmax(-1)
        noise_pos = torch.arange(start + width, start + width + 4).view(1, 4)
        reference_draft = draft.model(
            input_ids=noise,
            position_ids=noise_pos,
            target_hidden=reference[3],
            position_ids_target=pos,
            past_key_values=draft_cache,
            batch_index=slot,
        )
        draft_cache = reference_draft.past_key_values

    # The existing decode endpoint evaluates the withheld token, with an empty commit prefix.
    ids, pos = torch.zeros((1, 2 * block_size), dtype=torch.long), torch.full((1, 2 * block_size), -1)
    ids[:, block_size], pos[:, block_size] = tokens[:, -1], length - 1
    consumed = target_call(baseline, ids, pos, producer_cache[:4], 0, image_index)
    torch.testing.assert_close(consumed[0][:, -1:], reference[0], rtol=3e-4, atol=3e-4)
    torch.testing.assert_close(consumed[0][:, -1:].argmax(-1), reference[0].argmax(-1), rtol=0, atol=0)
    tail_hidden = torch.zeros_like(reference[3])
    tail_pos = torch.full(reference[3].shape[:2], -1, dtype=torch.long)
    tail_hidden[:, 0], tail_pos[:, 0] = consumed[3][:, block_size], length - 1
    imported_draft = draft.model(
        input_ids=noise,
        position_ids=noise_pos,
        target_hidden=tail_hidden,
        position_ids_target=tail_pos,
        past_key_values=producer_cache[4:],
        batch_index=slot,
    )
    torch.testing.assert_close(imported_draft.logits, reference_draft.logits, rtol=3e-4, atol=3e-4)
    torch.testing.assert_close(imported_draft.logits.argmax(-1), reference_draft.logits.argmax(-1), rtol=0, atol=0)

    # The following regular PR #187 call commits that token and verifies a new block.
    ids[:, block_size:] = torch.randint(10, 64, (1, block_size))
    pos[:, block_size:] = torch.arange(length, length + block_size)
    expected = target_call(baseline, ids, pos, target_cache, 0, image_index)
    ids[:, 0], pos[:, 0] = tokens[:, -1], length - 1
    actual = target_call(baseline, ids, pos, consumed[-1], 0, image_index)
    torch.testing.assert_close(actual[0], expected[0], rtol=3e-4, atol=3e-4)
    torch.testing.assert_close(actual[0].argmax(-1), expected[0].argmax(-1), rtol=0, atol=0)
    for a, b in zip(actual[-1], expected[-1], strict=True):
        for received, reference in zip(a, b, strict=True):
            torch.testing.assert_close(received, reference, rtol=3e-4, atol=3e-4)
