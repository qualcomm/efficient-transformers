# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

import json
import math
from copy import deepcopy
from typing import Optional, Tuple

import numpy as np
import onnxruntime as ort
import pytest
import torch
from transformers import AutoModelForImageTextToText
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeVisionConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeVisionAttention

from QEfficient import QEFFAutoModelForImageTextToText
from QEfficient.transformers.models.pytorch_transforms import KVCacheTransform
from QEfficient.transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
from QEfficient.transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import QEffQwen3_5MoeVisionAttention
from tests.unit_test.models import test_model_quickcheck as quickcheck

# Divides cleanly into both num_query_blocks (44) and num_key_value_blocks (4)
# on the class, so no block in either loop degenerates to an empty slice.
SEQ_LENGTH = 176
DIM = 16
NUM_HEADS = 4
HEAD_DIM = DIM // NUM_HEADS


def _build_attention() -> QEffQwen3_5MoeVisionAttention:
    # QEffQwen3_5MoeVisionAttention.__init__ calls super().__init__() with no
    # args, but the parent HF class requires a config object -- it's never
    # actually constructed via __init__ in production (the class gets
    # attached to an already-built module instead). Bypass __init__ here,
    # same as the existing GDN head-blocking test does for its layer class.
    torch.manual_seed(0)
    attn = object.__new__(QEffQwen3_5MoeVisionAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = NUM_HEADS
    attn.head_dim = HEAD_DIM
    attn.qkv = torch.nn.Linear(DIM, DIM * 3, bias=True)
    attn.proj = torch.nn.Linear(DIM, DIM)
    attn.eval()
    return attn


def _run_forward(attn, hidden_states, cu_seqlens, cos, sin, head_block_size):
    attn.head_block_size = head_block_size
    with torch.no_grad():
        return attn(
            hidden_states=hidden_states,
            cu_seqlens=cu_seqlens,
            position_embeddings=(cos, sin),
        )


def test_vision_attention_default_head_block_size_is_four():
    attn = _build_attention()
    assert attn.head_block_size == 4


@pytest.mark.parametrize("head_block_size", [None, 1, 2, 4])
def test_vision_attention_head_blocking_matches_unblocked(head_block_size):
    """Head blocking only changes how many heads are processed together per
    step; it must not change the numerical result. Compare every blocked
    configuration against the unblocked (head_block_size=None) reference on
    a tiny randomly-initialized attention module."""
    torch.manual_seed(42)
    attn = _build_attention()

    hidden_states = torch.randn(SEQ_LENGTH, DIM)
    cu_seqlens = torch.tensor([0, SEQ_LENGTH], dtype=torch.int32)
    cos = torch.randn(SEQ_LENGTH, HEAD_DIM)
    sin = torch.randn(SEQ_LENGTH, HEAD_DIM)

    reference_output = _run_forward(attn, hidden_states, cu_seqlens, cos, sin, head_block_size=None)
    blocked_output = _run_forward(attn, hidden_states, cu_seqlens, cos, sin, head_block_size=head_block_size)

    torch.testing.assert_close(blocked_output, reference_output)


def test_vision_attention_head_blocking_output_shape_and_finite():
    torch.manual_seed(7)
    attn = _build_attention()

    hidden_states = torch.randn(SEQ_LENGTH, DIM)
    cu_seqlens = torch.tensor([0, SEQ_LENGTH], dtype=torch.int32)
    cos = torch.randn(SEQ_LENGTH, HEAD_DIM)
    sin = torch.randn(SEQ_LENGTH, HEAD_DIM)

    output = _run_forward(attn, hidden_states, cu_seqlens, cos, sin, head_block_size=2)

    assert output.shape == (SEQ_LENGTH, DIM)
    assert torch.isfinite(output).all()


# Unblocked release reference retained locally so CI does not require Git history.
def _release_vision_attention_forward(
    self,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rotary_pos_emb: Optional[torch.Tensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    seq_length = hidden_states.shape[0]
    q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    if position_embeddings is None:
        modeling_qwen3_5_moe.logger.warning(
            "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
            "through `rotary_pos_emb` (2D tensor of RoPE theta values), to using externally computed "
            "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.54 `rotary_pos_emb` will be "
            "removed and `position_embeddings` will be mandatory."
        )
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
    else:
        cos, sin = position_embeddings
    q, k = modeling_qwen3_5_moe.apply_rotary_pos_emb_vision(q, k, cos, sin)

    if attention_mask is None:
        seq_len = q.shape[0]
        rows = torch.arange(seq_len, device=q.device).view(1, -1)
        cols = torch.arange(seq_len, device=q.device).view(-1, 1)
        start = cu_seqlens[:-1].view(-1, 1, 1)
        end = cu_seqlens[1:].view(-1, 1, 1)
        row_mask = (rows >= start) & (rows < end)
        col_mask = (cols >= start) & (cols < end)
        attention_mask = ~(row_mask & col_mask).any(dim=0).unsqueeze(0)
        attention_mask = torch.where(
            attention_mask,
            torch.tensor(modeling_qwen3_5_moe.MIN_MASKED_ATTENTION_VALUE, device=q.device, dtype=q.dtype),
            torch.zeros((), device=q.device, dtype=q.dtype),
        )

    q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    sequence_length = q.shape[-2]
    query_block_starts = [(-(-i * sequence_length) // self.num_query_blocks) for i in range(self.num_query_blocks)]
    key_value_block_starts = [
        (-(-i * sequence_length) // self.num_key_value_blocks) for i in range(self.num_key_value_blocks)
    ]
    output_blocks = []

    for query_block_index in range(self.num_query_blocks):
        query_start = query_block_starts[query_block_index]
        query_end = (
            sequence_length
            if query_block_index == self.num_query_blocks - 1
            else query_block_starts[query_block_index + 1]
        )
        query_block = q[:, query_start:query_end, :]
        query_block_length = query_end - query_start

        running_max = torch.full(
            (query_block.shape[0], query_block_length),
            float(modeling_qwen3_5_moe.MIN_MASKED_ATTENTION_VALUE),
            device=query_block.device,
            dtype=query_block.dtype,
        )
        running_denominator = torch.zeros_like(running_max)
        running_output = torch.zeros(
            (query_block.shape[0], query_block_length, self.head_dim),
            device=query_block.device,
            dtype=query_block.dtype,
        )

        # Stream key/value blocks through an online Softmax so the complete
        # [query_block, sequence_length] score tensor is never materialized.
        for key_value_block_index in range(self.num_key_value_blocks):
            key_value_start = key_value_block_starts[key_value_block_index]
            key_value_end = (
                sequence_length
                if key_value_block_index == self.num_key_value_blocks - 1
                else key_value_block_starts[key_value_block_index + 1]
            )
            key_block = k[:, key_value_start:key_value_end, :]
            value_block = v[:, key_value_start:key_value_end, :]
            attention_scores = torch.matmul(query_block, key_block.transpose(1, 2)) / math.sqrt(self.head_dim)
            if attention_mask.ndim > 0:
                attention_scores = (
                    attention_scores + attention_mask[..., query_start:query_end, key_value_start:key_value_end]
                )
            else:
                attention_scores = attention_scores + attention_mask

            block_maximum = attention_scores.max(dim=-1).values
            updated_maximum = torch.maximum(running_max, block_maximum)
            rescale = torch.exp(running_max - updated_maximum)
            block_exponential = torch.exp(attention_scores - updated_maximum.unsqueeze(-1))
            running_output = running_output * rescale.unsqueeze(-1) + torch.matmul(
                block_exponential.to(value_block.dtype), value_block
            )
            running_denominator = running_denominator * rescale + block_exponential.sum(dim=-1)
            running_max = updated_maximum

        output_blocks.append((running_output / running_denominator.unsqueeze(-1)).to(query_block.dtype))

    attn_output = torch.cat(output_blocks, dim=-2).transpose(0, 1)
    attn_output = attn_output.reshape(seq_length, -1)
    attn_output = self.proj(attn_output)
    return attn_output


@pytest.fixture(scope="module")
def release_attention_forward():
    return _release_vision_attention_forward


def _native_attention_pair(num_heads, dtype):
    torch.manual_seed(123)
    config = Qwen3_5MoeVisionConfig(
        hidden_size=num_heads * 8,
        num_heads=num_heads,
        depth=1,
        intermediate_size=num_heads * 16,
        out_hidden_size=32,
    )
    config._attn_implementation = "eager"
    hf_attention = Qwen3_5MoeVisionAttention(config).to(dtype).eval()
    qeff_attention, transformed = KVCacheTransform.apply(deepcopy(hf_attention))
    assert transformed
    assert isinstance(qeff_attention, QEffQwen3_5MoeVisionAttention)
    return hf_attention, qeff_attention


def _native_attention_inputs(attention, sequence_length, packed):
    generator = torch.Generator().manual_seed(321)
    dtype = attention.qkv.weight.dtype
    angles = torch.randn(sequence_length, attention.head_dim // 2, generator=generator)
    angles = torch.cat((angles, angles), dim=-1)
    boundaries = [0, sequence_length // 3, sequence_length] if packed else [0, sequence_length]
    return {
        "hidden_states": torch.randn(sequence_length, attention.dim, generator=generator).to(dtype),
        "cu_seqlens": torch.tensor(boundaries, dtype=torch.int32),
        "position_embeddings": (angles.cos().to(dtype), angles.sin().to(dtype)),
    }


def _attention_tolerances(dtype):
    if dtype == torch.float16:
        return {"atol": 2e-3, "rtol": 2e-3}
    if dtype == torch.bfloat16:
        return {"atol": 2e-2, "rtol": 2e-2}
    return {"atol": 2e-6, "rtol": 1e-5}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_heads,head_block_size", [(16, 4), (6, 4), (16, 3), (2, 4), (16, None)])
@pytest.mark.parametrize("sequence_length,packed", [(4, False), (47, False), (47, True), (176, False)])
def test_native_head_blocking_matches_release_and_hf(
    release_attention_forward, dtype, num_heads, head_block_size, sequence_length, packed
):
    hf_attention, qeff_attention = _native_attention_pair(num_heads, dtype)
    qeff_attention.head_block_size = head_block_size
    inputs = _native_attention_inputs(qeff_attention, sequence_length, packed)
    with torch.no_grad():
        release_output = release_attention_forward(qeff_attention, **inputs)
        blocked_output = qeff_attention(**inputs)
        hf_output = hf_attention(**inputs)
    finite_reference = torch.isfinite(release_output)
    torch.testing.assert_close(
        blocked_output[finite_reference], release_output[finite_reference], **_attention_tolerances(dtype)
    )
    torch.testing.assert_close(blocked_output, hf_output, **_attention_tolerances(dtype))


@pytest.mark.parametrize("sequence_length", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_short_vision_attention_matches_hf(sequence_length, dtype):
    hf_attention, attention = _native_attention_pair(16, dtype)
    inputs = _native_attention_inputs(attention, sequence_length, False)
    with torch.no_grad():
        output = attention(**inputs)
        expected = hf_attention(**inputs)
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, expected, **_attention_tolerances(dtype))


def _masked_attention_inputs(attention, mask_kind):
    inputs = _native_attention_inputs(attention, 47, False)
    if mask_kind == "scalar":
        inputs["attention_mask"] = torch.tensor(0.0)
    elif mask_kind in ("shared", "shared_4d"):
        inputs["attention_mask"] = torch.triu(torch.full((1, 47, 47), -10000.0), diagonal=1)
        if mask_kind == "shared_4d":
            inputs["attention_mask"] = inputs["attention_mask"].unsqueeze(0)
    else:
        inputs["attention_mask"] = torch.triu(torch.full((16, 47, 47), -10000.0), diagonal=1)
        inputs["attention_mask"][:, :, 0] += torch.arange(16, dtype=torch.float32).view(16, 1) * 0.25
        if mask_kind == "per_head_4d":
            inputs["attention_mask"] = inputs["attention_mask"].unsqueeze(0)
    inputs["attention_mask"] = inputs["attention_mask"].to(attention.qkv.weight.dtype)
    return inputs


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_block_size", [None, 3, 4])
@pytest.mark.parametrize("mask_kind", ["scalar", "shared", "shared_4d", "per_head", "per_head_4d"])
def test_native_head_blocking_preserves_attention_mask_contract(
    release_attention_forward, mask_kind, head_block_size, dtype
):
    _, attention = _native_attention_pair(16, dtype)
    attention.head_block_size = head_block_size
    inputs = _masked_attention_inputs(attention, mask_kind)
    with torch.no_grad():
        release_output = release_attention_forward(attention, **inputs)
        blocked_output = attention(**inputs)
    torch.testing.assert_close(blocked_output, release_output, **_attention_tolerances(dtype))


def test_native_head_blocking_preserves_legacy_rotary_input(release_attention_forward):
    _, attention = _native_attention_pair(16, torch.float32)
    inputs = _native_attention_inputs(attention, 47, False)
    del inputs["position_embeddings"]
    inputs["rotary_pos_emb"] = torch.randn(47, attention.head_dim // 2)
    with torch.no_grad():
        release_output = release_attention_forward(attention, **inputs)
        blocked_output = attention(**inputs)
    torch.testing.assert_close(blocked_output, release_output, **_attention_tolerances(torch.float32))


@pytest.mark.parametrize("sequence_length", [47, 176])
def test_native_head_blocking_gradient_matches_release(release_attention_forward, sequence_length):
    _, attention = _native_attention_pair(16, torch.float32)
    inputs = _native_attention_inputs(attention, sequence_length, False)
    inputs["hidden_states"].requires_grad_()
    release_attention = deepcopy(attention)
    reference_inputs = deepcopy(inputs)
    release_output = release_attention_forward(release_attention, **reference_inputs)
    blocked_output = attention(**inputs)
    release_output.square().sum().backward()
    blocked_output.square().sum().backward()
    torch.testing.assert_close(
        inputs["hidden_states"].grad, reference_inputs["hidden_states"].grad, atol=2e-6, rtol=1e-5
    )
    for name, parameter in attention.named_parameters():
        reference_parameter = dict(release_attention.named_parameters())[name]
        torch.testing.assert_close(parameter.grad, reference_parameter.grad, atol=2e-5, rtol=1e-5)


class _AttentionExport(torch.nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention

    def forward(self, hidden_states, cu_seqlens, cos, sin, attention_mask=None):
        return self.attention(hidden_states, cu_seqlens, position_embeddings=(cos, sin), attention_mask=attention_mask)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_native_attention_meta_export_does_not_lift_mask_constants(dtype):
    _, attention = _native_attention_pair(16, dtype)
    inputs = _native_attention_inputs(attention, 4, False)
    cos, sin = inputs["position_embeddings"]
    args = tuple(value.to("meta") for value in (inputs["hidden_states"], inputs["cu_seqlens"], cos, sin))
    exported = torch.export.export(_AttentionExport(attention.to("meta")), args)
    assert not any(value.is_meta for value in exported.constants.values() if isinstance(value, torch.Tensor))


@pytest.mark.parametrize("head_block_size", [None, 3, 4])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_native_head_blocking_onnxruntime_parity(tmp_path, release_attention_forward, head_block_size, packed, dtype):
    hf_attention, attention = _native_attention_pair(16, dtype)
    attention.head_block_size = head_block_size
    inputs = _native_attention_inputs(attention, 47, packed)
    cos, sin = inputs["position_embeddings"]
    args = (inputs["hidden_states"], inputs["cu_seqlens"], cos, sin)
    input_names = ["hidden_states", "cu_seqlens", "cos", "sin"]
    onnx_path = tmp_path / "vision_attention.onnx"
    with torch.no_grad():
        torch.onnx.export(
            _AttentionExport(attention),
            args,
            onnx_path,
            input_names=input_names,
            output_names=["attn_output"],
            opset_version=17,
            dynamo=False,
        )
        release_output = release_attention_forward(attention, **inputs).numpy()
        hf_output = hf_attention(**inputs).numpy()
        qeff_output = attention(**inputs).numpy()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    output = session.run(None, {name: value.numpy() for name, value in zip(input_names, args)})[0]
    finite_reference = np.isfinite(release_output)
    np.testing.assert_allclose(
        output[finite_reference], release_output[finite_reference], **_attention_tolerances(dtype)
    )
    np.testing.assert_allclose(output, hf_output, **_attention_tolerances(dtype))
    np.testing.assert_allclose(output, qeff_output, **_attention_tolerances(dtype))


@pytest.mark.parametrize("head_block_size", [3, 4])
@pytest.mark.parametrize("mask_kind", ["shared_4d", "per_head", "per_head_4d"])
def test_head_mask_onnxruntime_matches_release(tmp_path, release_attention_forward, head_block_size, mask_kind):
    _, attention = _native_attention_pair(16, torch.float32)
    attention.head_block_size = head_block_size
    inputs = _masked_attention_inputs(attention, mask_kind)
    cos, sin = inputs["position_embeddings"]
    args = (inputs["hidden_states"], inputs["cu_seqlens"], cos, sin, inputs["attention_mask"])
    input_names = ["hidden_states", "cu_seqlens", "cos", "sin", "attention_mask"]
    onnx_path = tmp_path / "masked_vision_attention.onnx"
    with torch.no_grad():
        torch.onnx.export(
            _AttentionExport(attention),
            args,
            onnx_path,
            input_names=input_names,
            output_names=["attn_output"],
            opset_version=17,
            dynamo=False,
        )
        expected = release_attention_forward(attention, **inputs).numpy()
        pytorch_output = attention(**inputs).numpy()
    session = quickcheck._ort_session(onnx_path)
    feed = dict(zip(input_names, (value.numpy() for value in args)))
    actual = session.run(None, {item.name: feed[item.name] for item in session.get_inputs()})[0]
    np.testing.assert_allclose(actual, expected, **_attention_tolerances(torch.float32))
    np.testing.assert_allclose(actual, pytorch_output, **_attention_tolerances(torch.float32))


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_size,frames,height,width", [(1, 1, 4, 4), (1, 1, 4, 6), (2, 1, 4, 4), (1, 2, 4, 4)])
def test_complete_tiny_vision_encoder_preserves_release(
    release_attention_forward, monkeypatch, model_type, dtype, batch_size, frames, height, width
):
    hf_model, qeff_model = _complete_tiny_vision_pair(model_type, dtype)
    vision_config = hf_model.config.vision_config
    patch_dim = vision_config.in_channels * vision_config.temporal_patch_size * vision_config.patch_size**2
    pixels = torch.randn(batch_size * frames * height * width, patch_dim).to(dtype)
    hf_grid = torch.tensor([[frames, height, width]] * batch_size, dtype=torch.int64)
    qeff_grid = torch.zeros(batch_size, frames, height, width, dtype=torch.int64)
    with torch.no_grad():
        hf_output = hf_model.model.visual(pixels, hf_grid)
        if hasattr(hf_output, "pooler_output"):
            hf_output = hf_output.pooler_output
        if isinstance(hf_output, (tuple, list)):
            hf_output = hf_output[0]
        blocked_output = qeff_model.model.model.visual(pixels, qeff_grid)
        with monkeypatch.context() as patch:
            patch.setattr(QEffQwen3_5MoeVisionAttention, "forward", release_attention_forward)
            release_output = qeff_model.model.model.visual(pixels, qeff_grid)
    if frames == 1:
        finite_reference = torch.isfinite(release_output)
        torch.testing.assert_close(
            blocked_output[finite_reference], release_output[finite_reference], **_attention_tolerances(dtype)
        )
    torch.testing.assert_close(blocked_output, hf_output, **_attention_tolerances(dtype))


def _complete_tiny_vision_pair(model_type, dtype):
    config = quickcheck._tiny_qwen_config(model_type)
    config.vision_config.hidden_size = 128
    config.vision_config.num_heads = 16
    config.vision_config.intermediate_size = 256
    config._attn_implementation = "eager"
    torch.manual_seed(789)
    hf_model = AutoModelForImageTextToText.from_config(config).to(dtype).eval()
    qeff_model = QEFFAutoModelForImageTextToText(deepcopy(hf_model), kv_offload=True)
    return hf_model, qeff_model


@pytest.mark.parametrize("use_onnx_subfunctions", [False, True])
def test_tiny_vision_weight_free_export_serializes_packed_mask(tmp_path, use_onnx_subfunctions):
    checkpoint = quickcheck._tiny_qwen_checkpoint_path("qwen3_5_moe", tmp_path)
    qeff_model = QEFFAutoModelForImageTextToText.from_pretrained(
        str(checkpoint), kv_offload=True, weight_free=True, dtype=torch.float32
    )
    qeff_model.vision_model.model.eval()
    inputs = {
        "pixel_values": torch.randn(32, 48),
        "image_grid_thw": torch.zeros(2, 1, 4, 4, dtype=torch.int64),
    }
    path = quickcheck._exported_onnx_path(
        qeff_model.vision_model.export(
            inputs,
            ["vision_embeds"],
            {},
            export_dir=tmp_path / "encoder",
            offload_pt_weights=False,
            use_onnx_subfunctions=use_onnx_subfunctions,
            dynamo=True,
        )
    )
    assert path.is_file()
    assert path.with_name("weight_spec.json").is_file()


@pytest.mark.parametrize("use_onnx_subfunctions", [False, True])
def test_vision_export_cache_distinguishes_head_blocking(tmp_path, monkeypatch, use_onnx_subfunctions):
    _, qeff_model = _complete_tiny_vision_pair("qwen3_5_moe", torch.float32)
    attention_layers = [
        module
        for module in qeff_model.vision_model.model.modules()
        if isinstance(module, QEffQwen3_5MoeVisionAttention)
    ]
    assert attention_layers
    inputs = {"pixel_values": torch.randn(64, 48), "image_grid_thw": torch.zeros(1, 1, 8, 8, dtype=torch.int64)}

    def export_encoder(directory):
        return quickcheck._exported_onnx_path(
            qeff_model.vision_model.export(
                inputs,
                ["vision_embeds"],
                {},
                export_dir=directory,
                offload_pt_weights=False,
                use_onnx_subfunctions=use_onnx_subfunctions,
            )
        )

    for attention in attention_layers:
        attention.head_block_size = None
    unblocked_path = export_encoder(tmp_path / "encoder")
    for attention in attention_layers:
        attention.head_block_size = 4
    blocked_path = export_encoder(tmp_path / "encoder")
    fresh_blocked_path = export_encoder(tmp_path / "fresh_encoder")
    assert fresh_blocked_path.is_file()
    assert blocked_path != unblocked_path, "Changed head blocking reused the previously exported encoder"
    metadata = json.loads((blocked_path.parent / "hashed_export_params.json").read_text())
    assert metadata["qwen3_5_moe_vision_attention_version"] == 2
    assert metadata["vision_attention_blocking"] == [
        {
            "head_block_size": 4,
            "num_query_blocks": attention.num_query_blocks,
            "num_key_value_blocks": attention.num_key_value_blocks,
        }
        for attention in attention_layers
    ]

    def unexpected_export(*args, **kwargs):
        pytest.fail("Unchanged head blocking should reuse the warm export")

    monkeypatch.setattr(torch.onnx, "export", unexpected_export)
    assert export_encoder(tmp_path / "encoder") == blocked_path


@pytest.mark.parametrize("use_onnx_subfunctions", [False, True])
@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
@pytest.mark.parametrize("batch_size,frames,height,width", [(1, 1, 4, 4), (2, 1, 4, 4), (1, 2, 6, 8)])
def test_complete_tiny_vision_encoder_export_parity(
    tmp_path, use_onnx_subfunctions, model_type, batch_size, frames, height, width
):
    hf_model, qeff_model = _complete_tiny_vision_pair(model_type, torch.float32)
    sequence_length = batch_size * frames * height * width
    pixels = torch.randn(sequence_length, 48)
    qeff_grid = torch.zeros(batch_size, frames, height, width, dtype=torch.int64)
    inputs = {"pixel_values": pixels, "image_grid_thw": qeff_grid}
    with torch.no_grad():
        hf_output = (
            hf_model.model.visual(pixels, torch.tensor([[frames, height, width]] * batch_size))
            .pooler_output.reshape(batch_size, sequence_length // batch_size, 16)
            .numpy()
        )
        qeff_output = qeff_model.vision_model.model(**inputs).numpy()
    onnx_path = quickcheck._exported_onnx_path(
        qeff_model.vision_model.export(
            inputs,
            ["vision_embeds"],
            {},
            export_dir=tmp_path / "encoder",
            offload_pt_weights=False,
            use_onnx_subfunctions=use_onnx_subfunctions,
        )
    )
    session = quickcheck._ort_session(onnx_path)
    ort_inputs = {item.name: inputs[item.name].numpy() for item in session.get_inputs()}
    ort_output = session.run(None, ort_inputs)[0]
    np.testing.assert_allclose(qeff_output, hf_output, atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(ort_output, qeff_output, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
@pytest.mark.parametrize("use_onnx_subfunctions", [False, True])
def test_vision_export_preserves_dynamic_frames_and_portrait_inputs(tmp_path, model_type, use_onnx_subfunctions):
    hf_model, qeff_model = _complete_tiny_vision_pair(model_type, torch.float32)
    inputs = {"pixel_values": torch.randn(160, 48), "image_grid_thw": torch.zeros(2, 1, 8, 10, dtype=torch.int64)}
    axes = {
        "pixel_values": {0: "grid_height", 1: "grid_width"},
        "image_grid_thw": {0: "vision_batch_size", 1: "time", 2: "grid_h", 3: "grid_w"},
    }
    path = quickcheck._exported_onnx_path(
        qeff_model.vision_model.export(
            inputs,
            ["vision_embeds"],
            axes,
            export_dir=tmp_path / "dynamic_encoder",
            offload_pt_weights=False,
            use_onnx_subfunctions=use_onnx_subfunctions,
        )
    )
    session = quickcheck._ort_session(path)
    for batch, frames, height, width in [(2, 1, 8, 8), (1, 2, 8, 10), (1, 2, 10, 8), (1, 1, 8, 8)]:
        pixels = torch.randn(batch * frames * height * width, 48)
        grid = torch.zeros(batch, frames, height, width, dtype=torch.int64)
        with torch.no_grad():
            expected = hf_model.model.visual(pixels, torch.tensor([[frames, height, width]] * batch))
            expected = expected.pooler_output.reshape(batch, frames * height * width, 16).numpy()
        values = {"pixel_values": pixels.numpy(), "image_grid_thw": grid.numpy()}
        actual = session.run(None, {item.name: values[item.name] for item in session.get_inputs()})[0]
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-5)
