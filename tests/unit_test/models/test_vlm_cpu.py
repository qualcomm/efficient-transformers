# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""
CPU-only tests for VLM (Vision-Language Model) support in QEfficient.

Tests verify:
  - QEFFAutoModelForImageTextToText class structure
  - QEFFAutoModelForImageTextToText error paths (generate without compile, compile with invalid args)
  - _QEffAutoModelForImageTextToTextDualQPC class structure
  - VLM auto-class mapping in MODEL_CLASS_MAPPING

All tests run on CPU only. No actual model loading or QAIC hardware execution.
"""

import copy
import logging
from types import SimpleNamespace

import pytest
import torch
from torch import nn


class _CompileOnlyModule:
    def __init__(self, name, calls):
        self.onnx_path = f"{name}.onnx"
        self.qpc_path = None
        self._calls = calls
        self.transform_calls = []

    def transform(self, **kwargs):
        self.transform_calls.append(kwargs)

    def _compile(self, **kwargs):
        self._calls.append(kwargs)
        self.qpc_path = f"{self.onnx_path}.qpc"
        return self.qpc_path


class _CompileOnlyVLM:
    config = SimpleNamespace(torch_dtype=torch.float32, model_type="dummy_vlm")
    name_or_path = "dummy-vlm"

    def get_output_names(self, kv_offload=False):
        if kv_offload:
            return {"vision": ["vision_state_RetainedState"], "lang": ["past_key.0_RetainedState"]}
        return ["past_key.0_RetainedState"]

    def get_specializations(self, **kwargs):
        if kwargs.get("kv_offload"):
            return {"vision": [{"batch_size": 1}], "lang": [{"batch_size": 1}]}, dict(kwargs)
        return [{"batch_size": 1}], dict(kwargs)


@pytest.fixture
def dual_qpc_compile_model():
    from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

    calls = []
    model = object.__new__(_QEffAutoModelForImageTextToTextDualQPC)
    model.model = _CompileOnlyVLM()
    model.dflash_tlm = False
    model.vision_model = _CompileOnlyModule("vision", calls)
    model.lang_model = _CompileOnlyModule("lang", calls)
    model.continuous_batching = False
    model.ccl_enabled = False
    model.comp_ctx_lengths_prefill = None
    model.comp_ctx_lengths_decode = None
    return model, calls


class _ExportOnlyVLM(_CompileOnlyVLM):
    def get_dummy_inputs(self, **kwargs):
        return {
            "vision": {"pixel_values": torch.zeros((1, 1), dtype=torch.float32)},
            "lang": {"input_ids": torch.zeros((1, 1), dtype=torch.int64)},
        }

    def get_onnx_dynamic_axes(self, **kwargs):
        return {
            "vision": {"pixel_values": {0: "batch_size"}},
            "lang": {"input_ids": {0: "batch_size"}},
        }


# ---------------------------------------------------------------------------
# Tests: QEFFAutoModelForImageTextToText structure
# ---------------------------------------------------------------------------


class TestQEFFAutoModelForImageTextToTextStructure:
    """QEFFAutoModelForImageTextToText must have correct class-level structure."""

    def test_qeff_auto_model_for_image_text_to_text_importable(self):
        """QEFFAutoModelForImageTextToText must be importable."""
        from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForImageTextToText

        assert QEFFAutoModelForImageTextToText is not None

    def test_has_from_pretrained_classmethod(self):
        """QEFFAutoModelForImageTextToText must have from_pretrained classmethod."""
        from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForImageTextToText

        assert hasattr(QEFFAutoModelForImageTextToText, "from_pretrained")
        assert callable(QEFFAutoModelForImageTextToText.from_pretrained)

    def test_has_hf_auto_class(self):
        """QEFFAutoModelForImageTextToText must have _hf_auto_class."""
        from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForImageTextToText

        assert hasattr(QEFFAutoModelForImageTextToText, "_hf_auto_class")

    def test_importable_from_public_api(self):
        """QEFFAutoModelForImageTextToText must be importable from QEfficient."""
        import QEfficient

        assert hasattr(QEfficient, "QEFFAutoModelForImageTextToText")
        from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForImageTextToText

        assert QEfficient.QEFFAutoModelForImageTextToText is QEFFAutoModelForImageTextToText

    def test_is_factory_class(self):
        """QEFFAutoModelForImageTextToText is a factory class with __new__ method."""
        from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForImageTextToText

        assert hasattr(QEFFAutoModelForImageTextToText, "__new__")


def test_qwen2_5_vl_patch_embed_exports_rank_one_conv_bias(tmp_path):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionPatchEmbed

    from QEfficient.transformers.models.pytorch_transforms import KVCacheTransform
    from QEfficient.transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        QEffQwen2_5_VisionPatchEmbed,
    )

    patch_embed = Qwen2_5_VisionPatchEmbed(patch_size=2, temporal_patch_size=2, embed_dim=4)
    expected_patch_embed = copy.deepcopy(patch_embed)
    original_projection = patch_embed.proj
    vision_model = nn.Module()
    vision_model.patch_embed = patch_embed
    vision_model, transformed = KVCacheTransform.apply(vision_model)
    assert transformed
    assert isinstance(vision_model.patch_embed, QEffQwen2_5_VisionPatchEmbed)
    assert vision_model.patch_embed.proj is not original_projection
    assert vision_model.patch_embed.proj.weight is original_projection.weight
    assert QEffQwen2_5_VisionPatchEmbed.forward is Qwen2_5_VisionPatchEmbed.forward
    assert "patch_embed.proj.bias" not in vision_model.state_dict()
    assert "patch_embed.proj.bias" in dict(vision_model.named_buffers())

    input_values = torch.randn(3, 3 * 2 * 2 * 2)
    torch.testing.assert_close(vision_model.patch_embed(input_values), expected_patch_embed(input_values))

    meta_patch_embed = Qwen2_5_VisionPatchEmbed(patch_size=2, temporal_patch_size=2, embed_dim=4).to(device="meta")
    meta_model = nn.Module()
    meta_model.patch_embed = meta_patch_embed
    meta_model, transformed = KVCacheTransform.apply(meta_model)
    assert transformed
    meta_patch_embed = meta_model.patch_embed.eval()
    assert meta_patch_embed.proj.bias.device.type == "cpu"
    onnx_program = torch.onnx.export(
        meta_patch_embed,
        (torch.empty(3, 3 * 2 * 2 * 2, device="meta"),),
        dynamo=True,
        optimize=False,
    )
    conv_node = next(node for node in onnx_program.model.graph if node.op_type == "Conv")
    assert conv_node.inputs[2].shape.rank() == 1
    onnx_program.apply_weights({"proj.weight": torch.zeros(4, 3, 2, 2, 2)})
    onnx_path = tmp_path / "qwen2_5_vl_patch_embed.onnx"
    onnx_program.save(onnx_path)
    assert onnx_path.is_file()


def test_weight_free_vlm_rejects_single_qpc():
    from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForImageTextToText

    with pytest.raises(
        NotImplementedError,
        match=r"weight-free export is only supported with kv_offload=True \(dual-QPC mode\)",
    ):
        QEFFAutoModelForImageTextToText.from_pretrained.__func__.__wrapped__(
            QEFFAutoModelForImageTextToText,
            "dummy-model",
            kv_offload=False,
            weight_free=True,
        )


def test_weight_free_vlm_defaults_to_dual_qpc(monkeypatch):
    from QEfficient.transformers.models import modeling_auto
    from QEfficient.transformers.models.modeling_auto import QEFFAutoModelForImageTextToText

    meta_model = object()
    dual_wrapper = object()
    dual_calls = []

    monkeypatch.setattr(modeling_auto, "validate_dynamo_export_requirements", lambda feature_name: None)
    monkeypatch.setattr(modeling_auto, "_build_meta_model", lambda *args, **kwargs: meta_model)

    def build_dual(model, continuous_batching=False, qaic_config=None, **kwargs):
        dual_calls.append((model, continuous_batching, qaic_config, kwargs))
        return dual_wrapper

    monkeypatch.setattr(modeling_auto, "_QEffAutoModelForImageTextToTextDualQPC", build_dual)
    monkeypatch.setattr(
        modeling_auto,
        "_QEFFAutoModelForImageTextToTextSingleQPC",
        lambda *args, **kwargs: pytest.fail("weight-free VLM must not select the single-QPC wrapper"),
    )

    result = QEFFAutoModelForImageTextToText.from_pretrained.__func__.__wrapped__(
        QEFFAutoModelForImageTextToText,
        "dummy-model",
        weight_free=True,
    )

    assert result is dual_wrapper
    assert dual_calls[0][0] is meta_model
    assert dual_calls[0][3]["weight_free"] is True


# ---------------------------------------------------------------------------
# Tests: Internal VLM classes structure
# ---------------------------------------------------------------------------


class TestInternalVLMClassesStructure:
    """Internal VLM classes must have correct structure."""

    def test_dual_qpc_class_has_compile_method(self):
        """_QEffAutoModelForImageTextToTextDualQPC must have compile method."""
        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        assert hasattr(_QEffAutoModelForImageTextToTextDualQPC, "compile")
        assert callable(_QEffAutoModelForImageTextToTextDualQPC.compile)

    def test_dual_qpc_class_has_generate_method(self):
        """_QEffAutoModelForImageTextToTextDualQPC must have generate method."""
        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        assert hasattr(_QEffAutoModelForImageTextToTextDualQPC, "generate")
        assert callable(_QEffAutoModelForImageTextToTextDualQPC.generate)

    def test_dual_qpc_class_has_export_method(self):
        """_QEffAutoModelForImageTextToTextDualQPC must have export method."""
        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        assert hasattr(_QEffAutoModelForImageTextToTextDualQPC, "export")
        assert callable(_QEffAutoModelForImageTextToTextDualQPC.export)

    def test_sampler_export_uses_decoder_vocab_size_for_nested_vlm(self):
        """Dual-QPC sampler export must use the decoder config for nested VLMs."""
        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        class _QwenLikeVLM:
            config = SimpleNamespace(model_type="qwen2_5_vl")
            dummy_input_kwargs = None

            def get_dummy_inputs(self, **kwargs):
                self.dummy_input_kwargs = kwargs
                return {"vision": {}, "lang": {"input_ids": torch.zeros((1, 1), dtype=torch.long)}}

            def get_onnx_dynamic_axes(self, **kwargs):
                return {"vision": {}, "lang": {}}

            def get_output_names(self, kv_offload=False):
                assert kv_offload
                return {"vision": ["vision"], "lang": ["logits"]}

        class _Decoder:
            def __init__(self):
                self.qaic_config = {"include_sampler": True, "max_top_k_ids": 16}
                self.model = SimpleNamespace(qaic_config=self.qaic_config)
                self.get_model_config = {"vocab_size": 97}
                self.onnx_path = "lang.onnx"
                self.exported_inputs = None
                self.hash_params = {}

            def export(self, inputs, output_names, dynamic_axes, **kwargs):
                self.exported_inputs = inputs

        class _Vision:
            onnx_path = "vision.onnx"

        qeff_model = object.__new__(_QEffAutoModelForImageTextToTextDualQPC)
        qeff_model.model = _QwenLikeVLM()
        qeff_model.dflash_tlm = False
        qeff_model.lang_model = _Decoder()
        qeff_model.vision_model = _Vision()
        qeff_model.continuous_batching = False
        qeff_model.comp_ctx_lengths_decode = None
        qeff_model._weight_free = True

        qeff_model.export(skip_vision=True)

        assert qeff_model.model.dummy_input_kwargs["weight_free"] is True
        assert qeff_model.lang_model.exported_inputs["past_repetition_penalty_buffer"].shape == (1, 97)

    def test_single_qpc_class_has_compile_method(self):
        """_QEFFAutoModelForImageTextToTextSingleQPC must have compile method."""
        from QEfficient.transformers.models.modeling_auto import _QEFFAutoModelForImageTextToTextSingleQPC

        assert hasattr(_QEFFAutoModelForImageTextToTextSingleQPC, "compile")
        assert callable(_QEFFAutoModelForImageTextToTextSingleQPC.compile)

    def test_single_qpc_class_has_generate_method(self):
        """_QEFFAutoModelForImageTextToTextSingleQPC must have generate method."""
        from QEfficient.transformers.models.modeling_auto import _QEFFAutoModelForImageTextToTextSingleQPC

        assert hasattr(_QEFFAutoModelForImageTextToTextSingleQPC, "generate")
        assert callable(_QEFFAutoModelForImageTextToTextSingleQPC.generate)

    def test_single_qpc_class_has_export_method(self):
        """_QEFFAutoModelForImageTextToTextSingleQPC must have export method."""
        from QEfficient.transformers.models.modeling_auto import _QEFFAutoModelForImageTextToTextSingleQPC

        assert hasattr(_QEFFAutoModelForImageTextToTextSingleQPC, "export")
        assert callable(_QEFFAutoModelForImageTextToTextSingleQPC.export)


# ---------------------------------------------------------------------------
# Tests: _QEffAutoModelForImageTextToTextDualQPC structure
# ---------------------------------------------------------------------------


class TestQEffAutoModelForImageTextToTextDualQPCStructure:
    """_QEffAutoModelForImageTextToTextDualQPC must have correct class-level structure."""

    def test_dual_qpc_class_importable(self):
        """_QEffAutoModelForImageTextToTextDualQPC must be importable."""
        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        assert _QEffAutoModelForImageTextToTextDualQPC is not None

    def test_dual_qpc_has_compile_method(self):
        """_QEffAutoModelForImageTextToTextDualQPC must have compile method."""
        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        assert hasattr(_QEffAutoModelForImageTextToTextDualQPC, "compile")
        assert callable(_QEffAutoModelForImageTextToTextDualQPC.compile)

    def test_dual_qpc_has_generate_method(self):
        """_QEffAutoModelForImageTextToTextDualQPC must have generate method."""
        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        assert hasattr(_QEffAutoModelForImageTextToTextDualQPC, "generate")
        assert callable(_QEffAutoModelForImageTextToTextDualQPC.generate)

    def test_dual_qpc_has_export_method(self):
        """_QEffAutoModelForImageTextToTextDualQPC must have export method."""
        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        assert hasattr(_QEffAutoModelForImageTextToTextDualQPC, "export")
        assert callable(_QEffAutoModelForImageTextToTextDualQPC.export)

    def test_dual_qpc_compile_signature_has_skip_lang_and_skip_vision(self):
        """_QEffAutoModelForImageTextToTextDualQPC.compile() must accept skip_lang and skip_vision."""
        import inspect

        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        sig = inspect.signature(_QEffAutoModelForImageTextToTextDualQPC.compile)
        assert "skip_lang" in sig.parameters
        assert "skip_vision" in sig.parameters

    def test_dual_qpc_export_initializes_weight_free_from_constructor(self, monkeypatch):
        """Dual-QPC export must have the outer weight-free flag initialized by __init__."""
        from QEfficient.transformers.models import modeling_auto

        calls = []

        class ExportOnlyVision:
            onnx_path = None

            def __init__(self, model, **kwargs):
                self.model = model

            def export(self, inputs, output_names, dynamic_axes, **kwargs):
                calls.append(kwargs)

        class ExportOnlyLang:
            onnx_path = None

            def __init__(self, model, **kwargs):
                self.model = SimpleNamespace(qaic_config=None)

        monkeypatch.setattr(modeling_auto, "QEffVisionEncoderForTextImageToTextModel", ExportOnlyVision)
        monkeypatch.setattr(modeling_auto, "QEffCausalLMForTextImageToTextModel", ExportOnlyLang)
        monkeypatch.setattr(
            modeling_auto.SamplerTransform, "apply", lambda model, qaic_config, **kwargs: (model, False)
        )

        qeff_model = modeling_auto._QEffAutoModelForImageTextToTextDualQPC(_ExportOnlyVLM(), weight_free=True)
        qeff_model.export(skip_lang=True)

        assert calls == [
            {"export_dir": None, "offload_pt_weights": False, "use_onnx_subfunctions": False, "dynamo": True}
        ]

    def test_dual_qpc_compile_ignores_public_mdp_ts_num_devices(self, caplog):
        """Dual-QPC compile ignores public mdp_ts_num_devices before internal _compile calls."""
        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        calls = []
        qeff_model = object.__new__(_QEffAutoModelForImageTextToTextDualQPC)
        qeff_model.model = _CompileOnlyVLM()
        qeff_model.dflash_tlm = False
        qeff_model.vision_model = _CompileOnlyModule("vision", calls)
        qeff_model.lang_model = _CompileOnlyModule("lang", calls)
        qeff_model.continuous_batching = False
        qeff_model.ccl_enabled = False
        qeff_model.comp_ctx_lengths_prefill = None
        qeff_model.comp_ctx_lengths_decode = None
        qeff_model.transform = lambda **kwargs: None

        caplog.set_level(logging.WARNING, logger="QEfficient")

        qeff_model.compile(
            vision_onnx_path="vision.onnx",
            lang_onnx_path="lang.onnx",
            num_devices=4,
            mdp_num_partitions=2,
            mdp_ts_num_devices=99,
        )

        assert len(calls) == 2
        assert all(call["mdp_ts_num_devices"] == 4 for call in calls)
        assert all(call["mdp_num_partitions"] == 2 for call in calls)
        assert "`mdp_ts_num_devices` passed to compile() is ignored" in caplog.text


@pytest.mark.parametrize(
    "lang_devices,lang_cores,vision_devices,vision_cores",
    [(4, 8, 4, 4), (2, 16, 1, 16), (8, 8, 4, 8), (4, 8, None, None), (4, 8, None, 4), (4, 8, 2, None)],
)
@pytest.mark.parametrize("skip_lang,skip_vision", [(False, False), (True, False), (False, True)])
def test_dual_qpc_independent_vision_resources(
    dual_qpc_compile_model, lang_devices, lang_cores, vision_devices, vision_cores, skip_lang, skip_vision
):
    model, calls = dual_qpc_compile_model
    qpc_paths = model.compile(
        vision_onnx_path="vision.onnx",
        lang_onnx_path="lang.onnx",
        num_devices=lang_devices,
        num_cores=lang_cores,
        vision_num_devices=vision_devices,
        vision_num_cores=vision_cores,
        skip_lang=skip_lang,
        skip_vision=skip_vision,
    )
    expected_vision_devices = lang_devices if vision_devices is None else vision_devices
    expected_vision_cores = lang_cores if vision_cores is None else vision_cores
    assert len(calls) == 2 - skip_lang - skip_vision
    assert ("vision_qpc_path" in qpc_paths) is not skip_vision
    assert ("lang_qpc_path" in qpc_paths) is not skip_lang
    for call in calls:
        is_vision = call["onnx_path"] == "vision.onnx"
        assert call["mdp_ts_num_devices"] == (expected_vision_devices if is_vision else lang_devices)
        assert call["aic_num_cores"] == (expected_vision_cores if is_vision else lang_cores)
        assert "vision_num_devices" not in call
        assert "vision_num_cores" not in call
    vision_transform = model.vision_model.transform_calls[0]
    lang_transform = model.lang_model.transform_calls[0]
    assert vision_transform["num_devices"] == expected_vision_devices
    assert vision_transform["aic_num_cores"] == expected_vision_cores
    assert lang_transform["num_devices"] == lang_devices
    assert lang_transform["aic_num_cores"] == lang_cores
    for transform in (vision_transform, lang_transform):
        assert "vision_num_devices" not in transform
        assert "vision_num_cores" not in transform


def test_qwen2_5_vl_disagg_compiles_three_qpcs(dual_qpc_compile_model):
    model, calls = dual_qpc_compile_model
    model.model.config.model_type = "qwen2_5_vl"
    common_kwargs = {
        "batch_size": 1,
        "ctx_len": 64,
        "vision_onnx_path": "vision.onnx",
        "lang_onnx_path": "lang.onnx",
        "use_onnx_subfunctions": True,
    }

    vision_qpc = model.compile(**common_kwargs, prefill_seq_len=8, skip_lang=True)
    decode_qpc = model.compile(**common_kwargs, prefill_seq_len=1, skip_vision=True)
    prefill_qpc = model.compile(
        **common_kwargs,
        prefill_seq_len=8,
        prefill_only=True,
        enable_chunking=True,
        skip_vision=True,
    )

    assert set(vision_qpc) == {"vision_qpc_path"}
    assert set(prefill_qpc) == {"lang_prefill_qpc_path"}
    assert set(decode_qpc) == {"lang_decode_qpc_path"}
    assert len(calls) == 3
    assert all(call["use_onnx_subfunctions"] for call in calls)


@pytest.mark.parametrize("name", ["vision_num_devices", "vision_num_cores"])
@pytest.mark.parametrize("value", [0, -1, True, "4", 4.0])
def test_dual_qpc_rejects_invalid_vision_resources(dual_qpc_compile_model, name, value):
    model, calls = dual_qpc_compile_model
    with pytest.raises(ValueError, match=name):
        model.compile(**{name: value})
    assert calls == []
    assert model.vision_model.transform_calls == []
    assert model.lang_model.transform_calls == []


def test_dual_qpc_rejects_excess_vision_cores(dual_qpc_compile_model):
    model, calls = dual_qpc_compile_model
    with pytest.raises(ValueError, match="vision_num_cores"):
        model.compile(vision_num_cores=17)
    assert calls == []


@pytest.mark.parametrize("skip_lang", [False, True])
def test_dual_qpc_layerwise_forwards_vision_resources(dual_qpc_compile_model, monkeypatch, skip_lang):
    model, calls = dual_qpc_compile_model
    forwarded = []
    expected_paths = {"vision_qpc_path": "vision.qpc"}

    def compile_layerwise(**kwargs):
        forwarded.append(kwargs)
        return expected_paths

    vision_wrapper = SimpleNamespace(
        compile=compile_layerwise,
        vision_model=SimpleNamespace(onnx_path="vision.onnx", qpc_path="vision.qpc", compile_artifacts_path=None),
    )
    monkeypatch.setattr(model, "_run_layerwise_compile", compile_layerwise)
    monkeypatch.setattr(model, "_build_layerwise_vision_wrapper", lambda: vision_wrapper)
    assert (
        model.compile(
            layerwise=True, skip_lang=skip_lang, num_devices=4, num_cores=8, vision_num_devices=4, vision_num_cores=4
        )
        == expected_paths
    )
    assert forwarded[0]["num_devices"] == 4
    assert forwarded[0]["num_cores"] == 8
    assert forwarded[0]["vision_num_devices"] == 4
    assert forwarded[0]["vision_num_cores"] == 4
    assert calls == []


class TestDualQPCPagedAttentionQaicConfigRegression:
    """Regression tests for the qaic_config attribute-identity mismatch (DualQPC + VLM paged attention).

    Bug: get_dummy_inputs()/get_specializations()/get_onnx_dynamic_axes() read qaic_config off a
    different object (self.model) than __init__ wrote it to (self.lang_model.model), so a paged
    blocking_mode/num_kv_blocks set at construction time could silently never be seen by the
    dummy-input-shaping code, and the real ctx_len never reached get_dummy_inputs()'s KV-cache
    sizing. These tests exercise the real methods directly (no QAIC hardware, no checkpoint
    download) with small, reproducible configs.
    """

    @pytest.mark.parametrize(
        "modeling_module, class_name",
        [
            (
                "QEfficient.transformers.models.qwen2_5_vl.modeling_qwen2_5_vl",
                "QEffQwen_2_5_vl_ForConditionalGeneration",
            ),
            ("QEfficient.transformers.models.qwen3_vl.modeling_qwen3_vl", "QEffQwen3VLForConditionalGeneration"),
            (
                "QEfficient.transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe",
                "QEffQwen3VLMoeForConditionalGeneration",
            ),
        ],
    )
    def test_get_dummy_inputs_paged_branch_uses_real_ctx_len_and_self_qaic_config(self, modeling_module, class_name):
        """get_dummy_inputs()'s paged branch must read qaic_config off self (not self.model) and
        size the KV-cache block dimension from the real ctx_len passed in via kwargs, with
        prefill_seq_len forced equal to kv_block_size (no partial-block decoupling)."""
        import importlib

        module = importlib.import_module(modeling_module)
        cls = getattr(module, class_name)

        text_config = SimpleNamespace(
            hidden_size=8,
            num_hidden_layers=1,
            num_key_value_heads=2,
            num_attention_heads=2,
            head_dim=4,
        )
        vision_config = SimpleNamespace(out_hidden_size=8, deepstack_visual_indexes=[0])
        model_config = SimpleNamespace(
            text_config=text_config,
            vision_config=vision_config,
            dtype=torch.float32,
            torch_dtype=torch.float32,
        )

        instance = object.__new__(cls)
        instance.model = SimpleNamespace(config=model_config)
        instance.config = model_config
        # Regression-critical: qaic_config must live on self, not self.model, after the fix.
        instance.qaic_config = {"blocking_mode": "kv_paged", "num_kv_blocks": 2}

        num_kv_blocks = 2
        ctx_len = 32
        expected_kv_block_size = -(-ctx_len // num_kv_blocks)  # 16

        inputs = instance.get_dummy_inputs(kv_offload=True, prefill_seq_len=4, ctx_len=ctx_len)
        lang_inputs = inputs["lang"]

        assert lang_inputs["input_ids"].shape[-1] == expected_kv_block_size
        assert lang_inputs["block_table"].shape == (1, num_kv_blocks)
        assert lang_inputs["slot_id"].shape == (1,)
        for kv_pair in lang_inputs["past_key_values"]:
            for tensor in kv_pair:
                assert tensor.shape[2] == expected_kv_block_size


class TestQEffAutoModelForImageTextToTextSingleQPCCompile:
    def test_single_qpc_compile_ignores_public_mdp_ts_num_devices(self, caplog):
        """Single-QPC compile ignores public mdp_ts_num_devices before internal _compile call."""
        from QEfficient.transformers.models.modeling_auto import _QEFFAutoModelForImageTextToTextSingleQPC

        calls = []
        qeff_model = object.__new__(_QEFFAutoModelForImageTextToTextSingleQPC)
        qeff_model.model = _CompileOnlyVLM()
        qeff_model.ccl_enabled = False
        qeff_model.comp_ctx_lengths_prefill = None
        qeff_model.comp_ctx_lengths_decode = None
        qeff_model.qpc_path = None

        def fake_compile(**kwargs):
            calls.append(kwargs)
            qeff_model.qpc_path = "single.qpc"
            return qeff_model.qpc_path

        qeff_model._compile = fake_compile
        caplog.set_level(logging.WARNING, logger="QEfficient")

        qeff_model.compile(
            onnx_path="single.onnx",
            num_devices=4,
            mdp_num_partitions=2,
            mdp_ts_num_devices=99,
        )

        assert len(calls) == 1
        assert calls[0]["mdp_ts_num_devices"] == 4
        assert calls[0]["mdp_num_partitions"] == 2
        assert "`mdp_ts_num_devices` passed to compile() is ignored" in caplog.text


# ---------------------------------------------------------------------------
# Tests: VLM auto-class mapping
# ---------------------------------------------------------------------------


class TestVLMAutoClassMapping:
    """VLM models must be correctly mapped in MODEL_CLASS_MAPPING."""

    def test_qeff_auto_model_for_image_text_to_text_in_model_class_mapping_values(self):
        """QEFFAutoModelForImageTextToText must be in MODEL_CLASS_MAPPING values."""
        from QEfficient.transformers.modeling_utils import MODEL_CLASS_MAPPING

        assert "QEFFAutoModelForImageTextToText" in MODEL_CLASS_MAPPING.values()

    def test_llava_config_maps_to_vlm_class(self):
        """LlavaConfig must map to a VLM class (QEFFAutoModelForImageTextToText or similar)."""
        from QEfficient.transformers.modeling_utils import MODEL_CLASS_MAPPING

        if "LlavaConfig" in MODEL_CLASS_MAPPING:
            mapped_class = MODEL_CLASS_MAPPING["LlavaConfig"]
            assert "ImageTextToText" in mapped_class or "CausalLM" in mapped_class

    def test_model_class_mapping_contains_vlm_configs(self):
        """MODEL_CLASS_MAPPING must contain at least one VLM config."""
        from QEfficient.transformers.modeling_utils import MODEL_CLASS_MAPPING

        vlm_configs = ["LlavaConfig", "Llava15Config", "LlavaNextConfig"]
        has_vlm = any(config in MODEL_CLASS_MAPPING for config in vlm_configs)
        assert has_vlm, f"MODEL_CLASS_MAPPING must contain at least one VLM config from {vlm_configs}"


# ---------------------------------------------------------------------------
# Tests: VLM-specific transforms
# ---------------------------------------------------------------------------


class TestVLMTransforms:
    """VLM models must have VLM-specific transforms."""

    def test_vlm_kv_offload_transform_in_pytorch_transforms(self):
        """VlmKVOffloadTransform must be importable."""
        from QEfficient.transformers.models.pytorch_transforms import VlmKVOffloadTransform

        assert VlmKVOffloadTransform is not None

    def test_vlm_no_kv_offload_transform_in_pytorch_transforms(self):
        """VlmNoKVOffloadTransform must be importable."""
        from QEfficient.transformers.models.pytorch_transforms import VlmNoKVOffloadTransform

        assert VlmNoKVOffloadTransform is not None

    def test_vlm_kv_offload_transform_has_module_mapping(self):
        """VlmKVOffloadTransform must have _module_mapping."""
        from QEfficient.transformers.models.pytorch_transforms import VlmKVOffloadTransform

        assert hasattr(VlmKVOffloadTransform, "_module_mapping")

    def test_vlm_no_kv_offload_transform_has_module_mapping(self):
        """VlmNoKVOffloadTransform must have _module_mapping."""
        from QEfficient.transformers.models.pytorch_transforms import VlmNoKVOffloadTransform

        assert hasattr(VlmNoKVOffloadTransform, "_module_mapping")


# ---------------------------------------------------------------------------
# Tests: VLM generation module
# ---------------------------------------------------------------------------


class TestVLMGenerationModule:
    """VLM generation module must be importable and have correct structure."""

    def test_vlm_generation_module_importable(self):
        """QEfficient.generation.vlm_generation must be importable."""
        import QEfficient.generation.vlm_generation

        assert QEfficient.generation.vlm_generation is not None

    def test_vision_language_generation_importable(self):
        """VisionLanguageGeneration must be importable."""
        from QEfficient.generation.vlm_generation import VisionLanguageGeneration

        assert VisionLanguageGeneration is not None

    def test_vision_language_generation_has_generate_method(self):
        """VisionLanguageGeneration must have generate method."""
        from QEfficient.generation.vlm_generation import VisionLanguageGeneration

        assert hasattr(VisionLanguageGeneration, "generate")
        assert callable(VisionLanguageGeneration.generate)

    def test_vision_language_generation_has_run_prefill_method(self):
        """VisionLanguageGeneration must have run_prefill method."""
        from QEfficient.generation.vlm_generation import VisionLanguageGeneration

        assert hasattr(VisionLanguageGeneration, "run_prefill")
        assert callable(VisionLanguageGeneration.run_prefill)


# ---------------------------------------------------------------------------
# Tests: VisionHandler
# ---------------------------------------------------------------------------


class TestVisionHandler:
    """VisionHandler must be importable and have correct structure."""

    def test_vision_handler_importable(self):
        """VisionHandler must be importable."""
        from QEfficient.generation.embedding_handler import VisionHandler

        assert VisionHandler is not None

    def test_vision_handler_has_is_available_method(self):
        """VisionHandler must have is_available method."""
        from QEfficient.generation.embedding_handler import VisionHandler

        assert hasattr(VisionHandler, "is_available")
        assert callable(VisionHandler.is_available)

    def test_vision_handler_has_run_vision_inference_method(self):
        """VisionHandler must have run_vision_inference method."""
        from QEfficient.generation.embedding_handler import VisionHandler

        assert hasattr(VisionHandler, "run_vision_inference")
        assert callable(VisionHandler.run_vision_inference)

    def test_vision_handler_has_prepare_vlm_inputs_method(self):
        """VisionHandler must have prepare_vlm_inputs method."""
        from QEfficient.generation.embedding_handler import VisionHandler

        assert hasattr(VisionHandler, "prepare_vlm_inputs")
        assert callable(VisionHandler.prepare_vlm_inputs)

    def test_vision_handler_has_setup_vision_buffers_method(self):
        """VisionHandler must have setup_vision_buffers method."""
        from QEfficient.generation.embedding_handler import VisionHandler

        assert hasattr(VisionHandler, "setup_vision_buffers")
        assert callable(VisionHandler.setup_vision_buffers)


# ---------------------------------------------------------------------------
# Tests: MultimodalUtilityMixin
# ---------------------------------------------------------------------------


class TestMultimodalUtilityMixin:
    """MultimodalUtilityMixin must be importable and have correct structure."""

    def test_multimodal_utility_mixin_importable(self):
        """MultimodalUtilityMixin must be importable."""
        from QEfficient.transformers.models.modeling_auto import MultimodalUtilityMixin

        assert MultimodalUtilityMixin is not None

    def test_multimodal_utility_mixin_has_auto_correct_inputs_method(self):
        """MultimodalUtilityMixin must have auto_correct_inputs method."""
        from QEfficient.transformers.models.modeling_auto import MultimodalUtilityMixin

        assert hasattr(MultimodalUtilityMixin, "auto_correct_inputs")
        assert callable(MultimodalUtilityMixin.auto_correct_inputs)

    def test_multimodal_utility_mixin_cannot_be_instantiated_directly(self):
        """MultimodalUtilityMixin must not be instantiable directly (abstract)."""
        from QEfficient.transformers.models.modeling_auto import MultimodalUtilityMixin

        with pytest.raises(TypeError, match="only children"):
            MultimodalUtilityMixin()


class _DummyGemma3LMOutput:
    def __init__(self, hidden_states, past_key_values):
        self.hidden_states = hidden_states
        self.past_key_values = past_key_values

    def __getitem__(self, idx):
        if idx == 0:
            return self.hidden_states
        raise IndexError(idx)


class _DummyGemma3LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_inputs_embeds = None

    def forward(
        self,
        inputs_embeds,
        position_ids,
        past_key_values,
        comp_ctx_lengths=None,
        batch_index=None,
        use_cache=True,
    ):
        self.last_inputs_embeds = inputs_embeds
        return _DummyGemma3LMOutput(inputs_embeds, past_key_values)


class _DummyGemma3Model(nn.Module):
    def __init__(self, vocab_size=256, hidden_size=8, image_token_index=99):
        super().__init__()
        self.config = type("Cfg", (), {"image_token_index": image_token_index})()
        self.language_model = _DummyGemma3LanguageModel()
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.embed = nn.Embedding(vocab_size, hidden_size)

    def get_input_embeddings(self):
        return self.embed


def test_qeff_gemma3_decoder_wrapper_casts_vision_embeds_to_text_embed_dtype():
    from QEfficient.transformers.models.gemma3.modeling_gemma3 import QEffGemma3DecoderWrapper

    model = _DummyGemma3Model()
    wrapper = QEffGemma3DecoderWrapper(model)

    with torch.no_grad():
        model.embed.weight.zero_()

    input_ids = torch.tensor([[1, model.config.image_token_index, 2]], dtype=torch.long)
    position_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
    image_idx = torch.zeros((1, 1), dtype=torch.int64)
    vision_embeds = torch.full((1, 1, model.embed.embedding_dim), 1.5, dtype=torch.float16)

    logits, _, next_image_idx, _ = wrapper(
        input_ids=input_ids,
        vision_embeds=vision_embeds,
        position_ids=position_ids,
        image_idx=image_idx,
        past_key_values=(),
    )

    merged_embeds = model.language_model.last_inputs_embeds
    assert merged_embeds is not None
    assert merged_embeds.dtype == torch.float32
    assert torch.allclose(
        merged_embeds[0, 1], torch.full((model.embed.embedding_dim,), 1.5, dtype=torch.float32), atol=0, rtol=0
    )
    assert next_image_idx.item() == 1
    assert logits.dtype == torch.float32


def test_qwen2_5_vl_decoder_skips_vision_gather_for_single_token_decode():
    from QEfficient.transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        QEffQwen_2_5_vl_DecoderWrapper,
    )

    class _QwenCore(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = nn.Identity()

        def forward(self, inputs_embeds, past_key_values, **kwargs):
            return type("ModelOutput", (), {"last_hidden_state": inputs_embeds, "past_key_values": past_key_values})()

    model = SimpleNamespace(
        model=_QwenCore(),
        config=SimpleNamespace(image_token_id=99),
        get_input_embeddings=lambda: nn.Embedding(100, 4),
        lm_head=nn.Linear(4, 8),
    )
    decoder = QEffQwen_2_5_vl_DecoderWrapper(model)

    logits, returned_vision_embeds, image_idx, _ = decoder(
        input_ids=torch.tensor([[5]]),
        vision_embeds=torch.empty((1, 0, 4)),
        position_ids=torch.zeros((4, 1, 1), dtype=torch.int64),
        image_idx=torch.zeros((1, 1), dtype=torch.int64),
        past_key_values=[],
    )

    assert logits.shape == (1, 1, 8)
    assert returned_vision_embeds.shape == (1, 0, 4)
    assert image_idx.item() == 0
