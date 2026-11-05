# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""
CPU-only tests for QEfficient.generation module.

Tests verify:
  - Module importability and dataclass construction
  - Pure utility functions (calculate_latency, fix_prompts, etc.)
  - File I/O (get_compilation_dims, read_prompts_txt_file)
  - VisionHandler initialization and config-based methods
  - QEffTextGenerationBase: prefill, decode, chunking, continuous batching,
    prepare_decode_inputs, initialize_decode_inputs, update_decode_input,
    generate_decode_stream via a fully mocked QAICInferenceSession

All tests run on CPU only. QAICInferenceSession is mocked so no QAIC hardware
is required.
"""

import json
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from transformers import AutoTokenizer

from QEfficient.generation.cloud_infer import is_retained_state_name
from QEfficient.generation.text_generation_inference import (
    CloudAI100ExecInfo,
    CloudAI100ExecInfoNew,
    PerfMetrics,
    calculate_latency,
    fix_prompt_to_lora_id_mapping,
    fix_prompts,
    get_compilation_dims,
    get_input_prompts,
    read_prompts_txt_file,
)
from QEfficient.utils import constants

# ---------------------------------------------------------------------------
# Shared mock helpers
# ---------------------------------------------------------------------------

VOCAB_SIZE = 50257  # gpt2 tokenizer eos_token_id=50256
CTX_LEN = 32
PREFILL_LEN = 8
BATCH_SIZE = 1


def _make_mock_session(
    batch_size=BATCH_SIZE,
    prefill_seq_len=PREFILL_LEN,
    ctx_len=CTX_LEN,
    vocab_size=VOCAB_SIZE,
    full_batch_size=None,
    include_sampler=False,
    force_seq_len=None,
    position_ids_shape=None,
):
    """
    Build a MagicMock that mimics QAICInferenceSession well enough for
    QEffTextGenerationBase to initialise and run on CPU.
    """
    session = MagicMock()

    # --- binding helpers ---
    def _binding(name, dims, direction="input"):
        b = MagicMock()
        b.name = name
        b.dims = dims
        b.dir = "input" if direction == "input" else "output"
        b.size = int(np.prod(dims)) * 4  # 4 bytes per float32
        b.type = 1  # FLOAT_TYPE
        return b

    # Build bindings list
    bindings = [
        _binding("input_ids", [batch_size, prefill_seq_len], "input"),
        _binding("position_ids", position_ids_shape or [batch_size, prefill_seq_len], "input"),
        _binding("logits", [batch_size, prefill_seq_len, vocab_size], "output"),
    ]
    if full_batch_size is not None:
        bindings.append(_binding("batch_index", [full_batch_size, 1], "input"))

    session.bindings = bindings
    session.binding_index_map = {b.name: i for i, b in enumerate(bindings)}
    session.allowed_shapes = []  # use bindings dims directly
    session.aic_to_np_dtype_mapping = {1: np.dtype(np.float32), 10: np.dtype(np.float16)}
    session.input_names = [b.name for b in bindings if b.dir == "input"]
    session.output_names = [b.name for b in bindings if b.dir == "output"]
    session.is_active = True
    session.binding_is_bfloat16.return_value = False

    # run() returns logits with argmax-able values
    def _run(inputs):
        bs = inputs.get("input_ids", np.zeros((batch_size, 1))).shape[0]
        seq = (
            force_seq_len if force_seq_len is not None else inputs.get("input_ids", np.zeros((batch_size, 1))).shape[1]
        )
        logits = np.zeros((bs, seq, vocab_size), dtype=np.float32)
        logits[:, :, 42] = 1.0  # always predict token 42
        return {"logits": logits}

    session.run.side_effect = _run
    session.skip_buffers = MagicMock()
    session.set_buffers = MagicMock()
    session.activate = MagicMock()
    session.deactivate = MagicMock()
    return session


def _make_tokenizer():
    """Return a tiny GPT2 tokenizer (downloads once, cached)."""
    try:
        tok = AutoTokenizer.from_pretrained("gpt2")
        tok.pad_token = tok.eos_token
        return tok
    except Exception:
        pytest.skip("Cannot load gpt2 tokenizer (network unavailable)")


def _make_base_instance(
    batch_size=BATCH_SIZE,
    ctx_len=CTX_LEN,
    full_batch_size=None,
    position_ids_shape=None,
):
    """
    Construct a QEffTextGenerationBase with a mocked session.
    Patches QAICInferenceSession so no hardware is needed.
    """
    from QEfficient.generation.text_generation_inference import QEffTextGenerationBase

    tok = _make_tokenizer()
    mock_session = _make_mock_session(
        batch_size=batch_size,
        ctx_len=ctx_len,
        full_batch_size=full_batch_size,
        position_ids_shape=position_ids_shape,
    )

    with patch(
        "QEfficient.generation.text_generation_inference.QAICInferenceSession",
        return_value=mock_session,
    ):
        obj = QEffTextGenerationBase(
            tokenizer=tok,
            qpc_path="/fake/path/model.qpc",
            ctx_len=ctx_len,
            full_batch_size=full_batch_size,
        )
    return obj, tok, mock_session


# ---------------------------------------------------------------------------
# Tests: Module importability
# ---------------------------------------------------------------------------


class TestGenerationModuleImportability:
    """All generation modules must be importable on CPU."""

    def test_cloud_infer_importable(self):
        import QEfficient.generation.cloud_infer

        assert QEfficient.generation.cloud_infer is not None

    def test_embedding_handler_importable(self):
        import QEfficient.generation.embedding_handler

        assert QEfficient.generation.embedding_handler is not None

    def test_text_generation_inference_importable(self):
        import QEfficient.generation.text_generation_inference

        assert QEfficient.generation.text_generation_inference is not None

    def test_retained_state_name_accepts_subfunction_prefix(self):
        from QEfficient.generation.cloud_infer import is_retained_state_name

        assert is_retained_state_name("repeated_subgraph0/past_key.0_InternalRetainedState")
        assert is_retained_state_name("custom_cache_RetainedState")

    def test_vlm_generation_importable(self):
        import QEfficient.generation.vlm_generation

        assert QEfficient.generation.vlm_generation is not None

    def test_vision_handler_importable(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        assert VisionHandler is not None

    def test_text_generation_class_importable(self):
        from QEfficient.generation.text_generation_inference import TextGeneration

        assert TextGeneration is not None

    def test_qeff_text_generation_base_importable(self):
        from QEfficient.generation.text_generation_inference import QEffTextGenerationBase

        assert QEffTextGenerationBase is not None

    def test_vision_language_generation_importable(self):
        from QEfficient.generation.vlm_generation import VisionLanguageGeneration

        assert VisionLanguageGeneration is not None


@pytest.mark.parametrize(
    "name",
    ["indexer_key.0", "indexer_key.0_RetainedState", "index_key.0", "index_key.0_RetainedState"],
)
def test_indexer_cache_is_retained_state(name):
    assert is_retained_state_name(name)


# ---------------------------------------------------------------------------
# Tests: PerfMetrics dataclass
# ---------------------------------------------------------------------------


class TestPerfMetricsDataclass:
    def test_construction_and_field_access(self):
        m = PerfMetrics(prefill_time=1.5, decode_perf=50.0, total_perf=45.0, total_time=10.0)
        assert m.prefill_time == 1.5
        assert m.decode_perf == 50.0
        assert m.total_perf == 45.0
        assert m.total_time == 10.0

    def test_repr_contains_values(self):
        m = PerfMetrics(1.5, 50.0, 45.0, 10.0)
        r = repr(m)
        assert "1.5" in r or "1.50" in r

    def test_zero_values_allowed(self):
        m = PerfMetrics(0.0, 0.0, 0.0, 0.0)
        assert m.prefill_time == 0.0


# ---------------------------------------------------------------------------
# Tests: CloudAI100ExecInfo dataclass
# ---------------------------------------------------------------------------


class TestCloudAI100ExecInfoDataclass:
    def test_construction_and_repr(self):
        m = PerfMetrics(1.5, 50.0, 45.0, 10.0)
        info = CloudAI100ExecInfo(
            batch_size=1,
            generated_texts=["Hello"],
            generated_ids=[np.array([1, 2, 3])],
            perf_metrics=m,
        )
        assert info.batch_size == 1
        r = repr(info)
        assert "Prefill" in r or "prefill" in r

    def test_nested_list_generated_texts(self):
        m = PerfMetrics(1.5, 50.0, 45.0, 10.0)
        info = CloudAI100ExecInfo(
            batch_size=2,
            generated_texts=[["A", "B"], ["C", "D"]],
            generated_ids=[np.array([1]), np.array([2])],
            perf_metrics=m,
        )
        assert len(info.generated_texts) == 2

    def test_cloud_ai100_exec_info_new(self):
        m = PerfMetrics(1.5, 50.0, 45.0, 10.0)
        info = CloudAI100ExecInfoNew(
            batch_size=1,
            generated_ids=[np.array([1, 2, 3])],
            perf_metrics=m,
        )
        assert info.batch_size == 1
        assert "Prefill" in repr(info) or "prefill" in repr(info)


# ---------------------------------------------------------------------------
# Tests: calculate_latency
# ---------------------------------------------------------------------------


class TestCalculateLatency:
    def test_normal_case(self):
        pf, dp, tp, tt = calculate_latency(100, 5.0, 1.0, 11.0, 0.0)
        assert pf == pytest.approx(4.0)
        assert dp == pytest.approx(100 / 6.0)
        assert tp == pytest.approx(100 / 10.0)
        assert tt == pytest.approx(10.0)

    def test_with_decode_pause_time(self):
        pf, dp, tp, tt = calculate_latency(100, 5.0, 1.0, 11.0, 1.0)
        assert pf == pytest.approx(5.0)
        assert dp == pytest.approx(100 / 5.0)

    def test_zero_tokens(self):
        pf, dp, tp, tt = calculate_latency(0, 5.0, 1.0, 11.0, 0.0)
        assert dp == 0.0
        assert tp == 0.0

    def test_returns_floats(self):
        result = calculate_latency(100, 5.0, 1.0, 11.0, 0.0)
        assert all(isinstance(v, float) for v in result)


# ---------------------------------------------------------------------------
# Tests: get_input_prompts
# ---------------------------------------------------------------------------


class TestGetInputPrompts:
    def test_both_none_raises(self):
        with pytest.raises(ValueError):
            get_input_prompts(None, None)

    def test_string_to_list(self):
        r = get_input_prompts("Hello", None)
        assert r == ["Hello"]

    def test_list_unchanged(self):
        r = get_input_prompts(["A", "B"], None)
        assert r == ["A", "B"]

    def test_txt_file_priority(self, tmp_path):
        f = tmp_path / "p.txt"
        f.write_text("L1\nL2\n")
        r = get_input_prompts("ignored", str(f))
        assert r == ["L1", "L2"]


# ---------------------------------------------------------------------------
# Tests: fix_prompts
# ---------------------------------------------------------------------------


class TestFixPrompts:
    def test_fewer_prompts_repeated(self):
        r = fix_prompts(["A", "B"], 5)
        assert len(r) == 5
        assert r == ["A", "B", "A", "B", "A"]

    def test_exact_batch_unchanged(self):
        r = fix_prompts(["A", "B", "C"], 3)
        assert r == ["A", "B", "C"]

    def test_incomplete_batch_dropped(self):
        r = fix_prompts(["A", "B", "C", "D", "E"], 2)
        assert len(r) == 4

    def test_full_batch_size_used(self):
        r = fix_prompts(["A", "B"], 3, full_batch_size=8)
        assert len(r) == 8

    def test_single_prompt_repeated(self):
        r = fix_prompts(["X"], 4)
        assert r == ["X", "X", "X", "X"]


# ---------------------------------------------------------------------------
# Tests: fix_prompt_to_lora_id_mapping
# ---------------------------------------------------------------------------


class TestFixPromptToLoraIdMapping:
    def test_fewer_repeated(self):
        r = fix_prompt_to_lora_id_mapping([0, 1], 5)
        assert len(r) == 5

    def test_exact_unchanged(self):
        r = fix_prompt_to_lora_id_mapping([0, 1, 2], 3)
        assert r == [0, 1, 2]

    def test_full_batch_size(self):
        r = fix_prompt_to_lora_id_mapping([0, 1], 3, full_batch_size=8)
        assert len(r) == 8


# ---------------------------------------------------------------------------
# Tests: read_prompts_txt_file
# ---------------------------------------------------------------------------


class TestReadPromptsTxtFile:
    def test_reads_lines(self, tmp_path):
        f = tmp_path / "p.txt"
        f.write_text("A\nB\nC\n")
        assert read_prompts_txt_file(str(f)) == ["A", "B", "C"]

    def test_strips_whitespace(self, tmp_path):
        f = tmp_path / "p.txt"
        f.write_text("  A  \n  B  \n")
        assert read_prompts_txt_file(str(f)) == ["A", "B"]

    def test_empty_file(self, tmp_path):
        f = tmp_path / "p.txt"
        f.write_text("")
        assert read_prompts_txt_file(str(f)) == []

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            read_prompts_txt_file("/no/such/file.txt")


# ---------------------------------------------------------------------------
# Tests: get_compilation_dims
# ---------------------------------------------------------------------------


class TestGetCompilationDims:
    def _write_spec(self, tmp_path, spec):
        qpc_dir = tmp_path / "qpc"
        qpc_dir.mkdir()
        (qpc_dir / "specializations.json").write_text(json.dumps(spec))
        return str(qpc_dir / "model.qpc")

    def test_basic(self, tmp_path):
        path = self._write_spec(tmp_path, {"specializations": [{"batch_size": "4", "ctx_len": "128"}]})
        bs, cl, fbs, num_kv_blocks = get_compilation_dims(path)
        assert bs == 4 and cl == 128 and fbs is None

    def test_with_full_batch_size(self, tmp_path):
        path = self._write_spec(
            tmp_path, {"specializations": [{"batch_size": "4", "ctx_len": "128", "full_batch_size": "16"}]}
        )
        bs, cl, fbs, num_kv_blocks = get_compilation_dims(path)
        assert fbs == 16

    def test_with_pagedAttention(self, tmp_path):
        path = self._write_spec(
            tmp_path,
            {"specializations": [{"batch_size": "4", "ctx_len": "128", "full_batch_size": "16", "num_kv_blocks": "8"}]},
        )
        bs, cl, fbs, num_kv_blocks = get_compilation_dims(path)
        assert num_kv_blocks == 8

    def test_missing_file_raises(self, tmp_path):
        qpc_dir = tmp_path / "qpc"
        qpc_dir.mkdir()
        with pytest.raises(FileNotFoundError):
            get_compilation_dims(str(qpc_dir / "model.qpc"))

    def test_returns_ints(self, tmp_path):
        path = self._write_spec(tmp_path, {"specializations": [{"batch_size": "2", "ctx_len": "64"}]})
        bs, cl, fbs, num_kv_blocks = get_compilation_dims(path)
        assert isinstance(bs, int) and isinstance(cl, int)

    def test_strict_three_value_unpack_raises(self, tmp_path):
        # get_compilation_dims always returns a 4-tuple. A caller written against
        # the old 3-value contract must use extended unpacking (see test below);
        # a strict 3-target unpack raises ValueError. Pinned here so a future
        # change to the return arity doesn't silently break either calling style.
        path = self._write_spec(tmp_path, {"specializations": [{"batch_size": "4", "ctx_len": "128"}]})
        with pytest.raises(ValueError):
            bs, cl, fbs = get_compilation_dims(path)

    def test_legacy_caller_with_extended_unpack_still_works(self, tmp_path):
        path = self._write_spec(tmp_path, {"specializations": [{"batch_size": "4", "ctx_len": "128"}]})
        bs, cl, fbs, *_ = get_compilation_dims(path)
        assert bs == 4 and cl == 128 and fbs is None


# ---------------------------------------------------------------------------
# Tests: QEffTextGenerationBase construction (mocked session)
# ---------------------------------------------------------------------------


class TestQEffTextGenerationBaseConstruction:
    """QEffTextGenerationBase must initialise correctly with a mocked session."""

    def test_construction_succeeds(self):
        obj, tok, _ = _make_base_instance()
        assert obj is not None

    def test_batch_size_fetched(self):
        obj, _, _ = _make_base_instance(batch_size=2)
        assert obj.batch_size == 2

    def test_prefill_seq_len_fetched(self):
        obj, _, _ = _make_base_instance()
        assert obj._prefill_seq_len == PREFILL_LEN

    def test_ctx_len_stored(self):
        obj, _, _ = _make_base_instance(ctx_len=64)
        assert obj._ctx_len == 64

    def test_tokenizer_stored(self):
        obj, tok, _ = _make_base_instance()
        assert obj.tokenizer is tok

    def test_full_batch_size_none_by_default(self):
        obj, _, _ = _make_base_instance()
        assert obj.full_batch_size is None

    def test_vocab_size_fetched(self):
        obj, _, _ = _make_base_instance()
        assert obj._vocab_size == VOCAB_SIZE

    def test_session_skip_buffers_called(self):
        obj, _, mock_session = _make_base_instance()
        mock_session.skip_buffers.assert_called()


# ---------------------------------------------------------------------------
# Tests: initialize_decode_inputs
# ---------------------------------------------------------------------------


class TestInitializeDecodeInputs:
    """initialize_decode_inputs must allocate correctly shaped numpy arrays."""

    def test_generated_ids_shape(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(num_prompts=2, execution_batch_size=1, max_gen_length=20)
        assert obj.generated_ids.shape == (2, 20)

    def test_decode_input_ids_shape(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(num_prompts=1, execution_batch_size=1, max_gen_length=10)
        assert obj.decode_input_ids.shape == (1, 1)

    def test_decode_pos_ids_shape(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(num_prompts=1, execution_batch_size=1, max_gen_length=10)
        assert obj.decode_pos_ids.shape == (1, 1)

    def test_generation_len_shape(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(num_prompts=1, execution_batch_size=1, max_gen_length=10)
        assert obj.generation_len.shape == (1, 1)

    def test_generated_ids_filled_with_pad_token(self):
        obj, tok, _ = _make_base_instance()
        obj.initialize_decode_inputs(num_prompts=1, execution_batch_size=1, max_gen_length=10)
        assert np.all(obj.generated_ids == tok.pad_token_id)

    def test_decode_input_ids_zero_initialized(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(num_prompts=1, execution_batch_size=1, max_gen_length=10)
        assert np.all(obj.decode_input_ids == 0)


# ---------------------------------------------------------------------------
# Tests: prepare_decode_inputs
# ---------------------------------------------------------------------------


class TestPrepareDecodeInputs:
    """prepare_decode_inputs must build correct decode input dict."""

    def test_returns_dict_with_input_ids(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, 10)
        decode_inputs = obj.prepare_decode_inputs()
        assert "input_ids" in decode_inputs

    def test_returns_dict_with_position_ids(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, 10)
        decode_inputs = obj.prepare_decode_inputs()
        assert "position_ids" in decode_inputs

    def test_input_ids_shape_is_batch_by_1(self):
        obj, _, _ = _make_base_instance(batch_size=2)
        obj.initialize_decode_inputs(2, 2, 10)
        decode_inputs = obj.prepare_decode_inputs()
        assert decode_inputs["input_ids"].shape == (2, 1)

    def test_position_ids_shape_is_batch_by_1(self):
        obj, _, _ = _make_base_instance(batch_size=2)
        obj.initialize_decode_inputs(2, 2, 10)
        decode_inputs = obj.prepare_decode_inputs()
        assert decode_inputs["position_ids"].shape == (2, 1)

    def test_qwen_style_position_ids_shape_includes_position_sections(self):
        obj, _, _ = _make_base_instance(batch_size=2, position_ids_shape=[4, 2, PREFILL_LEN])
        obj.initialize_decode_inputs(2, 2, 10)
        obj.decode_pos_ids[:] = PREFILL_LEN
        decode_inputs = obj.prepare_decode_inputs()
        assert decode_inputs["input_ids"].shape == (2, PREFILL_LEN)
        assert decode_inputs["position_ids"].shape == (4, 2, PREFILL_LEN)
        assert np.all(decode_inputs["position_ids"][..., 0] == PREFILL_LEN)
        assert np.all(decode_inputs["position_ids"][..., 1:] == -1)

    def test_no_batch_index_without_full_batch_size(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, 10)
        decode_inputs = obj.prepare_decode_inputs()
        assert "batch_index" not in decode_inputs


# ---------------------------------------------------------------------------
# Tests: update_decode_input
# ---------------------------------------------------------------------------


class TestUpdateDecodeInput:
    """update_decode_input must correctly update decode state arrays."""

    def _make_outputs(self, token_id=42):
        logits = np.zeros((1, 1, VOCAB_SIZE), dtype=np.float32)
        logits[0, 0, token_id] = 1.0
        return {"logits": logits}

    def test_decode_input_ids_updated(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, 10)
        outputs = self._make_outputs(token_id=42)
        position_ids = np.array([[PREFILL_LEN]])
        obj.update_decode_input(outputs, position_ids, generation_len=10)
        assert obj.decode_input_ids[0, 0] == 42

    def test_decode_pos_ids_updated(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, 10)
        outputs = self._make_outputs(token_id=42)
        position_ids = np.array([[PREFILL_LEN]])
        obj.update_decode_input(outputs, position_ids, generation_len=10)
        assert obj.decode_pos_ids[0, 0] == PREFILL_LEN

    def test_generated_ids_first_token_set(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, 10)
        outputs = self._make_outputs(token_id=99)
        position_ids = np.array([[PREFILL_LEN]])
        obj.update_decode_input(outputs, position_ids, generation_len=10)
        assert obj.generated_ids[0, 0] == 99

    def test_returns_next_token_id(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, 10)
        outputs = self._make_outputs(token_id=77)
        position_ids = np.array([[PREFILL_LEN]])
        next_token = obj.update_decode_input(outputs, position_ids, generation_len=10)
        assert next_token[0, 0] == 77


# ---------------------------------------------------------------------------
# Tests: run_prefill (mocked session, chunking logic)
# ---------------------------------------------------------------------------


class TestRunPrefill:
    """run_prefill must tokenize, chunk, and call session.run for each chunk."""

    def test_run_prefill_returns_outputs_position_ids_generation_len(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        outputs, position_ids, gen_len = obj.run_prefill(
            prompt=["Hello world"],
            generation_len=None,
        )
        assert outputs is not None
        assert position_ids is not None
        assert gen_len is not None

    def test_run_prefill_calls_session_run(self):
        obj, _, mock_session = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        obj.run_prefill(prompt=["Hello world"], generation_len=None)
        assert mock_session.run.called

    def test_run_prefill_records_invocation_context(self):
        obj, _, mock_session = _make_base_instance()
        contexts = []

        class InvocationContext:
            def __init__(self, **metadata):
                self.metadata = metadata

            def __enter__(self):
                contexts.append(self.metadata)

            def __exit__(self, exc_type, exc, tb):
                return False

        mock_session.invocation_context.side_effect = lambda **metadata: InvocationContext(**metadata)
        obj.initialize_decode_inputs(1, 1, CTX_LEN)

        obj.run_prefill(prompt=["Hello world"], generation_len=None)

        assert contexts[0]["phase"] == "prefill"
        assert contexts[0]["prefill_chunk"] == 0
        assert contexts[0]["logical_invocation"] == "prefill_chunk"
        assert contexts[0]["is_prefill"] is True
        assert contexts[0]["is_decode"] is False

    def test_run_prefill_generation_len_bounded_by_ctx_len(self):
        obj, _, _ = _make_base_instance(ctx_len=CTX_LEN)
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        _, _, gen_len = obj.run_prefill(prompt=["Hello world"], generation_len=None)
        assert gen_len <= CTX_LEN

    def test_run_prefill_generation_len_positive(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        _, _, gen_len = obj.run_prefill(prompt=["Hello world"], generation_len=None)
        assert gen_len > 0

    def test_run_prefill_chunking_multiple_chunks(self):
        """A long prompt that exceeds prefill_seq_len must be split into chunks."""
        obj, tok, mock_session = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        # Create a prompt that tokenizes to > PREFILL_LEN tokens
        long_prompt = " ".join(["hello"] * 20)
        obj.run_prefill(prompt=[long_prompt], generation_len=None)
        # session.run must be called at least once (possibly multiple times for chunks)
        assert mock_session.run.call_count >= 1

    def test_run_prefill_with_explicit_generation_len(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        _, _, gen_len = obj.run_prefill(prompt=["Hello"], generation_len=5)
        assert gen_len == 5

    def test_run_prefill_output_has_logits(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        outputs, _, _ = obj.run_prefill(prompt=["Hello world"], generation_len=None)
        assert "logits" in outputs

    def test_run_prefill_position_ids_shape(self):
        obj, _, _ = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        _, position_ids, _ = obj.run_prefill(prompt=["Hello world"], generation_len=None)
        assert position_ids.shape[0] == 1  # batch dim

    def test_run_prefill_expands_qwen_style_position_ids_for_session(self):
        obj, _, mock_session = _make_base_instance(position_ids_shape=[4, BATCH_SIZE, PREFILL_LEN])
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        obj.run_prefill(prompt=["Hello world"], generation_len=None)
        first_inputs = mock_session.run.call_args_list[0].args[0]
        assert first_inputs["position_ids"].shape == (4, BATCH_SIZE, PREFILL_LEN)


# ---------------------------------------------------------------------------
# Tests: run_decode (mocked session)
# ---------------------------------------------------------------------------


class TestRunDecode:
    """run_decode must iterate and update generated_ids correctly."""

    def _setup_decode(self, generation_len=5):
        obj, tok, mock_session = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, generation_len + 2)
        # Simulate prefill output
        outputs = {"logits": np.zeros((1, 1, VOCAB_SIZE), dtype=np.float32)}
        outputs["logits"][0, 0, 42] = 1.0
        position_ids = np.array([[PREFILL_LEN]])
        obj.update_decode_input(outputs, position_ids, generation_len=generation_len)
        decode_inputs = obj.prepare_decode_inputs()
        return obj, tok, mock_session, decode_inputs, generation_len

    def test_run_decode_returns_num_tokens(self):
        obj, tok, mock_session, decode_inputs, gen_len = self._setup_decode(5)
        num_token = obj.run_decode(decode_inputs, gen_len, automation=True)
        assert isinstance(num_token, int)
        assert num_token >= 1

    def test_run_decode_calls_session_run(self):
        obj, tok, mock_session, decode_inputs, gen_len = self._setup_decode(3)
        obj.run_decode(decode_inputs, gen_len, automation=True)
        assert mock_session.run.called

    def test_run_decode_records_invocation_context(self):
        obj, tok, mock_session, decode_inputs, gen_len = self._setup_decode(3)
        contexts = []

        class InvocationContext:
            def __init__(self, **metadata):
                self.metadata = metadata

            def __enter__(self):
                contexts.append(self.metadata)

            def __exit__(self, exc_type, exc, tb):
                return False

        mock_session.invocation_context.side_effect = lambda **metadata: InvocationContext(**metadata)

        obj.run_decode(decode_inputs, gen_len, automation=True)

        assert contexts[0]["phase"] == "decode"
        assert contexts[0]["decode_step"] == 1
        assert contexts[0]["logical_invocation"] == "decode"
        assert contexts[0]["is_prefill"] is False
        assert contexts[0]["is_decode"] is True

    def test_run_decode_updates_generated_ids(self):
        obj, tok, mock_session, decode_inputs, gen_len = self._setup_decode(3)
        obj.run_decode(decode_inputs, gen_len, automation=True)
        # generated_ids[:, 1:] should have been updated
        assert obj.generated_ids[0, 1] == 42  # mock always returns token 42

    def test_run_decode_stops_at_eos(self):
        """Decode must stop early when EOS token is generated."""
        obj, tok, mock_session, decode_inputs, gen_len = self._setup_decode(10)

        # Make session return EOS token
        def _run_eos(inputs):
            logits = np.zeros((1, 1, VOCAB_SIZE), dtype=np.float32)
            logits[0, 0, tok.eos_token_id] = 1.0
            return {"logits": logits}

        mock_session.run.side_effect = _run_eos
        num_token = obj.run_decode(decode_inputs, gen_len, automation=False)
        # Should stop early (<= generation_len)
        assert num_token <= gen_len

    def test_run_decode_position_ids_advance(self):
        """position_ids must increase by 1 each decode step."""
        obj, tok, mock_session, decode_inputs, gen_len = self._setup_decode(3)
        initial_pos = decode_inputs["position_ids"][0, -1].item()
        obj.run_decode(decode_inputs, gen_len, automation=True)
        # After decode, position_ids should have advanced
        final_pos = decode_inputs["position_ids"][0, -1].item()
        assert final_pos > initial_pos

    def test_run_decode_qwen_style_position_ids_advance(self):
        obj, _, _ = _make_base_instance(position_ids_shape=[4, BATCH_SIZE, PREFILL_LEN])
        obj.initialize_decode_inputs(1, 1, 5)
        outputs = {"logits": np.zeros((1, 1, VOCAB_SIZE), dtype=np.float32)}
        outputs["logits"][0, 0, 42] = 1.0
        obj.update_decode_input(outputs, np.array([[PREFILL_LEN]]), generation_len=3)
        decode_inputs = obj.prepare_decode_inputs()
        initial_pos = decode_inputs["position_ids"][..., 0].copy()
        obj.run_decode(decode_inputs, 3, automation=True)
        assert np.all(decode_inputs["position_ids"][..., 0] > initial_pos)
        assert np.all(decode_inputs["position_ids"][..., 1:] == -1)

    def test_run_decode_generated_ids_are_valid_tokens(self):
        obj, tok, mock_session, decode_inputs, gen_len = self._setup_decode(3)
        obj.run_decode(decode_inputs, gen_len, automation=True)
        for i in range(1, gen_len):
            token = obj.generated_ids[0, i]
            if token != tok.pad_token_id:
                assert 0 <= token < VOCAB_SIZE


# ---------------------------------------------------------------------------
# Tests: generate_decode_stream (mocked session)
# ---------------------------------------------------------------------------


class TestGenerateDecodeStream:
    """generate_decode_stream must yield token arrays at each step."""

    def _setup_stream(self, generation_len=4):
        obj, tok, mock_session = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, generation_len + 2)
        outputs = {"logits": np.zeros((1, 1, VOCAB_SIZE), dtype=np.float32)}
        outputs["logits"][0, 0, 42] = 1.0
        position_ids = np.array([[PREFILL_LEN]])
        obj.update_decode_input(outputs, position_ids, generation_len=generation_len)
        decode_inputs = obj.prepare_decode_inputs()
        return obj, tok, mock_session, decode_inputs, generation_len

    def test_yields_token_arrays(self):
        obj, tok, mock_session, decode_inputs, gen_len = self._setup_stream(4)
        tokens = list(obj.generate_decode_stream(decode_inputs, gen_len, automation=True))
        assert len(tokens) >= 1
        for t in tokens:
            assert isinstance(t, np.ndarray)

    def test_yields_correct_shape(self):
        obj, tok, mock_session, decode_inputs, gen_len = self._setup_stream(4)
        tokens = list(obj.generate_decode_stream(decode_inputs, gen_len, automation=True))
        for t in tokens:
            assert t.shape[0] == 1  # batch dim

    def test_yields_at_most_generation_len_tokens(self):
        obj, tok, mock_session, decode_inputs, gen_len = self._setup_stream(4)
        tokens = list(obj.generate_decode_stream(decode_inputs, gen_len, automation=True))
        assert len(tokens) <= gen_len + 1  # +1 for final yield

    def test_stops_at_eos(self):
        obj, tok, mock_session, decode_inputs, gen_len = self._setup_stream(10)

        def _run_eos(inputs):
            logits = np.zeros((1, 1, VOCAB_SIZE), dtype=np.float32)
            logits[0, 0, tok.eos_token_id] = 1.0
            return {"logits": logits}

        mock_session.run.side_effect = _run_eos
        tokens = list(obj.generate_decode_stream(decode_inputs, gen_len, automation=False))
        assert len(tokens) <= gen_len + 1


# ---------------------------------------------------------------------------
# Tests: Chunking logic in prefill
# ---------------------------------------------------------------------------


class TestPrefillChunking:
    """Prefill must correctly chunk long prompts into prefill_seq_len pieces."""

    def test_single_chunk_for_short_prompt(self):
        obj, _, mock_session = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        mock_session.run.reset_mock()
        # Short prompt: should fit in one chunk
        obj.run_prefill(prompt=["Hi"], generation_len=None)
        assert mock_session.run.call_count == 1

    def test_multiple_chunks_for_long_prompt(self):
        """A prompt tokenizing to > prefill_seq_len must produce multiple chunks."""
        obj, tok, mock_session = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        mock_session.run.reset_mock()
        # Force a prompt that tokenizes to > PREFILL_LEN tokens
        # by using a very long string
        long_prompt = "hello " * 30  # ~30 tokens
        obj.run_prefill(prompt=[long_prompt], generation_len=None)
        # With prefill_seq_len=8, 30 tokens → ceil(30/8) = 4 chunks
        assert mock_session.run.call_count >= 2

    def test_chunk_inputs_have_correct_seq_len(self):
        """Each chunk passed to session.run must have seq_len == prefill_seq_len."""
        obj, _, mock_session = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        mock_session.run.reset_mock()
        long_prompt = "hello " * 30
        obj.run_prefill(prompt=[long_prompt], generation_len=None)
        for call in mock_session.run.call_args_list:
            chunk_inputs = call[0][0]
            assert chunk_inputs["input_ids"].shape[1] == PREFILL_LEN

    def test_position_ids_in_chunks_are_sequential(self):
        """position_ids in each chunk must be sequential (or -1 for padding)."""
        obj, _, mock_session = _make_base_instance()
        obj.initialize_decode_inputs(1, 1, CTX_LEN)
        mock_session.run.reset_mock()
        long_prompt = "hello " * 20
        obj.run_prefill(prompt=[long_prompt], generation_len=None)
        for call in mock_session.run.call_args_list:
            chunk_inputs = call[0][0]
            pos = chunk_inputs["position_ids"][0]
            valid_pos = pos[pos >= 0]
            if len(valid_pos) > 1:
                diffs = np.diff(valid_pos)
                assert np.all(diffs == 1), f"Non-sequential position_ids: {valid_pos}"


# ---------------------------------------------------------------------------
# Tests: Continuous batching (mocked session with full_batch_size)
# ---------------------------------------------------------------------------


class TestContinuousBatching:
    """run_continuous_batching_decode must handle the CB decode loop correctly."""

    def _make_cb_instance(self, full_batch_size=2, enable_full_batch_prefill=False):
        from QEfficient.generation.text_generation_inference import QEffTextGenerationBase

        tok = _make_tokenizer()
        # For CB prefill, run_prefill expects to read next token from logits.
        # We force seq_len=1 so update_decode_input can store into (full_batch_size, 1).
        mock_session = _make_mock_session(
            batch_size=full_batch_size,
            prefill_seq_len=PREFILL_LEN,
            ctx_len=CTX_LEN,
            vocab_size=VOCAB_SIZE,
            full_batch_size=full_batch_size,
            force_seq_len=1,
        )

        # Add batch_index to binding_index_map
        bi_binding = MagicMock()
        bi_binding.name = "batch_index"
        bi_binding.dims = [full_batch_size, 1]
        bi_binding.dir = "input"
        bi_binding.size = full_batch_size * 4
        bi_binding.type = 1
        mock_session.bindings.append(bi_binding)
        mock_session.binding_index_map["batch_index"] = len(mock_session.bindings) - 1
        mock_session.input_names.append("batch_index")

        # allowed_shapes for full_batch_size detection
        mock_session.allowed_shapes = [
            [
                (4, [full_batch_size, PREFILL_LEN]),  # input_ids
                (4, [full_batch_size, PREFILL_LEN]),  # position_ids
                (4, [full_batch_size, PREFILL_LEN, VOCAB_SIZE]),  # logits
                (4, [full_batch_size, 1]),  # batch_index
            ],
            [
                (4, [full_batch_size, 1]),  # input_ids decode
                (4, [full_batch_size, 1]),  # position_ids decode
                (4, [full_batch_size, 1, VOCAB_SIZE]),  # logits decode
                (4, [full_batch_size, 1]),  # batch_index
            ],
        ]

        with patch(
            "QEfficient.generation.text_generation_inference.QAICInferenceSession",
            return_value=mock_session,
        ):
            obj = QEffTextGenerationBase(
                tokenizer=tok,
                qpc_path="/fake/path/model.qpc",
                ctx_len=CTX_LEN,
                full_batch_size=full_batch_size,
                enable_full_batch_prefill=enable_full_batch_prefill,
            )
        return obj, tok, mock_session

    def test_cb_instance_has_full_batch_size(self):
        obj, _, _ = self._make_cb_instance(full_batch_size=2)
        assert obj.full_batch_size == 2

    def test_initialize_decode_inputs_with_full_batch_size(self):
        obj, _, _ = self._make_cb_instance(full_batch_size=2)
        obj.initialize_decode_inputs(
            num_prompts=4,
            execution_batch_size=2,
            max_gen_length=10,
        )
        assert obj.generated_ids.shape == (4, 10)
        assert obj.decode_input_ids.shape == (2, 1)

    def test_prepare_decode_inputs_with_batch_index(self):
        obj, _, _ = self._make_cb_instance(full_batch_size=2)
        obj.initialize_decode_inputs(2, 2, 10)
        obj.batch_index = np.arange(2).reshape(-1, 1)
        decode_inputs = obj.prepare_decode_inputs()
        assert "batch_index" in decode_inputs

    def test_run_prefill_for_all_inputs_calls_session(self):
        obj, tok, mock_session = self._make_cb_instance(full_batch_size=2)
        obj.initialize_decode_inputs(2, 2, CTX_LEN)
        mock_session.run.reset_mock()
        prompt_queue = deque(["Hello", "World"])
        obj.run_prefill_for_all_inputs(prompt_queue, generation_len=None)
        assert mock_session.run.called

    def test_run_prefill_for_all_inputs_empties_queue(self):
        obj, tok, mock_session = self._make_cb_instance(full_batch_size=2)
        obj.initialize_decode_inputs(2, 2, CTX_LEN)
        prompt_queue = deque(["Hello", "World"])
        obj.run_prefill_for_all_inputs(prompt_queue, generation_len=None)
        assert len(prompt_queue) == 0

    def test_continuous_batching_records_terminal_decode_schedule(self):
        obj, _, mock_session = self._make_cb_instance(full_batch_size=2)
        schedule_events = []
        mock_session.input_dumper = SimpleNamespace(record_schedule_event=schedule_events.append)
        obj.initialize_decode_inputs(2, 2, CTX_LEN)
        obj.decode_input_ids[:] = np.array([[11], [12]], dtype=np.int64)
        obj.decode_pos_ids[:] = np.array([[1], [1]], dtype=np.int64)
        obj.generation_len[:] = 1
        obj.generated_ids[:, 0] = obj.decode_input_ids[:, 0]
        obj.batch_index = np.arange(2).reshape(-1, 1)

        obj.run_continuous_batching_decode(deque(), generation_len=1)

        event_types = [event["type"] for event in schedule_events]
        assert event_types == [
            "decode_invocation",
            "slot_completed",
            "slot_released",
            "slot_completed",
            "slot_released",
        ]
        assert schedule_events[0]["active_slots"] == [0, 1]
        assert schedule_events[1]["reason"] == "generation_len"
        assert schedule_events[1]["terminal_decode"] is True
        assert schedule_events[3]["terminal_decode"] is True

    def test_continuous_batching_records_replacement_prefill_schedule(self):
        obj, tok, mock_session = self._make_cb_instance(full_batch_size=1)
        schedule_events = []
        mock_session.input_dumper = SimpleNamespace(record_schedule_event=schedule_events.append)
        obj.initialize_decode_inputs(2, 1, CTX_LEN)
        obj.decode_input_ids[:] = np.array([[11]], dtype=np.int64)
        obj.decode_pos_ids[:] = np.array([[1]], dtype=np.int64)
        obj.generation_len[:] = 1
        obj.generated_ids[0, 0] = 11
        obj.batch_index = np.arange(1).reshape(-1, 1)

        obj.run_continuous_batching_decode(deque(["replacement"]), generation_len=1)

        event_types = [event["type"] for event in schedule_events]
        assert "replacement_prefill" in event_types
        replacement_event = next(event for event in schedule_events if event["type"] == "replacement_prefill")
        assert replacement_event["slot"] == 0
        assert replacement_event["logical_prompt_index"] == 1
        assert replacement_event["trigger"] == "generation_len"
        assert replacement_event["queue_depth_before_pop"] == 1
        assert replacement_event["queue_depth_after_pop"] == 0

    def test_runtime_schedule_position_ids_do_not_assume_batch_major(self):
        obj, _, _ = self._make_cb_instance(full_batch_size=2)
        decode_inputs = {
            "input_ids": np.array([[11], [12]], dtype=np.int64),
            "position_ids": np.array(
                [
                    [[10], [20]],
                    [[110], [120]],
                    [[210], [220]],
                    [[310], [320]],
                ],
                dtype=np.int64,
            ),
        }

        position_ids = obj._runtime_schedule_position_ids(decode_inputs)

        assert position_ids == [[10, 110, 210, 310], [20, 120, 220, 320]]
        assert obj._runtime_schedule_position_id_for_slot(decode_inputs, 1) == [20, 120, 220, 320]

    def test_continuous_batching_logs_non_batch_major_position_ids(self):
        obj, _, mock_session = self._make_cb_instance(full_batch_size=2)
        schedule_events = []
        mock_session.input_dumper = SimpleNamespace(record_schedule_event=schedule_events.append)
        obj.initialize_decode_inputs(2, 2, CTX_LEN)
        obj.decode_input_ids[:] = np.array([[11], [12]], dtype=np.int64)
        obj.decode_pos_ids = np.array(
            [
                [[10], [20]],
                [[110], [120]],
                [[210], [220]],
                [[310], [320]],
            ],
            dtype=np.int64,
        )
        obj.generation_len[:] = 2
        obj.generated_ids[:, 0] = obj.decode_input_ids[:, 0]
        obj.batch_index = np.arange(2).reshape(-1, 1)

        obj.run_continuous_batching_decode(deque(), generation_len=2)

        decode_invocation = next(event for event in schedule_events if event["type"] == "decode_invocation")
        slot_advanced = [event for event in schedule_events if event["type"] == "slot_advanced"]
        assert decode_invocation["decode_position_ids"] == [[10, 110, 210, 310], [20, 120, 220, 320]]
        assert slot_advanced[0]["next_position_id"] == [11, 111, 211, 311]

    def test_full_batch_prefill_uses_full_batch_bindings(self):
        obj, _, mock_session = self._make_cb_instance(full_batch_size=2, enable_full_batch_prefill=True)
        obj.initialize_decode_inputs(2, 2, CTX_LEN)
        prompt_queue = deque(["Hello", "World"])

        obj.run_prefill_for_all_inputs(prompt_queue, generation_len=None)

        prefill_inputs = mock_session.run.call_args_list[0][0][0]
        assert prefill_inputs["input_ids"].shape == (2, PREFILL_LEN)
        assert prefill_inputs["position_ids"].shape == (2, PREFILL_LEN)
        assert prefill_inputs["batch_index"].shape == (2, 1)
        assert prefill_inputs["batch_index"].tolist() == [[0], [1]]

    def test_full_batch_prefill_supports_decode_sized_chunks(self):
        obj, _, mock_session = self._make_cb_instance(full_batch_size=2, enable_full_batch_prefill=True)
        obj._prefill_seq_len = 1
        obj.initialize_decode_inputs(2, 2, CTX_LEN)
        prompt_queue = deque(["Hello", "World"])

        obj.run_prefill_for_all_inputs(prompt_queue, generation_len=None)

        first_chunk_inputs = mock_session.run.call_args_list[0][0][0]
        assert first_chunk_inputs["input_ids"].shape == (2, 1)
        assert first_chunk_inputs["position_ids"].shape == (2, 1)
        assert first_chunk_inputs["batch_index"].shape == (2, 1)

    def test_full_batch_prefill_sends_block_table_and_slot_id_when_kv_blocked(self):
        obj, _, mock_session = self._make_cb_instance(full_batch_size=2, enable_full_batch_prefill=True)
        obj._prefill_seq_len = 1
        obj.num_kv_blocks = 2
        obj.kv_block_size = 16
        obj.block_table = np.arange(4, dtype=np.int64).reshape(2, 2)
        obj.initialize_decode_inputs(2, 2, CTX_LEN)
        prompt_queue = deque(["Hello", "World"])

        obj.run_prefill_for_all_inputs(prompt_queue, generation_len=None)

        first_chunk_inputs = mock_session.run.call_args_list[0][0][0]
        assert first_chunk_inputs["block_table"].shape == (2, 2)
        assert first_chunk_inputs["block_table"].tolist() == [[0, 1], [2, 3]]
        assert first_chunk_inputs["slot_id"].shape == (2,)
        assert first_chunk_inputs["slot_id"].tolist() == [0, 0]


# ---------------------------------------------------------------------------
# Tests: _fetch_next_token_id
# ---------------------------------------------------------------------------


class TestFetchNextTokenId:
    """_fetch_next_token_id must extract argmax from logits correctly."""

    def test_returns_argmax_of_logits(self):
        obj, _, _ = _make_base_instance()
        logits = np.zeros((1, 1, VOCAB_SIZE), dtype=np.float32)
        logits[0, 0, 77] = 1.0
        outputs = {"logits": logits}
        token = obj._fetch_next_token_id(outputs)
        assert token[0, 0] == 77

    def test_batch_argmax(self):
        obj, _, _ = _make_base_instance(batch_size=2)
        logits = np.zeros((2, 1, VOCAB_SIZE), dtype=np.float32)
        logits[0, 0, 10] = 1.0
        logits[1, 0, 20] = 1.0
        outputs = {"logits": logits}
        tokens = obj._fetch_next_token_id(outputs)
        assert tokens[0, 0] == 10
        assert tokens[1, 0] == 20

    def test_2d_logits_expanded(self):
        """2D logits (batch, vocab) must be expanded to (batch, 1, vocab)."""
        obj, _, _ = _make_base_instance()
        logits = np.zeros((1, VOCAB_SIZE), dtype=np.float32)
        logits[0, 55] = 1.0
        outputs = {"logits": logits}
        token = obj._fetch_next_token_id(outputs)
        assert token[0, 0] == 55


class TestBfloat16GenerationRegression:
    """CPU-only regression coverage for BF16 transport buffers and logits."""

    @staticmethod
    def _make_cloud_session(output_names):
        session = SimpleNamespace()
        session.output_names = output_names
        session.binding_index_map = {name: index for index, name in enumerate(output_names)}
        session.bindings = [SimpleNamespace(type=11) for _ in output_names]
        session.aic_to_np_dtype_mapping = {11: np.dtype(np.float16)}
        session.binding_is_bfloat16 = lambda name: True
        return session

    def test_bfloat16_to_float32_decodes_raw_patterns(self):
        from QEfficient.generation.cloud_infer import _bfloat16_to_float32

        raw = np.array([0x3F80, 0xC020, 0x4049], dtype=np.uint16).view(np.float16)
        decoded = _bfloat16_to_float32(raw)

        assert decoded.dtype == np.float32
        np.testing.assert_allclose(decoded, [1.0, -2.5, 3.140625])

    @pytest.mark.parametrize("output_name", ["logits", "language_model/logits"])
    def test_build_outputs_decodes_plain_and_prefixed_bfloat16_logits(self, output_name):
        from QEfficient.generation import cloud_infer

        raw_logits = np.array([0x3F00, 0x3F80, 0x4000, 0xBF80, 0x4040, 0x4080, 0x3E80, 0x0000], dtype=np.uint16).view(
            np.float16
        )
        raw_logits = raw_logits.reshape(1, 2, 4)
        raw_vision = np.array([0x3F80, 0xC020], dtype=np.uint16).view(np.float16)
        raw_kv = np.array([0x3F00, 0x4000], dtype=np.uint16).view(np.float16)
        session = self._make_cloud_session([output_name, "vision_embeds", "past_key.0_RetainedState"])
        qbuffers = [raw_logits, raw_vision, raw_kv]
        output_qbuffers = [raw_logits, raw_vision, raw_kv]

        outputs = cloud_infer.QAICInferenceSession._build_outputs(
            session,
            output_qbuffers,
            qbuffers,
            [(2, [1, 2, 4]), (2, [2]), (2, [2])],
        )

        logits = outputs[output_name]
        assert logits.dtype == np.float32
        assert logits.shape == (1, 2, 4)
        np.testing.assert_array_equal(logits.argmax(2), [[2, 1]])
        assert outputs["logits"] is logits
        np.testing.assert_array_equal(outputs["vision_embeds"].view(np.uint16), raw_vision.view(np.uint16))
        np.testing.assert_array_equal(outputs["past_key.0_RetainedState"].view(np.uint16), raw_kv.view(np.uint16))

    def test_set_output_buffers_allocates_bfloat16_prefill_and_cb_buffers(self):
        obj, _, session = _make_base_instance()
        logits_index = session.binding_index_map["logits"]
        session.bindings[logits_index].type = 11
        session.aic_to_np_dtype_mapping[11] = np.dtype(np.float16)

        obj._set_output_buffers(batch_size=2, sequence_length=4)

        logits = session.set_buffers.call_args[0][0]["logits"]
        assert logits.shape == (2, 4, VOCAB_SIZE)
        assert logits.dtype == np.float16
        assert logits.itemsize == 2

    def test_set_output_buffers_allocates_bfloat16_continuous_batch_buffer(self):
        obj, _, session = TestContinuousBatching()._make_cb_instance(full_batch_size=2)
        logits_index = session.binding_index_map["logits"]
        session.bindings[logits_index].type = 11
        session.aic_to_np_dtype_mapping[11] = np.dtype(np.float16)

        obj._set_output_buffers(batch_size=2, sequence_length=1)

        logits = session.set_buffers.call_args[0][0]["logits"]
        assert logits.shape == (2, 1, VOCAB_SIZE)
        assert logits.dtype == np.float16
        assert logits.itemsize == 2

    def test_tlm_decode_allocates_bfloat16_buffer(self):
        obj, _, session = _make_base_instance()
        obj.is_tlm = True
        obj.batch_size = 1
        obj._decode_seq_len = 1
        obj._vocab_size = VOCAB_SIZE
        logits_index = session.binding_index_map["logits"]
        session.bindings[logits_index].type = 11
        session.aic_to_np_dtype_mapping[11] = np.dtype(np.float16)

        obj.run_decode(
            {"input_ids": np.zeros((1, 1), dtype=np.int64), "position_ids": np.zeros((1, 1), dtype=np.int64)},
            generation_len=1,
            automation=False,
        )

        logits = session.set_buffers.call_args[0][0]["logits"]
        assert logits.shape == (1, 1, VOCAB_SIZE)
        assert logits.dtype == np.float16
        assert logits.itemsize == 2

    @pytest.mark.parametrize("output_name", ["logits", "language_model/logits"])
    def test_kv_dma_decodes_plain_and_prefixed_logits(self, output_name):
        from QEfficient.generation._kv_dma_handoff import KvDmaHandoff

        output_names = [output_name, "vision_embeds"]
        session = SimpleNamespace(
            cluster_id="decode",
            stages=1,
            input_names=[],
            output_names=output_names,
            binding_index_map={name: index for index, name in enumerate(output_names)},
            bindings=[
                SimpleNamespace(name=output_name, dims=[1, 1, 4], type=11),
                SimpleNamespace(name="vision_embeds", dims=[2], type=11),
            ],
            aic_to_np_dtype_mapping={11: np.dtype(np.float16)},
            binding_is_bfloat16=lambda name: True,
        )
        handoff = KvDmaHandoff(session)
        handoff.init_buffer_maps()
        raw_logits = np.array([0x3F00, 0x3F80, 0x4000, 0xBF80], dtype=np.uint16).view(np.float16).reshape(1, 1, 4)
        raw_vision = np.array([0x3F80, 0xC020], dtype=np.uint16).view(np.float16)
        handoff.output_buffers[0][output_name][:] = raw_logits
        handoff.output_buffers[0]["vision_embeds"][:] = raw_vision

        outputs = handoff.get_outputs(0)

        assert outputs[output_name].dtype == np.float32
        assert outputs[output_name].shape == (1, 1, 4)
        assert outputs[output_name].argmax(2).item() == 2
        assert outputs["logits"] is outputs[output_name]
        np.testing.assert_array_equal(outputs["vision_embeds"].view(np.uint16), raw_vision.view(np.uint16))


# ---------------------------------------------------------------------------
# Tests: _set_output_buffers
# ---------------------------------------------------------------------------


class TestSetOutputBuffers:
    """_set_output_buffers must call session.set_buffers with correct shapes."""

    def test_set_output_buffers_calls_set_buffers(self):
        obj, _, mock_session = _make_base_instance()
        mock_session.set_buffers.reset_mock()
        obj._set_output_buffers(batch_size=1, sequence_length=1)
        mock_session.set_buffers.assert_called_once()

    def test_set_output_buffers_logits_shape(self):
        obj, _, mock_session = _make_base_instance()
        mock_session.set_buffers.reset_mock()
        obj._set_output_buffers(batch_size=2, sequence_length=4)
        call_args = mock_session.set_buffers.call_args[0][0]
        assert "logits" in call_args
        assert call_args["logits"].shape == (2, 4, VOCAB_SIZE)

    def test_set_output_buffers_dtype_float32(self):
        obj, _, mock_session = _make_base_instance()
        mock_session.set_buffers.reset_mock()
        obj._set_output_buffers(batch_size=1, sequence_length=1)
        call_args = mock_session.set_buffers.call_args[0][0]
        assert call_args["logits"].dtype == np.float32

    def test_set_output_buffers_uses_qpc_float16_dtype(self):
        obj, _, mock_session = _make_base_instance()
        mock_session.bindings[mock_session.binding_index_map["logits"]].type = 10

        obj._set_output_buffers(batch_size=2, sequence_length=4)

        logits = mock_session.set_buffers.call_args[0][0]["logits"]
        assert logits.dtype == np.float16
        assert logits.nbytes == 2 * 4 * VOCAB_SIZE * np.dtype(np.float16).itemsize

    def test_tlm_decode_output_buffer_uses_qpc_float16_dtype(self):
        obj, _, mock_session = _make_base_instance()
        mock_session.bindings[mock_session.binding_index_map["logits"]].type = 10
        obj.is_tlm = True
        obj._decode_seq_len = 1

        obj.run_decode(
            {"input_ids": np.array([[1]]), "position_ids": np.array([[0]])},
            generation_len=1,
            automation=True,
        )

        logits = mock_session.set_buffers.call_args[0][0]["logits"]
        assert logits.dtype == np.float16


# ---------------------------------------------------------------------------
# Tests: VisionHandler initialization (CPU-only)
# ---------------------------------------------------------------------------


class TestVisionHandlerInit:
    """VisionHandler must initialize correctly with None sessions."""

    def test_construction_with_none_sessions(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        h = VisionHandler(qeff_model=None, vision_session=None, processor=None, tokenizer=None)
        assert h is not None

    def test_is_available_false_with_none(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        h = VisionHandler(qeff_model=None, vision_session=None, processor=None, tokenizer=None)
        assert h.is_available() is False

    def test_is_available_false_session_no_processor(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        h = VisionHandler(qeff_model=None, vision_session=MagicMock(), processor=None, tokenizer=None)
        assert h.is_available() is False

    def test_get_vision_output_shapes_default(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        h = VisionHandler(qeff_model=None, vision_session=None, processor=None, tokenizer=None)
        shapes = h.get_vision_output_shapes()
        assert isinstance(shapes, dict)
        assert "vision_embeds" in shapes

    def test_get_vision_output_shapes_from_config(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        config = {"vision_output_shapes": {"my_out": (100, 200)}}
        h = VisionHandler(qeff_model=None, vision_session=None, processor=None, tokenizer=None, config=config)
        shapes = h.get_vision_output_shapes()
        assert shapes["my_out"] == (100, 200)

    def test_image_dims_stored(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        h = VisionHandler(
            qeff_model=None, vision_session=None, processor=None, tokenizer=None, image_height=224, image_width=224
        )
        assert h._image_height == 224 and h._image_width == 224

    def test_setup_vision_buffers_raises_without_session(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        h = VisionHandler(qeff_model=None, vision_session=None, processor=None, tokenizer=None)
        with pytest.raises(ValueError):
            h.setup_vision_buffers()

    def test_run_vision_inference_raises_without_session(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        h = VisionHandler(qeff_model=None, vision_session=None, processor=None, tokenizer=None)
        with pytest.raises(ValueError):
            h.run_vision_inference({})

    def test_prepare_vlm_inputs_raises_without_processor(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        h = VisionHandler(qeff_model=None, vision_session=None, processor=None, tokenizer=None)
        with pytest.raises((ValueError, AttributeError)):
            h.prepare_vlm_inputs("image.jpg", "query", 128)

    def test_cast_vision_inputs_preserves_bfloat16_payload(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        vision_session = MagicMock()
        vision_session.binding_is_bfloat16.side_effect = lambda name: name == "pixel_values"
        handler = VisionHandler(qeff_model=None, vision_session=vision_session, processor=MagicMock(), tokenizer=None)
        values = np.array([1.0, -2.5, np.pi], dtype=np.float32)
        vision_inputs = {"pixel_values": values.copy(), "image_masks": values.copy()}

        handler._cast_vision_inputs(vision_inputs, constants.VISION_FP16_INPUTS)

        assert vision_inputs["pixel_values"].dtype == np.float16
        np.testing.assert_array_equal(
            vision_inputs["pixel_values"].view(np.uint16),
            np.array([0x3F80, 0xC020, 0x4049], dtype=np.uint16),
        )
        np.testing.assert_array_equal(vision_inputs["image_masks"], values.astype(np.float16))

    def test_cast_vision_inputs_without_session_defers_dtype_conversion(self):
        from QEfficient.generation.embedding_handler import VisionHandler

        handler = VisionHandler(qeff_model=None, vision_session=None, processor=MagicMock(), tokenizer=None)
        values = np.array([1.0, -2.5], dtype=np.float32)
        vision_inputs = {"pixel_values": values.copy()}

        handler._cast_vision_inputs(vision_inputs, constants.VISION_FP16_INPUTS)

        assert vision_inputs["pixel_values"].dtype == np.float32
        np.testing.assert_array_equal(vision_inputs["pixel_values"], values)


def test_binding_is_bfloat16_uses_compiled_binding_type(monkeypatch):
    from QEfficient.generation import cloud_infer

    monkeypatch.setattr(cloud_infer, "aicapi", SimpleNamespace(BFLOAT16_TYPE=11), raising=False)
    session = object.__new__(cloud_infer.QAICInferenceSession)
    session.bindings = [SimpleNamespace(type=11), SimpleNamespace(type=1)]
    session.binding_index_map = {"pixel_values": 0, "image_masks": 1}

    assert session.binding_is_bfloat16("pixel_values") is True
    assert session.binding_is_bfloat16("image_masks") is False
    assert session.binding_is_bfloat16("missing") is False


# ---------------------------------------------------------------------------
# Helper: minimal VisionLanguageGeneration stub for unbound-method calls
# ---------------------------------------------------------------------------


def _make_vlg_stub(full_batch_size=None, prefill_seq_len=8):
    """Build a minimal MagicMock as `self` for VisionLanguageGeneration unbound methods."""
    obj = MagicMock()
    obj.full_batch_size = full_batch_size
    obj.include_sampler = False
    obj.comp_ctx_lengths_prefill = None
    obj._prefill_seq_len = prefill_seq_len
    obj._lang_skip_buffers = []

    session = MagicMock()
    session.binding_index_map = {}
    session.bindings = []
    session.allowed_shapes = []
    session.run.return_value = {}
    obj._session = session
    return obj


def test_vlm_padding_uses_largest_vision_specialization():
    from QEfficient.generation.vlm_generation import _max_allowed_sequence_length

    session = SimpleNamespace(
        binding_index_map={"vision_embeds": 1},
        allowed_shapes=[
            [(4, [1, 176, 8]), (2, [1, 176, 8])],
            [(4, [1, 704, 8]), (2, [1, 704, 8])],
        ],
        bindings=[SimpleNamespace(dims=[1, 176, 8]), SimpleNamespace(dims=[1, 176, 8])],
    )

    assert _max_allowed_sequence_length(session, "vision_embeds", 1) == 704


# ---------------------------------------------------------------------------
# Tests: Gemma4 CB variant  (gemma4_cb.py / continuous_batching.py)
#   full_batch_size=4, batch_size=1 per slot, continuous_batching=True,
#   kv_offload=True (dual-QPC).
# ---------------------------------------------------------------------------


class TestGemma4CBVariant:
    """Unit tests for the Gemma4 continuous-batching variant."""

    def test_full_batch_size_stored_on_instance(self):
        """CB instance must store full_batch_size=4."""
        obj, _, _ = _make_base_instance(full_batch_size=4)
        assert obj.full_batch_size == 4

    def test_batch_index_shape(self):
        """CB batch_index must have shape (full_batch_size, 1)."""
        obj, _, _ = _make_base_instance(full_batch_size=4)
        obj.initialize_decode_inputs(4, 4, 10)
        obj.batch_index = np.arange(4).reshape(-1, 1)
        assert obj.batch_index.shape == (4, 1)

    def test_batch_index_values_sequential(self):
        """CB batch_index values must be 0 … full_batch_size-1."""
        obj, _, _ = _make_base_instance(full_batch_size=4)
        obj.initialize_decode_inputs(4, 4, 10)
        obj.batch_index = np.arange(4).reshape(-1, 1)
        np.testing.assert_array_equal(obj.batch_index.flatten(), [0, 1, 2, 3])

    def test_decode_inputs_contain_batch_index(self):
        """prepare_decode_inputs in CB mode must include batch_index with shape (full_batch_size, 1)."""
        obj, _, _ = _make_base_instance(full_batch_size=4)
        obj.initialize_decode_inputs(4, 4, 10)
        obj.batch_index = np.arange(4).reshape(-1, 1)
        decode_inputs = obj.prepare_decode_inputs()
        assert "batch_index" in decode_inputs
        assert decode_inputs["batch_index"].shape == (4, 1)

    def test_mm_token_type_ids_uses_full_batch_size(self):
        """
        _execute_chunked_prefill must allocate _decode_mm_token_type_ids with
        full_batch_size rows, not the per-slot prefill batch size of 1.
        Bug: shape was (1,1) causing a QPC dimension mismatch at decode time.
        Fix: use self.full_batch_size when set.
        """
        from QEfficient.generation.vlm_generation import VisionLanguageGeneration

        obj = _make_vlg_stub(full_batch_size=4, prefill_seq_len=8)
        lang_inputs = {
            "input_ids": np.zeros((1, 8), dtype=np.int64),
            "position_ids": np.zeros((1, 8), dtype=np.int64),
            "mm_token_type_ids": np.zeros((1, 8), dtype=np.int32),
        }
        VisionLanguageGeneration._execute_chunked_prefill(obj, lang_inputs, num_chunks=1)
        assert obj._decode_mm_token_type_ids.shape == (4, 1), (
            f"Expected (4, 1), got {obj._decode_mm_token_type_ids.shape}"
        )

    def test_cb_compile_signature_has_full_batch_size(self):
        """DualQPC compile() must accept full_batch_size (CB compilation parameter)."""
        import inspect

        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        sig = inspect.signature(_QEffAutoModelForImageTextToTextDualQPC.compile)
        assert "full_batch_size" in sig.parameters


# ---------------------------------------------------------------------------
# Tests: Gemma4 regular variant  (gemma4_example.py)
#   batch_size=1, no full_batch_size, kv_offload=True (dual-QPC).
# ---------------------------------------------------------------------------


class TestGemma4RegularVariant:
    """Unit tests for the Gemma4 regular (non-CB) batching variant."""

    def test_no_full_batch_size_on_instance(self):
        """Regular variant instance must have full_batch_size=None."""
        obj, _, _ = _make_base_instance(full_batch_size=None)
        assert obj.full_batch_size is None

    def test_decode_inputs_have_no_batch_index(self):
        """Regular variant decode inputs must NOT include batch_index."""
        obj, _, _ = _make_base_instance(full_batch_size=None)
        obj.initialize_decode_inputs(1, 1, 10)
        decode_inputs = obj.prepare_decode_inputs()
        assert "batch_index" not in decode_inputs

    def test_decode_input_ids_shape(self):
        """Regular variant decode input_ids must be (batch_size, 1)."""
        obj, _, _ = _make_base_instance(batch_size=1, full_batch_size=None)
        obj.initialize_decode_inputs(1, 1, 10)
        decode_inputs = obj.prepare_decode_inputs()
        assert decode_inputs["input_ids"].shape == (1, 1)

    def test_mm_token_type_ids_absent_from_decode_when_not_set(self):
        """VLM prepare_decode_inputs must omit mm_token_type_ids when attribute is not set."""
        from QEfficient.generation.text_generation_inference import QEffTextGenerationBase
        from QEfficient.generation.vlm_generation import VisionLanguageGeneration

        obj = object.__new__(VisionLanguageGeneration)
        obj._decode_cross_attention_mask = None
        obj.batch_index = None
        # _decode_mm_token_type_ids intentionally absent (regular variant never sets it via text-only path)

        with patch.object(QEffTextGenerationBase, "prepare_decode_inputs", return_value={}):
            result = VisionLanguageGeneration.prepare_decode_inputs(obj)
        assert "mm_token_type_ids" not in result

    def test_regular_compile_signature_has_skip_vision(self):
        """DualQPC compile() must accept skip_vision (used by gemma4_example text-only path)."""
        import inspect

        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        sig = inspect.signature(_QEffAutoModelForImageTextToTextDualQPC.compile)
        assert "skip_vision" in sig.parameters


# ---------------------------------------------------------------------------
# Tests: Gemma4 diss variant  (gemma4_diss.py)
#   Separate prefill-only QPC + decode-only QPC, raw QAICInferenceSession.
#   Uses prefill_only=True, retain_full_kv=True, enable_chunking=True,
#   skip_lang=True (vision QPC) and skip_vision=True (lang QPCs).
# ---------------------------------------------------------------------------


class TestGemma4DissVariant:
    """Unit tests for the Gemma4 dissected (split prefill/decode QPC) variant."""

    def test_compile_signature_has_prefill_only(self):
        """DualQPC compile() must accept prefill_only (required for diss prefill QPC)."""
        import inspect

        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        sig = inspect.signature(_QEffAutoModelForImageTextToTextDualQPC.compile)
        assert "prefill_only" in sig.parameters

    def test_compile_signature_has_enable_chunking(self):
        """DualQPC compile() must accept enable_chunking (used with prefill_only in diss)."""
        import inspect

        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        sig = inspect.signature(_QEffAutoModelForImageTextToTextDualQPC.compile)
        assert "enable_chunking" in sig.parameters

    def test_compile_signature_has_skip_lang(self):
        """DualQPC compile() must accept skip_lang (vision-only QPC in diss)."""
        import inspect

        from QEfficient.transformers.models.modeling_auto import _QEffAutoModelForImageTextToTextDualQPC

        sig = inspect.signature(_QEffAutoModelForImageTextToTextDualQPC.compile)
        assert "skip_lang" in sig.parameters

    def test_num_chunks_ceiling_division(self):
        """Diss variant computes num_chunks via ceiling division: -(length // -prefill_seq_len)."""
        PREFILL_SEQ_LEN = 296
        cases = [(296, 1), (297, 2), (592, 2), (593, 3), (1, 1)]
        for input_len, expected in cases:
            got = -(input_len // -PREFILL_SEQ_LEN)
            assert got == expected, f"input_len={input_len}: expected {expected}, got {got}"

    def test_padded_len_is_multiple_of_prefill_seq_len(self):
        """Diss pads inputs to an exact multiple of PREFILL_SEQ_LEN before chunking."""
        PREFILL_SEQ_LEN = 296
        for input_ids_length in [1, 100, 296, 297, 500, 592, 593]:
            num_chunks = -(input_ids_length // -PREFILL_SEQ_LEN)
            padded_len = num_chunks * PREFILL_SEQ_LEN
            assert padded_len % PREFILL_SEQ_LEN == 0
            assert padded_len >= input_ids_length

    def test_mm_token_type_ids_sliced_per_chunk(self):
        """Diss prefill loop must slice mm_token_type_ids to [prefill_seq_len] tokens per chunk."""
        PREFILL_SEQ_LEN = 8
        BS, num_chunks = 1, 3
        total_len = num_chunks * PREFILL_SEQ_LEN
        mm = np.arange(total_len, dtype=np.int32).reshape(BS, -1)

        for i in range(num_chunks):
            chunk = mm[..., i * PREFILL_SEQ_LEN : (i + 1) * PREFILL_SEQ_LEN]
            assert chunk.shape == (BS, PREFILL_SEQ_LEN)
            np.testing.assert_array_equal(
                chunk[0],
                np.arange(i * PREFILL_SEQ_LEN, (i + 1) * PREFILL_SEQ_LEN, dtype=np.int32),
            )

    def test_decode_inputs_exclude_mm_token_type_ids(self):
        """Diss decode inputs are built without mm_token_type_ids (decode QPC is vision-free)."""
        # Reproduce the diss decode_inputs construction from gemma4_diss.py
        logits = np.zeros((1, 1, 100), dtype=np.float32)
        logits[0, 0, 42] = 1.0
        position_ids = np.array([[10]])

        decode_inputs = {
            "input_ids": np.argmax(logits).reshape(1, 1),
            "position_ids": position_ids + 1,
            "image_idx": np.array([[0]], dtype=np.int64),
        }
        assert "mm_token_type_ids" not in decode_inputs


@pytest.mark.cpu_only
def test_runner_io_resolves_exporter_generated_logits_symbols():
    from onnx import TensorProto, helper

    from QEfficient.generation.generation_helpers import _resolve_output_shape

    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["Castlogits_dim_0", "Castlogits_dim_1", 32000])

    assert _resolve_output_shape(logits, {"seq_len": 1}, fallback_batch_size=1) == [1, 1, 32000]


@pytest.mark.cpu_only
def test_custom_io_maps_derive_precisions_and_item_sizes_from_one_yaml_load(tmp_path, monkeypatch):
    from QEfficient.generation import generation_helpers

    (tmp_path / "custom_io.yaml").write_text(
        """ - IOName: vision_embeds
   Precision: bfloat16

 - IOName: logits
   Precision: float32

 - IOName: opaque_tensor
   Precision: custom_precision

 - IOName: missing_precision
"""
    )
    yaml_load_count = 0
    safe_load = generation_helpers.yaml.safe_load

    def counting_safe_load(payload):
        nonlocal yaml_load_count
        yaml_load_count += 1
        return safe_load(payload)

    monkeypatch.setattr(generation_helpers.yaml, "safe_load", counting_safe_load)

    precision_map, item_size_map = generation_helpers._custom_io_maps(tmp_path)

    assert yaml_load_count == 1
    assert precision_map == {
        "vision_embeds": "bfloat16",
        "logits": "float32",
        "opaque_tensor": "custom_precision",
    }
    assert item_size_map == {"vision_embeds": 2, "logits": 4}


@pytest.mark.cpu_only
def test_runner_metadata_reuses_loaded_onnx_across_runner_helpers(tmp_path, monkeypatch):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation import generation_helpers, runner_io

    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 1])
    batch_index = helper.make_tensor_value_info("batch_index", TensorProto.INT64, [1, 1])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 4])
    onnx_path = tmp_path / "model.onnx"
    onnx.save(
        helper.make_model(helper.make_graph([], "runner_metadata", [input_ids, batch_index], [logits])), onnx_path
    )

    load_count = 0
    onnx_load = generation_helpers.onnx.load

    def counting_load(*args, **kwargs):
        nonlocal load_count
        load_count += 1
        return onnx_load(*args, **kwargs)

    monkeypatch.setattr(generation_helpers.onnx, "load", counting_load)

    runner_metadata = generation_helpers.RunnerMetadata.from_paths(onnx_path, tmp_path)
    host_inputs = {"input_ids": np.array([[1]], dtype=np.int64)}
    generation_helpers._add_specialization_control_inputs(runner_metadata, host_inputs, {"batch_size": 1})
    host_inputs = generation_helpers._filter_graph_inputs(runner_metadata, host_inputs, {"extra": np.array([[0]])})

    runner_io.write_runner_io_bundle(
        runner_metadata=runner_metadata,
        specialization={"batch_size": 1, "seq_len": 1},
        host_inputs=host_inputs,
    )

    assert load_count == 1


@pytest.mark.cpu_only
def test_runner_metadata_excludes_weight_free_constant_inputs(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation import runner_io
    from QEfficient.generation.generation_helpers import RunnerMetadata

    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 1])
    weight = helper.make_tensor_value_info("transformer.wte.weight", TensorProto.FLOAT, [4, 4])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 4])
    onnx_path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "weight_free_runner", [input_ids, weight], [logits])), onnx_path)
    (tmp_path / "weight_spec.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "format": "safetensors",
                        "path": "models--org--model/snapshots/prepared/model.safetensors",
                    }
                ],
                "inputs": [{"name": "transformer.wte.weight", "location": {"file": 0, "key": "wte.weight"}}],
                "model_id": "org/model",
                "model_name": "GPT2LMHeadModel",
                "version": 5,
            }
        )
    )

    runner_metadata = RunnerMetadata.from_paths(onnx_path, tmp_path)

    assert runner_metadata.required_host_input_names == {"input_ids"}
    io_dir = runner_io.write_runner_io_bundle(
        runner_metadata=runner_metadata,
        specialization={"batch_size": 1, "seq_len": 1},
        host_inputs={"input_ids": np.array([[1]], dtype=np.int64)},
    )
    entries = json.loads((io_dir / "aic_batch_io.json").read_text())["IO-files"][0]
    assert [entry["map-to"] for entry in entries] == ["input_ids", "logits"]


@pytest.mark.cpu_only
def test_compile_runner_bundle_uses_dummy_inputs_without_runtime_dependencies(tmp_path):
    import onnx
    import torch
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_compile_runner_bundle

    pixel_values = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, ["grid_height", "grid_width"])
    image_grid_thw = helper.make_tensor_value_info("image_grid_thw", TensorProto.INT64, ["vision_batch_size", 3])
    vision_embeds = helper.make_tensor_value_info(
        "vision_embeds", TensorProto.FLOAT, ["vision_batch_size", "vision_size", 4]
    )
    graph = helper.make_graph([], "compile_runner", [pixel_values, image_grid_thw], [vision_embeds])
    onnx_path = tmp_path / "vision.onnx"
    onnx.save(helper.make_model(graph), onnx_path)
    compile_dir = tmp_path / "vision-qpc"
    compile_dir.mkdir()
    (compile_dir / "custom_io.yaml").write_text("- IOName: pixel_values\n  Precision: float16\n")

    io_dir = write_compile_runner_bundle(
        onnx_path=onnx_path,
        compile_dir=compile_dir,
        dummy_inputs={
            "pixel_values": torch.ones((6, 8), dtype=torch.float32),
            "image_grid_thw": torch.tensor([[1, 2, 3], [1, 2, 3]], dtype=torch.int64),
        },
        specialization={
            "grid_height": 6,
            "grid_width": 8,
            "vision_batch_size": 2,
            "vision_size": 5,
        },
        bundle_name="vision-0",
    )

    assert io_dir == compile_dir / "io" / "vision-0"
    descriptor = json.loads((io_dir / "aic_batch_io.json").read_text())["IO-files"][0]
    inputs = {entry["map-to"]: entry for entry in descriptor if entry["io-direction"] == "in"}
    assert inputs["pixel_values"] == {
        "path": "data/pixel_values.raw",
        "io-direction": "in",
        "elem-size": 2,
        "map-to": "pixel_values",
        "dims": [6, 8],
    }
    assert inputs["image_grid_thw"]["dims"] == [2, 3]
    assert (io_dir / "data/pixel_values.raw").stat().st_size == 6 * 8 * 2


@pytest.mark.cpu_only
def test_compile_runner_bundle_encodes_bfloat16_dummy_inputs(tmp_path):
    import onnx
    import torch
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_compile_runner_bundle

    pixel_values = helper.make_tensor_value_info("pixel_values", TensorProto.BFLOAT16, [2])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])
    onnx_path = tmp_path / "vision.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "compile_runner", [pixel_values], [output])), onnx_path)

    io_dir = write_compile_runner_bundle(
        onnx_path=onnx_path,
        compile_dir=tmp_path,
        dummy_inputs={"pixel_values": torch.tensor([1.0, -2.5], dtype=torch.bfloat16)},
        specialization={"batch_size": 1},
        bundle_name="vision-0",
    )

    raw = np.fromfile(io_dir / "data/pixel_values.raw", dtype=np.uint16)
    expected = torch.tensor([1.0, -2.5], dtype=torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    np.testing.assert_array_equal(raw, expected)


@pytest.mark.cpu_only
def test_compile_runner_bundle_uses_specialization_num_logits_to_keep(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_compile_runner_bundle

    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "seq_len"])
    num_logits = helper.make_tensor_value_info("num_logits_to_keep", TensorProto.INT64, ["num_logits_to_keep", 1])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", "num_logits_to_keep", 4])
    onnx_path = tmp_path / "dflash.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "dflash", [input_ids, num_logits], [logits])), onnx_path)

    io_dir = write_compile_runner_bundle(
        onnx_path=onnx_path,
        compile_dir=tmp_path,
        dummy_inputs={"input_ids": np.zeros((1, 8), dtype=np.int64)},
        specialization={"name": "Prefill", "symbols": {"batch_size": 1, "seq_len": 8, "num_logits_to_keep": 6}},
        bundle_name="prefill",
    )

    inputs = {
        entry["map-to"]: entry
        for entry in json.loads((io_dir / "aic_batch_io.json").read_text())["IO-files"][0]
        if entry["io-direction"] == "in"
    }
    assert inputs["num_logits_to_keep"]["dims"] == [6, 1]
    np.testing.assert_array_equal(
        np.fromfile(io_dir / "data/num_logits_to_keep.raw", dtype=np.int64), np.arange(6, dtype=np.int64)
    )


@pytest.mark.cpu_only
def test_compile_runner_bundle_creates_graph_derived_sampler_inputs(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_compile_runner_bundle
    from QEfficient.utils.constants import Constants

    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "seq_len"])
    sampler_inputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch_size", 1])
        for name in Constants.SAMPLER_OPS - {"random_numbers"}
    ]
    sampler_inputs.append(helper.make_tensor_value_info("random_numbers", TensorProto.FLOAT, ["batch_size", 4]))
    sampler_inputs.append(
        helper.make_tensor_value_info("last_accepted_output_tokens", TensorProto.INT64, ["batch_size", "seq_len"])
    )
    logits = helper.make_tensor_value_info("next_tokens", TensorProto.INT64, ["batch_size", 1])
    onnx_path = tmp_path / "sampler.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "sampler", [input_ids, *sampler_inputs], [logits])), onnx_path)

    io_dir = write_compile_runner_bundle(
        onnx_path=onnx_path,
        compile_dir=tmp_path,
        dummy_inputs={"input_ids": np.array([[3, 5, 7]], dtype=np.int64)},
        specialization={"batch_size": 1, "seq_len": 3},
        bundle_name="prefill",
    )

    inputs = {
        entry["map-to"]: entry
        for entry in json.loads((io_dir / "aic_batch_io.json").read_text())["IO-files"][0]
        if entry["io-direction"] == "in"
    }
    assert Constants.SAMPLER_INPUTS <= inputs.keys()
    assert inputs["random_numbers"]["dims"] == [1, 4]
    assert inputs["last_accepted_output_tokens"]["dims"] == [1, 3]


@pytest.mark.cpu_only
def test_dual_qpc_compile_artifacts_write_vision_prefill_and_decode_bundles(tmp_path):
    from types import SimpleNamespace

    import onnx
    from onnx import TensorProto, helper

    from QEfficient.transformers.models.modeling_auto import _write_dual_qpc_compile_runner_bundles

    vision_input = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, ["grid_height", "grid_width"])
    vision_output = helper.make_tensor_value_info(
        "vision_features", TensorProto.FLOAT, ["vision_batch_size", "vision_size"]
    )
    vision_path = tmp_path / "vision.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "vision", [vision_input], [vision_output])), vision_path)
    vision_dir = tmp_path / "vision-qpc"
    vision_dir.mkdir()

    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch_size", "seq_len"])
    position_ids = helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["batch_size", "seq_len"])
    comp_ctx_lengths = helper.make_tensor_value_info("comp_ctx_lengths", TensorProto.INT64, ["comp_ctx_lengths"])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", "seq_len", 4])
    language_path = tmp_path / "language.onnx"
    onnx.save(
        helper.make_model(helper.make_graph([], "language", [input_ids, position_ids, comp_ctx_lengths], [logits])),
        language_path,
    )
    language_dir = tmp_path / "language-qpc"
    language_dir.mkdir()

    def get_dummy_inputs(**kwargs):
        specialization = kwargs["language_specialization"]
        batch_size = specialization["batch_size"]
        seq_len = specialization["seq_len"]
        return {
            "vision": {"pixel_values": np.zeros((6, 8), dtype=np.float32)},
            "lang": {
                "input_ids": np.zeros((batch_size, seq_len), dtype=np.int64),
                "position_ids": np.zeros((batch_size, seq_len), dtype=np.int64),
            },
        }

    model = SimpleNamespace(
        # The auto wrapper owns components, while the family implementation
        # owns get_dummy_inputs().  Keep this boundary in the fixture so a
        # wrapper-level lookup cannot mask a production AttributeError.
        model=SimpleNamespace(get_dummy_inputs=get_dummy_inputs),
        vision_model=SimpleNamespace(onnx_path=vision_path, compile_artifacts_path=vision_dir),
        lang_model=SimpleNamespace(onnx_path=language_path, compile_artifacts_path=language_dir),
    )
    specializations = {
        "vision": [
            {
                "name": "Vision",
                "symbols": {"grid_height": 6, "grid_width": 8, "vision_batch_size": 1, "vision_size": 3},
            }
        ],
        "lang": [
            {"name": "Prefill", "symbols": {"batch_size": 1, "seq_len": 4, "comp_ctx_lengths": 4}},
            {"name": "Decode", "symbols": {"batch_size": 1, "seq_len": 1, "comp_ctx_lengths": 1}},
        ],
    }

    _write_dual_qpc_compile_runner_bundles(
        model,
        specializations=specializations,
        skip_vision=False,
        skip_lang=False,
        continuous_batching=False,
        weight_free=False,
    )

    assert (vision_dir / "io" / "vision-0" / "aic_batch_io.json").is_file()
    assert (language_dir / "io" / "language-prefill-0" / "aic_batch_io.json").is_file()
    assert (language_dir / "io" / "language-decode-1" / "aic_batch_io.json").is_file()
    prefill_inputs = {
        entry["map-to"]
        for entry in json.loads((language_dir / "io" / "language-prefill-0" / "aic_batch_io.json").read_text())[
            "IO-files"
        ][0]
        if entry["io-direction"] == "in"
    }
    assert prefill_inputs == {"input_ids", "position_ids", "comp_ctx_lengths"}


@pytest.mark.cpu_only
@pytest.mark.parametrize("use_explicit_override", [False, True], ids=["prefill-only", "explicit-override"])
def test_dual_qpc_compile_artifact_bundles_use_compiled_language_specializations(monkeypatch, use_explicit_override):
    """Replay bundles must receive precisely the specializations sent to the QPC compiler."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import torch

    from QEfficient.transformers.models import modeling_auto

    vision_specialization = {"vision_batch_size": 1, "vision_size": 3}
    prefill_specialization = {"batch_size": 1, "seq_len": 4, "ctx_len": 32}
    decode_specialization = {"batch_size": 1, "seq_len": 1, "ctx_len": 32}
    explicit_specialization = {"batch_size": 2, "seq_len": 4, "ctx_len": 64}
    expected_language_specializations = [explicit_specialization] if use_explicit_override else [prefill_specialization]
    write_bundles = MagicMock()
    monkeypatch.setattr(modeling_auto, "_write_dual_qpc_compile_runner_bundles", write_bundles)

    family = SimpleNamespace(
        config=SimpleNamespace(model_type="test-vlm", torch_dtype=torch.float32),
        name_or_path="test-vlm",
        get_output_names=lambda **_: {"vision": [], "lang": []},
        get_specializations=lambda **_: (
            {"vision": [vision_specialization], "lang": [prefill_specialization, decode_specialization]},
            {"specializations": [explicit_specialization]} if use_explicit_override else {},
        ),
    )
    model = object.__new__(modeling_auto._QEffAutoModelForImageTextToTextDualQPC)
    model.model = family
    model.vision_model = SimpleNamespace(onnx_path="vision.onnx", _compile=MagicMock(return_value="vision.qpc"))
    model.lang_model = SimpleNamespace(onnx_path="language.onnx", _compile=MagicMock(return_value="language.qpc"))
    model.transform = MagicMock()
    model.dflash_tlm = False
    model.ccl_enabled = False
    model.continuous_batching = False
    model.comp_ctx_lengths_prefill = None
    model.comp_ctx_lengths_decode = None

    model.compile(
        vision_onnx_path="vision.onnx",
        lang_onnx_path="language.onnx",
        prefill_only=True,
        prefill_seq_len=4,
        ctx_len=32,
        artifacts=True,
    )

    assert model.lang_model._compile.call_args.kwargs["specializations"] == expected_language_specializations
    assert write_bundles.call_args.kwargs["specializations"] == {
        "vision": [vision_specialization],
        "lang": expected_language_specializations,
    }


@pytest.mark.cpu_only
def test_single_qpc_compile_artifacts_uses_non_continuous_runner_inputs(monkeypatch):
    """Single-QPC artifact compilation must not require an unsupported wrapper attribute."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    import torch

    from QEfficient.transformers.models import modeling_auto

    specializations = [{"batch_size": 1, "seq_len": 4, "ctx_len": 32}]
    write_bundles = MagicMock()
    monkeypatch.setattr(modeling_auto, "_write_single_qpc_compile_runner_bundles", write_bundles)
    family = SimpleNamespace(
        config=SimpleNamespace(torch_dtype=torch.float32),
        name_or_path="test-vlm",
        get_output_names=lambda: [],
        get_specializations=lambda **_: (specializations, {}),
    )
    model = object.__new__(modeling_auto._QEFFAutoModelForImageTextToTextSingleQPC)
    model.model = family
    model._compile = MagicMock(return_value="model.qpc")
    model.ccl_enabled = False
    model.comp_ctx_lengths_prefill = None
    model.comp_ctx_lengths_decode = None

    assert model.compile(onnx_path="model.onnx", prefill_seq_len=4, ctx_len=32, artifacts=True) == "model.qpc"
    assert write_bundles.call_args.kwargs["continuous_batching"] is False


@pytest.mark.cpu_only
def test_graph_input_filter_selects_model_specific_vision_metadata(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.generation_helpers import RunnerMetadata, _filter_graph_inputs

    pixel_values = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 2, 2])
    image_grid_thw = helper.make_tensor_value_info("image_grid_thw", TensorProto.INT64, [1, 3])
    graph = helper.make_graph([], "vision_inputs", [pixel_values, image_grid_thw], [pixel_values, image_grid_thw])
    onnx_path = tmp_path / "vision.onnx"
    onnx.save(helper.make_model(graph), onnx_path)

    runner_metadata = RunnerMetadata.from_paths(onnx_path, tmp_path)

    inputs = _filter_graph_inputs(
        runner_metadata,
        {"pixel_values": np.ones((1, 3, 2, 2), dtype=np.float32)},
        {"image_grid_thw": np.array([[1, 2, 2]]), "input_ids": np.array([[1]])},
    )

    assert set(inputs) == {"pixel_values", "image_grid_thw"}
    np.testing.assert_array_equal(inputs["image_grid_thw"], [[1, 2, 2]])


@pytest.mark.cpu_only
def test_cross_qpc_output_shapes_follow_language_input_contract(tmp_path):

    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.generation_helpers import RunnerMetadata, _cross_qpc_output_shapes

    vision_output = helper.make_tensor_value_info(
        "bridge_features", TensorProto.FLOAT, ["vision_batch_size", "vision_size", 8]
    )
    vision_path = tmp_path / "vision.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "vision", [], [vision_output])), vision_path)

    language_input = helper.make_tensor_value_info(
        "bridge_features", TensorProto.FLOAT, ["vision_batch_size", "vision_size", 8]
    )
    language_path = tmp_path / "language.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "language", [language_input], [language_input])), language_path)
    vision_compile_dir = tmp_path / "vision-qpc"
    vision_compile_dir.mkdir()
    lang_compile_dir = tmp_path / "lang-qpc"
    lang_compile_dir.mkdir()
    (lang_compile_dir / "specializations.json").write_text(
        json.dumps(
            {
                "specializations": [
                    {
                        "name": "Prefill",
                        "symbols": {
                            "batch_size": "1",
                            "seq_len": "128",
                            "ctx_len": "3000",
                            "vision_batch_size": "1",
                            "vision_size": "187",
                        },
                    }
                ]
            }
        )
    )
    vision_metadata = RunnerMetadata.from_paths(vision_path, vision_compile_dir)
    language_metadata = RunnerMetadata.from_paths(language_path, lang_compile_dir)
    assert _cross_qpc_output_shapes(
        {"vision_batch_size": 1, "vision_size": 187},
        {"batch_size": 1, "vision_batch_size": 1, "vision_size": 187},
        vision_metadata,
        language_metadata,
    ) == {"bridge_features": [1, 187, 8]}


@pytest.mark.cpu_only
def test_cross_qpc_output_shapes_use_language_contract_for_opaque_vision_axes(tmp_path):

    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.generation_helpers import RunnerMetadata, _cross_qpc_output_shapes

    vision_output = helper.make_tensor_value_info("bridge_features", TensorProto.FLOAT, ["opaque_axis", 8])
    vision_path = tmp_path / "vision.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "vision", [], [vision_output])), vision_path)
    language_input = helper.make_tensor_value_info("bridge_features", TensorProto.FLOAT, ["vision_size", 8])
    language_path = tmp_path / "language.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "language", [language_input], [language_input])), language_path)

    vision_dir = tmp_path / "vision-qpc"
    language_dir = tmp_path / "language-qpc"
    vision_dir.mkdir()
    language_dir.mkdir()
    assert _cross_qpc_output_shapes(
        {"vision_batch_size": 1},
        {"vision_size": 187},
        RunnerMetadata.from_paths(vision_path, vision_dir),
        RunnerMetadata.from_paths(language_path, language_dir),
    ) == {"bridge_features": [187, 8]}


@pytest.mark.cpu_only
def test_cross_qpc_output_shapes_reject_mismatched_component_specializations(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.generation_helpers import RunnerMetadata, _cross_qpc_output_shapes

    bridge_features = helper.make_tensor_value_info("bridge_features", TensorProto.FLOAT, ["vision_size", 8])
    vision_path = tmp_path / "vision.onnx"
    language_path = tmp_path / "language.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "vision", [], [bridge_features])), vision_path)
    onnx.save(helper.make_model(helper.make_graph([], "language", [bridge_features], [bridge_features])), language_path)

    with pytest.raises(ValueError, match="incompatible vision output dimension 187 and language input dimension 784"):
        _cross_qpc_output_shapes(
            {"vision_size": 187},
            {"vision_size": 784},
            RunnerMetadata.from_paths(vision_path, tmp_path),
            RunnerMetadata.from_paths(language_path, tmp_path),
        )


@pytest.mark.cpu_only
def test_causal_lm_runner_bundle_uses_live_prefill_preparation(tmp_path):
    from types import SimpleNamespace

    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_causal_lm_runner_bundle

    class FakeTokenizer:
        padding_side = "left"
        pad_token_id = None
        eos_token_id = 0

        def __call__(self, prompt, return_tensors, padding, max_length=None):
            del return_tensors
            prompts = prompt if isinstance(prompt, list) else [prompt]
            input_ids = np.array([[5 + index, 6 + index, 7 + index] for index, _ in enumerate(prompts)], dtype=np.int64)
            attention_mask = np.ones_like(input_ids)
            if padding == "max_length":
                pad_width = max_length - input_ids.shape[1]
                input_ids = np.pad(input_ids, ((0, 0), (0, pad_width)))
                attention_mask = np.pad(attention_mask, ((0, 0), (0, pad_width)))
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 4])
    position_ids = helper.make_tensor_value_info("position_ids", TensorProto.INT64, [1, 4])
    past_key = helper.make_tensor_value_info("past_key.0", TensorProto.FLOAT, [1, 2, 8, 4])
    batch_index = helper.make_tensor_value_info("batch_index", TensorProto.INT64, [1, 1])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 10])
    retained_key = helper.make_tensor_value_info("past_key.0_RetainedState", TensorProto.FLOAT, [1, 2, 8, 4])
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["past_key.0"], ["past_key.0_RetainedState"]),
            helper.make_node(
                "Constant", [], ["logits"], value=helper.make_tensor("value", TensorProto.FLOAT, [1, 1, 10], [0.0] * 10)
            ),
        ],
        "causal_runner",
        [input_ids, position_ids, past_key, batch_index],
        [logits, retained_key],
    )
    onnx_path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph), onnx_path)
    compile_dir = tmp_path / "qpc-hash"
    compile_dir.mkdir()
    (compile_dir / "specializations.json").write_text(
        json.dumps({"specializations": [{"batch_size": 1, "full_batch_size": 4, "seq_len": 4, "ctx_len": 8}]})
    )
    qeff_model = SimpleNamespace(
        qpc_path=None,
        compile_artifacts_path=compile_dir,
        onnx_path=onnx_path,
        model=SimpleNamespace(config=SimpleNamespace(n_head=2, n_embd=8)),
    )

    tokenizer = FakeTokenizer()
    io_dir = write_causal_lm_runner_bundle(model=qeff_model, tokenizer=tokenizer, prompts=["hello"])

    entries = json.loads((io_dir / "aic_batch_io.json").read_text())["IO-files"][0]
    assert tokenizer.padding_side == "right"
    assert tokenizer.pad_token_id == tokenizer.eos_token_id
    assert [entry["map-to"] for entry in entries] == ["input_ids", "position_ids", "batch_index", "logits"]
    assert np.fromfile(io_dir / "data/input_ids.raw", dtype=np.int64).tolist() == [5, 6, 7, 0]
    assert np.fromfile(io_dir / "data/position_ids.raw", dtype=np.int64).tolist() == [0, 1, 2, -1]
    assert np.fromfile(io_dir / "data/batch_index.raw", dtype=np.int64).tolist() == [0]


@pytest.mark.cpu_only
def test_causal_lm_runner_bundle_matches_compiled_batch_size(tmp_path):
    from types import SimpleNamespace

    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_causal_lm_runner_bundle

    class FakeTokenizer:
        padding_side = "right"
        pad_token_id = 0
        eos_token_id = 0

        def __call__(self, prompt, return_tensors, padding, max_length=None):
            del return_tensors
            prompts = prompt if isinstance(prompt, list) else [prompt]
            input_ids = np.array([[index + 1, index + 2] for index, _ in enumerate(prompts)], dtype=np.int64)
            attention_mask = np.ones_like(input_ids)
            if padding == "max_length":
                pad_width = max_length - input_ids.shape[1]
                input_ids = np.pad(input_ids, ((0, 0), (0, pad_width)))
                attention_mask = np.pad(attention_mask, ((0, 0), (0, pad_width)))
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [2, 4])
    position_ids = helper.make_tensor_value_info("position_ids", TensorProto.INT64, [2, 4])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [2, 1, 10])
    graph = helper.make_graph([], "causal_runner_bs2", [input_ids, position_ids], [logits])
    onnx_path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph), onnx_path)
    compile_dir = tmp_path / "qpc-hash"
    compile_dir.mkdir()
    (compile_dir / "specializations.json").write_text(
        json.dumps({"specializations": [{"batch_size": 2, "seq_len": 4, "ctx_len": 8}]})
    )
    qeff_model = SimpleNamespace(
        qpc_path=None,
        compile_artifacts_path=compile_dir,
        onnx_path=onnx_path,
        model=SimpleNamespace(config=SimpleNamespace(n_head=2, n_embd=8)),
    )

    io_dir = write_causal_lm_runner_bundle(model=qeff_model, tokenizer=FakeTokenizer(), prompts=["hello"])

    entries = json.loads((io_dir / "aic_batch_io.json").read_text())["IO-files"][0]
    input_dims = {entry["map-to"]: entry["dims"] for entry in entries if entry["io-direction"] == "in"}
    assert input_dims["input_ids"] == [2, 4]
    assert input_dims["position_ids"] == [2, 4]
    assert np.fromfile(io_dir / "data/input_ids.raw", dtype=np.int64).tolist() == [1, 2, 0, 0, 2, 3, 0, 0]
    assert np.fromfile(io_dir / "data/position_ids.raw", dtype=np.int64).tolist() == [0, 1, -1, -1, 0, 1, -1, -1]


@pytest.mark.cpu_only
def test_vlm_prefill_slice_ignores_ragged_past_key_values(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.generation_helpers import RunnerMetadata, _slice_vlm_prefill_inputs

    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "seq_len"])
    position_ids = helper.make_tensor_value_info("position_ids", TensorProto.INT64, [1, "seq_len"])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, "seq_len", 4])
    onnx_path = tmp_path / "language.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "language", [input_ids, position_ids], [logits])), onnx_path)

    ragged_past_key_values = (
        (np.zeros((1, 2, 4, 8), dtype=np.float32), np.zeros((1, 2, 4, 8), dtype=np.float32)),
        (np.zeros((1, 2, 1, 8), dtype=np.float32),),
    )
    with pytest.raises(ValueError):
        np.asarray(ragged_past_key_values)

    host_inputs = _slice_vlm_prefill_inputs(
        {
            "input_ids": np.array([[1, 2, 3, 4]], dtype=np.int64),
            "position_ids": np.array([[0, 1, 2, 3]], dtype=np.int64),
            "past_key_values": ragged_past_key_values,
        },
        prefill_seq_len=2,
        language_metadata=RunnerMetadata.from_paths(onnx_path, tmp_path),
    )

    assert set(host_inputs) == {"input_ids", "position_ids"}
    np.testing.assert_array_equal(host_inputs["input_ids"], np.array([[1, 2]], dtype=np.int64))
    np.testing.assert_array_equal(host_inputs["position_ids"], np.array([[0, 1]], dtype=np.int64))


@pytest.mark.cpu_only
def test_causal_lm_runner_bundle_supports_decode_only_specialization(tmp_path):
    from types import SimpleNamespace

    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_causal_lm_runner_bundle

    class FakeTokenizer:
        padding_side = "right"
        pad_token_id = 0
        eos_token_id = 0

        def __call__(self, prompt, return_tensors, padding, max_length=None):
            del prompt, return_tensors
            input_ids = np.array([[7]], dtype=np.int64)
            attention_mask = np.ones_like(input_ids)
            if padding == "max_length":
                assert max_length == 1
            return {"input_ids": input_ids, "attention_mask": attention_mask}

    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 1])
    position_ids = helper.make_tensor_value_info("position_ids", TensorProto.INT64, [1, 1])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 10])
    onnx_path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "causal_decode", [input_ids, position_ids], [logits])), onnx_path)
    compile_dir = tmp_path / "qpc-hash"
    compile_dir.mkdir()
    (compile_dir / "specializations.json").write_text(
        json.dumps(
            {
                "specializations": [
                    {"name": "Decode", "symbols": {"batch_size": 1, "seq_len": 1, "ctx_len": 8}},
                ]
            }
        )
    )
    qeff_model = SimpleNamespace(
        qpc_path=None,
        compile_artifacts_path=compile_dir,
        onnx_path=onnx_path,
        model=SimpleNamespace(config=SimpleNamespace(n_head=2, n_embd=8)),
    )

    io_dir = write_causal_lm_runner_bundle(model=qeff_model, tokenizer=FakeTokenizer(), prompts=["hello"])

    entries = json.loads((io_dir / "aic_batch_io.json").read_text())["IO-files"][0]
    input_dims = {entry["map-to"]: entry["dims"] for entry in entries if entry["io-direction"] == "in"}
    assert input_dims == {"input_ids": [1, 1], "position_ids": [1, 1]}
    assert np.fromfile(io_dir / "data/input_ids.raw", dtype=np.int64).tolist() == [7]


@pytest.mark.cpu_only
def test_single_qpc_vlm_runner_bundle_matches_compiled_batch_size(tmp_path):
    from types import SimpleNamespace

    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_single_qpc_vlm_runner_bundle

    handler_kwargs = {}

    class FakeVisionHandler:
        def __init__(self, *args, **kwargs):
            del args
            handler_kwargs.update(kwargs)

        def prepare_processor_inputs(self, image, prompt, prefill_seq_len):
            del image, prompt
            return (
                {"pixel_values": np.array([[11.0, 12.0, 13.0]], dtype=np.float32)},
                {
                    "input_ids": np.array([[1, 2, 0, 0]], dtype=np.int64)[:, :prefill_seq_len],
                    "position_ids": np.array([[0, 1, -1, -1]], dtype=np.int64)[:, :prefill_seq_len],
                    "image_idx": np.array([[0]], dtype=np.int64),
                },
                1,
            )

    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [2, 4])
    position_ids = helper.make_tensor_value_info("position_ids", TensorProto.INT64, [2, 4])
    image_idx = helper.make_tensor_value_info("image_idx", TensorProto.INT64, [2, 1])
    pixel_values = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [2, 3])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [2, 1, 10])
    graph = helper.make_graph([], "single_qpc_vlm_bs2", [input_ids, position_ids, image_idx, pixel_values], [logits])
    onnx_path = tmp_path / "vlm.onnx"
    onnx.save(helper.make_model(graph), onnx_path)
    compile_dir = tmp_path / "qpc-hash"
    compile_dir.mkdir()
    (compile_dir / "custom_io.yaml").write_text("- IOName: pixel_values\n  Precision: float16\n")
    (compile_dir / "specializations.json").write_text(
        json.dumps({"specializations": [{"batch_size": 2, "seq_len": 4, "ctx_len": 8}]})
    )
    qeff_model = SimpleNamespace(
        qpc_path=None,
        compile_artifacts_path=compile_dir,
        onnx_path=onnx_path,
        model=SimpleNamespace(config=SimpleNamespace(model_type="fake_vlm")),
    )

    with patch("QEfficient.generation.embedding_handler.VisionHandler", FakeVisionHandler):
        io_dir = write_single_qpc_vlm_runner_bundle(
            model=qeff_model,
            processor=MagicMock(),
            images=["image"],
            prompts=["prompt"],
            image_height=448,
            image_width=896,
        )

    assert handler_kwargs["image_height"] == 448
    assert handler_kwargs["image_width"] == 896

    entries = json.loads((io_dir / "aic_batch_io.json").read_text())["IO-files"][0]
    input_entries = {entry["map-to"]: entry for entry in entries if entry["io-direction"] == "in"}
    input_dims = {name: entry["dims"] for name, entry in input_entries.items()}
    assert input_dims["input_ids"] == [2, 4]
    assert input_dims["position_ids"] == [2, 4]
    assert input_dims["image_idx"] == [2, 1]
    assert input_dims["pixel_values"] == [2, 3]
    assert input_entries["pixel_values"]["elem-size"] == 2
    assert input_entries["input_ids"]["elem-size"] == 8
    assert np.fromfile(io_dir / "data/input_ids.raw", dtype=np.int64).tolist() == [1, 2, 0, 0, 1, 2, 0, 0]
    assert np.fromfile(io_dir / "data/pixel_values.raw", dtype=np.float16).tolist() == [11.0, 12.0, 13.0] * 2


@pytest.mark.cpu_only
def test_vlm_runner_bundle_rejects_incomplete_image_geometry(tmp_path):
    from QEfficient.generation.runner_io import write_single_qpc_vlm_runner_bundle

    qeff_model = SimpleNamespace(
        qpc_path=None,
        compile_artifacts_path=tmp_path,
        onnx_path=tmp_path / "unused.onnx",
    )

    with pytest.raises(ValueError, match="provided together"):
        write_single_qpc_vlm_runner_bundle(
            model=qeff_model,
            processor=MagicMock(),
            images=["image"],
            prompts=["prompt"],
            image_height=448,
        )


@pytest.mark.cpu_only
def test_dual_qpc_language_artifact_processes_images_before_placeholders(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_dual_qpc_vlm_runner_bundle

    handler_kwargs = {}
    processed = []

    class FakeVisionHandler:
        def __init__(self, *args, **kwargs):
            del args
            handler_kwargs.update(kwargs)

        def prepare_processor_inputs(self, image, prompt, prefill_seq_len):
            processed.append((image, prompt, prefill_seq_len))
            return (
                {"pixel_values": np.array([[1.0]], dtype=np.float32)},
                {
                    "input_ids": np.array([[1, 2]], dtype=np.int64),
                    "position_ids": np.array([[0, 1]], dtype=np.int64),
                },
                1,
            )

    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 2])
    position_ids = helper.make_tensor_value_info("position_ids", TensorProto.INT64, [1, 2])
    vision_embeds = helper.make_tensor_value_info("vision_embeds", TensorProto.FLOAT, [1, 2, 3])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 3])
    onnx_path = tmp_path / "lang.onnx"
    onnx.save(
        helper.make_model(helper.make_graph([], "dual_qpc_lang", [input_ids, position_ids, vision_embeds], [logits])),
        onnx_path,
    )
    compile_dir = tmp_path / "lang-qpc"
    compile_dir.mkdir()
    (compile_dir / "specializations.json").write_text(
        json.dumps({"specializations": [{"batch_size": 1, "seq_len": 2, "ctx_len": 8}]})
    )
    lang_model = SimpleNamespace(
        qpc_path=None,
        compile_artifacts_path=compile_dir,
        onnx_path=onnx_path,
        model=SimpleNamespace(config=SimpleNamespace()),
    )
    vision_output = helper.make_tensor_value_info("vision_embeds", TensorProto.FLOAT, [1, 2, 3])
    vision_path = tmp_path / "vision.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "dual_qpc_vision", [], [vision_output])), vision_path)
    vision_compile_dir = tmp_path / "vision-qpc"
    vision_compile_dir.mkdir()
    (vision_compile_dir / "specializations.json").write_text(
        json.dumps({"specializations": [{"name": "Vision", "symbols": {}}]})
    )
    model = SimpleNamespace(
        lang_model=lang_model,
        vision_model=SimpleNamespace(qpc_path=None, compile_artifacts_path=vision_compile_dir, onnx_path=vision_path),
    )

    with patch("QEfficient.generation.embedding_handler.VisionHandler", FakeVisionHandler):
        io_dir = write_dual_qpc_vlm_runner_bundle(
            model=model,
            processor=MagicMock(),
            images=["real-image"],
            prompts=["describe it"],
            skip_vision=True,
            skip_lang=False,
            image_height=448,
            image_width=896,
        )

    assert processed == [("real-image", "describe it", 2)]
    assert handler_kwargs["image_height"] == 448
    assert handler_kwargs["image_width"] == 896
    inputs = {
        entry["map-to"]
        for entry in json.loads((io_dir / "aic_batch_io.json").read_text())["IO-files"][0]
        if entry["io-direction"] == "in"
    }
    assert {"input_ids", "position_ids", "vision_embeds"} <= inputs


@pytest.mark.cpu_only
def test_specialization_selectors_use_named_and_graph_derived_symbols(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.generation_helpers import (
        RunnerMetadata,
        select_decode_specialization,
        select_prefill_specialization,
        select_vision_specialization,
    )

    pixel_values = helper.make_tensor_value_info("pixels", TensorProto.FLOAT, ["grid_height", "grid_width"])
    image_grid = helper.make_tensor_value_info(
        "grid", TensorProto.INT64, ["vision_batch_size", "time", "grid_h", "grid_w"]
    )
    ccl = helper.make_tensor_value_info("ccl", TensorProto.INT64, ["comp_ctx_lengths"])
    onnx_path = tmp_path / "model.onnx"
    onnx.save(
        helper.make_model(helper.make_graph([], "selectors", [pixel_values, image_grid, ccl], [pixel_values])),
        onnx_path,
    )
    (tmp_path / "specializations.json").write_text(
        json.dumps(
            {
                "specializations": [
                    {
                        "name": "Vision_0",
                        "symbols": {
                            "vision_batch_size": "1",
                            "grid_height": "16",
                            "grid_width": "12",
                            "time": "1",
                            "grid_h": "4",
                            "grid_w": "3",
                        },
                    },
                    {
                        "name": "Vision_1",
                        "symbols": {
                            "vision_batch_size": "1",
                            "grid_height": "24",
                            "grid_width": "12",
                            "time": "1",
                            "grid_h": "6",
                            "grid_w": "3",
                        },
                    },
                    {"name": "Prefill_0", "symbols": {"seq_len": "4", "comp_ctx_lengths": "32"}},
                    {"name": "Prefill_1", "symbols": {"seq_len": "4", "comp_ctx_lengths": "64"}},
                    {"name": "Decode_0", "symbols": {"seq_len": "2", "comp_ctx_lengths": "64"}},
                ]
            }
        )
    )
    metadata = RunnerMetadata.from_paths(onnx_path, tmp_path)

    assert (
        select_vision_specialization(
            tmp_path,
            metadata,
            {"pixels": np.zeros((24, 12), dtype=np.float32), "grid": np.zeros((1, 1, 6, 3), dtype=np.int64)},
        )["grid_height"]
        == 24
    )
    assert (
        select_prefill_specialization(tmp_path, runner_metadata=metadata, inputs={"ccl": np.zeros(64, dtype=np.int64)})[
            "comp_ctx_lengths"
        ]
        == 64
    )
    assert select_decode_specialization(tmp_path)["seq_len"] == 2


@pytest.mark.cpu_only
def test_causal_artifact_specialization_prefers_prefill_and_supports_decode_only(tmp_path):
    from QEfficient.generation.generation_helpers import select_causal_artifact_specialization

    specializations_path = tmp_path / "specializations.json"
    specializations_path.write_text(
        json.dumps(
            {
                "specializations": [
                    {"name": "Decode", "symbols": {"batch_size": 1, "seq_len": 1, "ctx_len": 32}},
                    {"name": "Prefill", "symbols": {"batch_size": 1, "seq_len": 8, "ctx_len": 32}},
                ]
            }
        )
    )
    assert select_causal_artifact_specialization(tmp_path)["seq_len"] == 8

    specializations_path.write_text(
        json.dumps(
            {
                "specializations": [
                    {"name": "Decode", "symbols": {"batch_size": 2, "seq_len": 1, "ctx_len": 64}},
                ]
            }
        )
    )
    assert select_causal_artifact_specialization(tmp_path) == {"batch_size": 2, "seq_len": 1, "ctx_len": 64}

    specializations_path.write_text(json.dumps({"specializations": [{"batch_size": 1, "seq_len": 0}]}))
    with pytest.raises(ValueError, match="No decode specialization found"):
        select_causal_artifact_specialization(tmp_path)


@pytest.mark.cpu_only
def test_vision_specialization_selector_rejects_missing_or_ambiguous_matches(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.generation_helpers import RunnerMetadata, select_vision_specialization

    pixels = helper.make_tensor_value_info("pixels", TensorProto.FLOAT, ["grid_height", "grid_width"])
    onnx_path = tmp_path / "vision.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "vision", [pixels], [pixels])), onnx_path)
    metadata = RunnerMetadata.from_paths(onnx_path, tmp_path)
    (tmp_path / "specializations.json").write_text(
        json.dumps(
            {
                "specializations": [
                    {"vision_batch_size": "1", "grid_height": "16", "grid_width": "12"},
                    {"vision_batch_size": "2", "grid_height": "16", "grid_width": "12"},
                ]
            }
        )
    )

    with pytest.raises(ValueError, match="Expected exactly one vision specialization"):
        select_vision_specialization(tmp_path, metadata, {"pixels": np.zeros((16, 12), dtype=np.float32)})
    with pytest.raises(ValueError, match="No vision specialization matches"):
        select_vision_specialization(tmp_path, metadata, {"pixels": np.zeros((32, 12), dtype=np.float32)})


@pytest.mark.cpu_only
def test_dual_qpc_vision_artifact_uses_strict_matching_vision_specialization(tmp_path):
    from types import SimpleNamespace

    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_dual_qpc_vlm_runner_bundle

    class FakeVisionHandler:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def prepare_processor_inputs(self, image, prompt, prefill_seq_len):
            del image, prompt
            assert prefill_seq_len == 4
            return (
                {
                    "pixels": np.ones((24, 12), dtype=np.float32),
                    "grid": np.ones((1, 1, 6, 3), dtype=np.int64),
                },
                {"input_ids": np.ones((1, 4), dtype=np.int64)},
                1,
            )

    pixels = helper.make_tensor_value_info("pixels", TensorProto.FLOAT, ["grid_height", "grid_width"])
    grid = helper.make_tensor_value_info("grid", TensorProto.INT64, ["vision_batch_size", "time", "grid_h", "grid_w"])
    features = helper.make_tensor_value_info("features", TensorProto.FLOAT, ["vision_batch_size", "vision_size", 3])
    vision_path = tmp_path / "vision.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "vision", [pixels, grid], [features])), vision_path)
    vision_dir = tmp_path / "vision-qpc"
    vision_dir.mkdir()
    (vision_dir / "specializations.json").write_text(
        json.dumps(
            {
                "specializations": [
                    {
                        "name": "Vision",
                        "symbols": {
                            "vision_batch_size": "1",
                            "grid_height": "16",
                            "grid_width": "12",
                            "time": "1",
                            "grid_h": "4",
                            "grid_w": "3",
                            "vision_size": "4",
                        },
                    },
                    {
                        "name": "Vision",
                        "symbols": {
                            "vision_batch_size": "1",
                            "grid_height": "24",
                            "grid_width": "12",
                            "time": "1",
                            "grid_h": "6",
                            "grid_w": "3",
                            "vision_size": "6",
                        },
                    },
                ]
            }
        )
    )
    language_features = helper.make_tensor_value_info(
        "features", TensorProto.FLOAT, ["vision_batch_size", "vision_size", 3]
    )
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 3])
    language_path = tmp_path / "language.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "language", [language_features], [logits])), language_path)
    language_dir = tmp_path / "language-qpc"
    language_dir.mkdir()
    (language_dir / "specializations.json").write_text(
        json.dumps({"specializations": [{"name": "Prefill", "symbols": {"batch_size": "1", "seq_len": "4"}}]})
    )
    model = SimpleNamespace(
        vision_model=SimpleNamespace(qpc_path=None, compile_artifacts_path=vision_dir, onnx_path=vision_path),
        lang_model=SimpleNamespace(qpc_path=None, compile_artifacts_path=language_dir, onnx_path=language_path),
    )

    with patch("QEfficient.generation.embedding_handler.VisionHandler", FakeVisionHandler):
        io_dir = write_dual_qpc_vlm_runner_bundle(
            model=model,
            processor=MagicMock(),
            images=["image"],
            prompts=["prompt"],
            skip_vision=False,
            skip_lang=True,
        )

    entries = json.loads((io_dir / "aic_batch_io.json").read_text())["IO-files"][0]
    assert next(entry for entry in entries if entry["map-to"] == "features")["dims"] == [1, 6, 3]


@pytest.mark.cpu_only
def test_dual_qpc_vision_artifact_does_not_require_language_workspace(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_dual_qpc_vlm_runner_bundle

    class FakeVisionHandler:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def prepare_processor_inputs(self, image, prompt, prefill_seq_len):
            del image, prompt
            assert prefill_seq_len == constants.ONNX_EXPORT_EXAMPLE_SEQ_LEN
            return (
                {
                    "pixels": np.ones((24, 12), dtype=np.float32),
                    "grid": np.ones((1, 1, 6, 3), dtype=np.int64),
                },
                {"input_ids": np.ones((1, prefill_seq_len), dtype=np.int64)},
                1,
            )

    pixels = helper.make_tensor_value_info("pixels", TensorProto.FLOAT, ["grid_height", "grid_width"])
    grid = helper.make_tensor_value_info("grid", TensorProto.INT64, ["vision_batch_size", "time", "grid_h", "grid_w"])
    features = helper.make_tensor_value_info("features", TensorProto.FLOAT, ["vision_batch_size", "vision_size", 3])
    vision_path = tmp_path / "vision.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "vision", [pixels, grid], [features])), vision_path)
    vision_dir = tmp_path / "vision-qpc"
    vision_dir.mkdir()
    (vision_dir / "specializations.json").write_text(
        json.dumps(
            {
                "specializations": [
                    {
                        "name": "Vision",
                        "symbols": {
                            "vision_batch_size": "1",
                            "grid_height": "24",
                            "grid_width": "12",
                            "time": "1",
                            "grid_h": "6",
                            "grid_w": "3",
                            "vision_size": "6",
                        },
                    }
                ]
            }
        )
    )
    model = SimpleNamespace(
        vision_model=SimpleNamespace(qpc_path=None, compile_artifacts_path=vision_dir, onnx_path=vision_path),
        lang_model=SimpleNamespace(qpc_path=None, compile_artifacts_path=None, onnx_path=tmp_path / "missing.onnx"),
    )

    with patch("QEfficient.generation.embedding_handler.VisionHandler", FakeVisionHandler):
        io_dir = write_dual_qpc_vlm_runner_bundle(
            model=model,
            processor=MagicMock(),
            images=["image"],
            prompts=["prompt"],
            skip_vision=False,
            skip_lang=True,
        )

    assert (io_dir / "aic_batch_io.json").is_file()


@pytest.mark.cpu_only
def test_dual_qpc_language_artifact_rejects_cross_qpc_shape_mismatch(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_dual_qpc_vlm_runner_bundle

    class FakeVisionHandler:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def prepare_processor_inputs(self, image, prompt, prefill_seq_len):
            del image, prompt, prefill_seq_len
            return {}, {"input_ids": np.ones((1, 2), dtype=np.int64)}, 1

    vision_features = helper.make_tensor_value_info("bridge_features", TensorProto.FLOAT, [1, 2, 3])
    vision_path = tmp_path / "vision.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "vision", [], [vision_features])), vision_path)
    vision_dir = tmp_path / "vision-qpc"
    vision_dir.mkdir()
    (vision_dir / "specializations.json").write_text(
        json.dumps({"specializations": [{"name": "Vision", "symbols": {}}]})
    )
    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 2])
    language_features = helper.make_tensor_value_info("bridge_features", TensorProto.FLOAT, [1, 3, 3])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 3])
    language_path = tmp_path / "language.onnx"
    onnx.save(
        helper.make_model(helper.make_graph([], "language", [input_ids, language_features], [logits])), language_path
    )
    language_dir = tmp_path / "language-qpc"
    language_dir.mkdir()
    (language_dir / "specializations.json").write_text(
        json.dumps({"specializations": [{"batch_size": 1, "seq_len": 2, "ctx_len": 8}]})
    )
    model = SimpleNamespace(
        vision_model=SimpleNamespace(qpc_path=None, compile_artifacts_path=vision_dir, onnx_path=vision_path),
        lang_model=SimpleNamespace(qpc_path=None, compile_artifacts_path=language_dir, onnx_path=language_path),
    )

    with (
        patch("QEfficient.generation.embedding_handler.VisionHandler", FakeVisionHandler),
        pytest.raises(ValueError, match="incompatible vision output dimension"),
    ):
        write_dual_qpc_vlm_runner_bundle(
            model=model,
            processor=MagicMock(),
            images=["image"],
            prompts=["prompt"],
            skip_vision=True,
            skip_lang=False,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("value", "error"),
    [
        (np.zeros((2, 4, 1), dtype=np.int64), "rank"),
        (np.zeros((1, 4), dtype=np.int64), "concrete ONNX"),
        (np.zeros((2, 3), dtype=np.int64), "specialization symbol"),
    ],
)
def test_runner_bundle_rejects_invalid_rank_and_dimensions(tmp_path, value, error):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_runner_io_bundle

    tokens = helper.make_tensor_value_info("tokens", TensorProto.INT64, [2, "seq_len"])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 1])
    onnx_path = tmp_path / "validation.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "validation", [tokens], [output])), onnx_path)

    with pytest.raises(ValueError, match=error):
        write_runner_io_bundle(
            onnx_path=onnx_path,
            compile_dir=tmp_path,
            specialization={"batch_size": 2, "seq_len": 4},
            host_inputs={"tokens": value},
        )


@pytest.mark.cpu_only
def test_cross_qpc_contract_rejects_incompatible_custom_io_storage(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.generation_helpers import RunnerMetadata, cross_qpc_tensors

    feature = helper.make_tensor_value_info("bridge_features", TensorProto.FLOAT, [1, 2, 3])
    vision_path = tmp_path / "vision.onnx"
    language_path = tmp_path / "language.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "vision", [], [feature])), vision_path)
    onnx.save(helper.make_model(helper.make_graph([], "language", [feature], [feature])), language_path)
    vision_dir = tmp_path / "vision"
    language_dir = tmp_path / "language"
    vision_dir.mkdir()
    language_dir.mkdir()
    (vision_dir / "custom_io.yaml").write_text("- IOName: bridge_features\n  Precision: float16\n")
    (language_dir / "custom_io.yaml").write_text("- IOName: bridge_features\n  Precision: bfloat16\n")

    with pytest.raises(ValueError, match="incompatible vision storage"):
        cross_qpc_tensors(
            RunnerMetadata.from_paths(vision_path, vision_dir), RunnerMetadata.from_paths(language_path, language_dir)
        )


@pytest.mark.cpu_only
def test_vlm_prefill_slicing_uses_graph_seq_len_symbols_not_input_names(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.generation_helpers import RunnerMetadata, _slice_vlm_prefill_inputs

    family_tokens = helper.make_tensor_value_info("family_tokens", TensorProto.INT64, ["batch_size", "seq_len"])
    family_mask = helper.make_tensor_value_info(
        "family_mask", TensorProto.INT64, ["batch_size", "seq_len", "feature_width"]
    )
    image_metadata = helper.make_tensor_value_info("image_metadata", TensorProto.INT64, ["batch_size", 3])
    onnx_path = tmp_path / "family.onnx"
    onnx.save(
        helper.make_model(
            helper.make_graph([], "family_language", [family_tokens, family_mask, image_metadata], [family_tokens])
        ),
        onnx_path,
    )
    metadata = RunnerMetadata.from_paths(onnx_path, tmp_path)

    sliced = _slice_vlm_prefill_inputs(
        {
            "family_tokens": np.ones((1, 8), dtype=np.int64),
            "family_mask": np.ones((1, 8, 2), dtype=np.int64),
            "image_metadata": np.ones((1, 3), dtype=np.int64),
        },
        prefill_seq_len=4,
        language_metadata=metadata,
    )

    assert sliced["family_tokens"].shape == (1, 4)
    assert sliced["family_mask"].shape == (1, 4, 2)
    assert sliced["image_metadata"].shape == (1, 3)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("precision", "value", "raw_dtype", "element_size"),
    [
        ("bfloat16", np.array([1.0, -2.5], dtype=np.float32), np.uint16, 2),
        ("float16", np.array([1.0, -2.5], dtype=np.float32), np.float16, 2),
        ("float32", np.array([1.0, -2.5], dtype=np.float16), np.float32, 4),
        ("int8", np.array([1, -2], dtype=np.int16), np.int8, 1),
        ("mxint8", np.array([1, -2], dtype=np.int16), np.int8, 1),
    ],
)
def test_runner_bundle_uses_custom_io_dtype_storage(tmp_path, precision, value, raw_dtype, element_size):
    import onnx
    import torch
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_runner_io_bundle

    graph_input = helper.make_tensor_value_info("processor_input", TensorProto.FLOAT, [2])
    graph_output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])
    onnx_path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "dtype_runner", [graph_input], [graph_output])), onnx_path)
    (tmp_path / "custom_io.yaml").write_text(f"- IOName: processor_input\n  Precision: {precision}\n")

    io_dir = write_runner_io_bundle(
        onnx_path=onnx_path,
        compile_dir=tmp_path,
        specialization={"batch_size": 1, "seq_len": 1},
        host_inputs={"processor_input": value},
    )

    entry = next(
        entry
        for entry in json.loads((io_dir / "aic_batch_io.json").read_text())["IO-files"][0]
        if entry["map-to"] == "processor_input"
    )
    assert entry["elem-size"] == element_size
    raw = np.fromfile(io_dir / "data/processor_input.raw", dtype=raw_dtype)
    if precision == "bfloat16":
        expected = torch.as_tensor(value).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
        np.testing.assert_array_equal(raw, expected)
    else:
        np.testing.assert_array_equal(raw, value.astype(raw_dtype))


@pytest.mark.cpu_only
def test_runner_bundle_falls_back_to_onnx_dtype_and_rejects_incompatible_processor_values(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_runner_io_bundle

    graph_input = helper.make_tensor_value_info("processor_input", TensorProto.INT8, [2])
    graph_output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])
    onnx_path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "dtype_runner", [graph_input], [graph_output])), onnx_path)

    with pytest.raises(ValueError, match="incompatible"):
        write_runner_io_bundle(
            onnx_path=onnx_path,
            compile_dir=tmp_path,
            specialization={"batch_size": 1, "seq_len": 1},
            host_inputs={"processor_input": np.array([1.5, 2.0], dtype=np.float32)},
        )
    io_dir = write_runner_io_bundle(
        onnx_path=onnx_path,
        compile_dir=tmp_path,
        specialization={"batch_size": 1, "seq_len": 1},
        host_inputs={"processor_input": np.array([1, -2], dtype=np.int16)},
    )
    np.testing.assert_array_equal(
        np.fromfile(io_dir / "data/processor_input.raw", dtype=np.int8),
        np.array([1, -2], dtype=np.int8),
    )


@pytest.mark.cpu_only
def test_runner_bundle_accepts_boolean_onnx_inputs(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    from QEfficient.generation.runner_io import write_runner_io_bundle

    token_bitmasks = helper.make_tensor_value_info("token_bitmasks", TensorProto.BOOL, [1, 4])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])
    onnx_path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(helper.make_graph([], "bool_runner", [token_bitmasks], [output])), onnx_path)

    io_dir = write_runner_io_bundle(
        onnx_path=onnx_path,
        compile_dir=tmp_path,
        specialization={"batch_size": 1},
        host_inputs={"token_bitmasks": np.array([[True, False, True, False]])},
    )

    np.testing.assert_array_equal(
        np.fromfile(io_dir / "data/token_bitmasks.raw", dtype=np.bool_), np.array([True, False, True, False])
    )
