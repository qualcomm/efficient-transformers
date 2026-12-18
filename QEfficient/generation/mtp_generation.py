# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

"""
MTP (multi-token prediction) speculative-decoding (SPD) generation for a Gemma4 target.

The target (TLM) is a Gemma4 model built with ``qaic_config={"mtp_tlm": True}`` and compiled with
``num_speculative_tokens=k``; the drafter (DLM) is its assistant (``QEFFAutoModelForMTPDraft``). Unlike DFlash,
the drafter has no KV cache of its own and drafts autoregressively: each draft step reads the target's last
full-attention and sliding-window KV (retained on the target QPC) plus the previous token's embedding and hidden
state. One drafter call runs all draft steps of an iteration on the device, and one TLM call verifies the block.

Model loading, session setup, image download and output rendering belong to the example front end under
``examples/performance/mtp``.
"""

import time
from collections.abc import Sequence

import numpy as np

from QEfficient.generation.cloud_infer import QAICInferenceSession, is_retained_state_name
from QEfficient.generation.dflash_generation import SpecDecodingMetrics

# Outputs whose second axis follows ``num_logits_to_keep``; their buffers are bound per call.
_TLM_PER_POSITION_OUTPUTS = ("logits", "on_device_sample", "target_hidden_states", "on_device_embedding")


def _binding_dims(session: QAICInferenceSession, name: str) -> tuple[int, ...]:
    return tuple(int(dim) for dim in session.bindings[session.binding_index_map[name]].dims)


def _binding_dtype(session: QAICInferenceSession, name: str) -> np.dtype:
    return session.aic_to_np_dtype_mapping[session.bindings[session.binding_index_map[name]].type]


def _tlm_input_lengths(session: QAICInferenceSession) -> dict[int, int]:
    """``num_logits_to_keep`` -> ``input_ids`` length of every compiled TLM specialization.

    The prefill specialization keeps one logit and the verification specialization keeps the whole block, so the
    number of kept logits identifies each of them even when both take the same number of tokens.
    """
    ids_index = session.binding_index_map["input_ids"]
    kept_index = session.binding_index_map["num_logits_to_keep"]
    shapes = [[dims for _, dims in shape] for shape in getattr(session, "allowed_shapes", ())]
    if not shapes:
        # Single-specialization QPCs report their fixed shape only in the bindings.
        shapes = [[binding.dims for binding in session.bindings]]
    return {int(shape[kept_index][0]): int(shape[ids_index][1]) for shape in shapes}


def _specialization_dims(session: QAICInferenceSession, num_logits: int, names: Sequence[str]) -> dict[str, tuple]:
    """Dims of ``names`` in the compiled specialization that keeps ``num_logits`` logits.

    Outputs with a symbolic axis (e.g. the hidden size after a GatherElements) do not carry their real shape in the
    session's default bindings, so it is read from the matching specialization instead.
    """
    kept_index = session.binding_index_map["num_logits_to_keep"]
    for shape in getattr(session, "allowed_shapes", ()):
        if int(shape[kept_index][1][0]) == num_logits:
            return {name: tuple(int(d) for d in shape[session.binding_index_map[name]][1]) for name in names}
    return {name: _binding_dims(session, name) for name in names}


def _check_shared_kv_bindings(
    tlm_session: QAICInferenceSession, dlm_session: QAICInferenceSession, kv_names: dict[str, str]
) -> None:
    """The drafter must take the target's retained KV byte for byte (same precision, packing and capacity).

    The buffers are handed over unconverted: an MXINT8 cache is a packed int8 layout that the host cannot convert, so
    both QPCs must be compiled with the same ``mxint8_kv_cache``, ``ctx_len``, ``prefill_seq_len`` and
    ``num_speculative_tokens``.
    """
    for dlm_name, tlm_name in kv_names.items():
        tlm_binding = tlm_session.bindings[tlm_session.binding_index_map[tlm_name]]
        dlm_binding = dlm_session.bindings[dlm_session.binding_index_map[dlm_name]]
        if tlm_binding.type != dlm_binding.type or tuple(tlm_binding.dims) != tuple(dlm_binding.dims):
            raise ValueError(
                f"Drafter input {dlm_name} (type {dlm_binding.type}, dims {list(dlm_binding.dims)}) does not match the "
                f"target's {tlm_name} (type {tlm_binding.type}, dims {list(tlm_binding.dims)}). Compile the drafter with "
                "the target's mxint8_kv_cache, ctx_len, prefill_seq_len and num_speculative_tokens."
            )


def _check_image_blocks(
    mm_ids: np.ndarray, chunk_size: int, vision_embeds: np.ndarray | None, vision_shape: tuple
) -> None:
    """Validate the image side of a prompt before anything runs.

    Gemma4 attends bidirectionally inside one contiguous image block, but the target prefills in chunks of
    ``chunk_size``: a block that straddles a chunk boundary would see only the part already in the cache and change the
    model's output silently. Each block must therefore lie in one chunk (compile the target with a larger
    ``prefill_seq_len``, or place the image earlier in the prompt). The vision features must also be supplied and
    cover every image token.
    """
    is_image = mm_ids[0] != 0
    if not is_image.any():
        return
    if vision_embeds is None:
        raise ValueError("The prompt has image tokens (mm_token_type_ids) but no vision_embeds were given.")
    num_image_tokens = int(is_image.sum())
    if tuple(np.shape(vision_embeds)) != tuple(vision_shape):
        raise ValueError(
            f"vision_embeds has shape {tuple(np.shape(vision_embeds))}, but the target QPC takes {tuple(vision_shape)}."
        )
    if num_image_tokens > vision_shape[1]:
        raise ValueError(f"The prompt has {num_image_tokens} image tokens; the target QPC takes {vision_shape[1]}.")
    starts = np.flatnonzero(is_image & ~np.concatenate([[False], is_image[:-1]]))
    ends = np.flatnonzero(is_image & ~np.concatenate([is_image[1:], [False]]))
    for start, end in zip(starts, ends, strict=True):
        if start // chunk_size != end // chunk_size:
            raise ValueError(
                f"The image block at tokens {start}-{end} spans prefill chunks of {chunk_size} tokens; Gemma4's "
                f"bidirectional attention inside an image needs it in one chunk. Compile the target with "
                f"prefill_seq_len >= {end - start + 1} + the text before the image, or put the image earlier."
            )


def _emit(metrics: SpecDecodingMetrics, token: int, source: str) -> None:
    metrics.generated_ids.append(token)
    metrics.generated_sources.append(source)
    metrics.total_generated_tokens += 1


def _last_layer(layer_types: Sequence[str], layer_type: str) -> int:
    return max(index for index, kind in enumerate(layer_types) if kind == layer_type)


def _drafter_position_and_valid_len(confirmed_len: int, kv_written: int) -> tuple[int, int]:
    """Query position and number of valid KV positions for a draft call.

    Mirrors transformers' ``MTPCandidateGenerator``: the drafter embeds the newest confirmed token, which sits at
    position ``confirmed_len - 1``, and attends to the target's KV sliced to the confirmed length. The target has
    only written ``kv_written`` positions, so the slice cannot be longer than that.
    """
    return confirmed_len - 1, min(confirmed_len, kv_written)


def run_spd_inference_mtp(
    tlm_session: QAICInferenceSession,
    dlm_session: QAICInferenceSession,
    input_ids: np.ndarray,
    *,
    layer_types: Sequence[str],
    num_speculative_tokens: int,
    generation_len: int,
    eos_token_ids: Sequence[int] = (),
    pad_token_id: int = 0,
    mm_token_type_ids: np.ndarray | None = None,
    vision_embeds: np.ndarray | None = None,
) -> SpecDecodingMetrics:
    """Greedy MTP speculative decoding of a single request.

    Args:
        :tlm_session: Session of the target QPC (``mtp_tlm``, one prefill and one ``num_speculative_tokens + 1``
            decode specialization).
        :dlm_session: Session of the drafter QPC (``QEFFAutoModelForMTPDraft``).
        :input_ids: Prompt token IDs, shape ``(1, prompt_len)``.
        :layer_types: ``text_config.layer_types`` of the target; its last full-attention and last sliding-attention
            layers hold the KV that the drafter reads.
        :num_speculative_tokens: Draft tokens per iteration (``k``); the TLM verifies ``k + 1`` tokens per call.
        :generation_len: Maximum number of tokens to generate (the first one comes from prefill).
        :eos_token_ids: Stop after the first generated token in this set (inclusive).
        :pad_token_id: Token used to pad the prompt to a multiple of the TLM prefill chunk.
        :mm_token_type_ids: Optional ``(1, prompt_len)`` image-placeholder marks for a vision-language prompt.
        :vision_embeds: Optional vision encoder output; zeros are bound for text-only prompts.

    Returns:
        :SpecDecodingMetrics: Timing and acceptance statistics with the generated token IDs. ``block_size`` is the
            number of drafted tokens per iteration, so ``acceptance_rate()`` is the mean number of accepted drafts.
    """
    input_ids = np.asarray(input_ids, dtype=np.int64)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise NotImplementedError("MTP speculative decoding supports a single request (batch size 1).")
    num_drafts = num_speculative_tokens
    block_size = num_drafts + 1
    eos = set(int(token) for token in eos_token_ids)

    if "num_logits_to_keep" not in tlm_session.input_names:
        raise ValueError("The TLM QPC has no num_logits_to_keep input; build it with qaic_config={'mtp_tlm': True}.")
    input_lengths = _tlm_input_lengths(tlm_session)
    if 1 not in input_lengths or input_lengths.get(block_size) != block_size:
        raise ValueError(
            f"The TLM QPC (kept logits -> input length: {input_lengths}) has no {block_size}-token verification "
            f"specialization. Compile the target with num_speculative_tokens={num_drafts}."
        )
    chunk_size = input_lengths[1]

    full_layer = _last_layer(layer_types, "full_attention")
    sliding_layer = _last_layer(layer_types, "sliding_attention")
    kv_names = {
        "full_attention_key": f"past_key.{full_layer}_RetainedState",
        "full_attention_value": f"past_value.{full_layer}_RetainedState",
        "sliding_attention_key": f"past_key.{sliding_layer}_RetainedState",
        "sliding_attention_value": f"past_value.{sliding_layer}_RetainedState",
    }

    ctx_len = _binding_dims(tlm_session, f"past_key.{full_layer}")[2]
    output_dtypes = {name: _binding_dtype(tlm_session, name) for name in _TLM_PER_POSITION_OUTPUTS}
    prompt_len = input_ids.shape[1]
    num_chunks = -(prompt_len // -chunk_size)
    padded_len = num_chunks * chunk_size
    if padded_len + block_size > ctx_len:
        raise ValueError(f"Prompt ({prompt_len} tokens) leaves no room for a verification block in ctx_len={ctx_len}.")

    padded_ids = np.full((1, padded_len), pad_token_id, dtype=np.int64)
    padded_ids[:, :prompt_len] = input_ids
    position_ids = np.where(np.arange(padded_len) < prompt_len, np.arange(padded_len), -1).reshape(1, -1)
    mm_ids = np.zeros((1, padded_len), dtype=np.int64)
    if mm_token_type_ids is not None:
        raw_mm = np.asarray(mm_token_type_ids, dtype=np.int64).reshape(1, -1)
        mm_ids[:, : min(prompt_len, raw_mm.shape[1])] = raw_mm[:, :prompt_len]

    tlm_inputs = set(tlm_session.input_names)
    needs_vision = "vision_embeds" in tlm_inputs
    needs_image_idx = "image_idx" in tlm_inputs
    needs_mm_ids = "mm_token_type_ids" in tlm_inputs

    # KV stays on the device; only the KV the drafter reads is brought back to the host.
    tlm_session.skip_buffers(
        [name for name in tlm_session.input_names if is_retained_state_name(name) or name.endswith("_RetainedState")]
    )
    tlm_session.skip_buffers(
        [name for name in tlm_session.output_names if name.endswith("_RetainedState") and name not in kv_names.values()]
    )
    kv_buffers = {
        name: np.zeros(_binding_dims(tlm_session, name), dtype=_binding_dtype(tlm_session, name))
        for name in kv_names.values()
    }
    tlm_session.set_buffers(kv_buffers)
    _check_shared_kv_bindings(tlm_session, dlm_session, kv_names)
    embeds_dtype = _binding_dtype(dlm_session, "inputs_embeds")
    if _binding_dims(dlm_session, "draft_tokens")[-1] != num_drafts:
        raise ValueError(
            f"The drafter QPC drafts {_binding_dims(dlm_session, 'draft_tokens')[-1]} tokens per call; compile it with "
            f"num_speculative_tokens={num_drafts}."
        )

    if needs_vision:
        vision_shape = _binding_dims(tlm_session, "vision_embeds")
        vision_dtype = _binding_dtype(tlm_session, "vision_embeds")
        _check_image_blocks(mm_ids, chunk_size, vision_embeds, vision_shape)
        tlm_session.set_buffers(
            {
                "vision_embeds": np.asarray(vision_embeds, dtype=vision_dtype)
                if vision_embeds is not None
                else np.zeros(vision_shape, dtype=vision_dtype)
            }
        )
    image_idx = np.zeros((1, 1), dtype=np.int64)

    def run_tlm(ids: np.ndarray, positions: np.ndarray, mm: np.ndarray, num_logits: int) -> dict[str, np.ndarray]:
        nonlocal image_idx
        dims = _specialization_dims(tlm_session, num_logits, _TLM_PER_POSITION_OUTPUTS)
        tlm_session.set_buffers(
            {name: np.zeros(dims[name], dtype=output_dtypes[name]) for name in _TLM_PER_POSITION_OUTPUTS}
        )
        feeds = {
            "input_ids": ids,
            "position_ids": positions,
            "num_logits_to_keep": np.zeros((num_logits, 1), dtype=np.int64),
        }
        if needs_image_idx:
            feeds["image_idx"] = image_idx
        if needs_mm_ids:
            feeds["mm_token_type_ids"] = mm
        outputs = tlm_session.run(feeds)
        if needs_image_idx and "image_idx_output" in outputs:
            image_idx = outputs["image_idx_output"]
        return outputs

    metrics = SpecDecodingMetrics(block_size=num_drafts)

    # ---- prefill: chunked; only the last valid position's sample, hidden state and embedding are kept
    prefill_start = time.time()
    for chunk in range(num_chunks):
        chunk_slice = slice(chunk * chunk_size, (chunk + 1) * chunk_size)
        outputs = run_tlm(padded_ids[:, chunk_slice], position_ids[:, chunk_slice], mm_ids[:, chunk_slice], 1)
    metrics.total_prefill_time += time.time() - prefill_start
    if needs_vision:
        tlm_session.skip_buffers(["vision_embeds"])

    newest_token = int(outputs["on_device_sample"][0, 0])
    newest_embedding = outputs["on_device_embedding"][0, 0]
    newest_hidden = outputs["target_hidden_states"][0, 0]
    _emit(metrics, newest_token, "tlm")

    confirmed_len = prompt_len + 1  # prompt + the newest token, whose KV is not computed yet
    kv_written = prompt_len
    iterations = 0
    decode_wall_start = time.perf_counter()

    while (
        newest_token not in eos
        and len(metrics.generated_ids) < generation_len
        and confirmed_len - 1 + block_size <= ctx_len
    ):
        iterations += 1
        position, valid_len = _drafter_position_and_valid_len(confirmed_len, kv_written)

        # ---- draft: one drafter call runs the k autoregressive steps on device over the same target KV
        draft_start = time.time()
        dlm_session.set_buffers({name: outputs[retained_name] for name, retained_name in kv_names.items()})
        step_embeds = np.concatenate([newest_embedding, newest_hidden], axis=-1).reshape(1, 1, -1)
        draft_out = dlm_session.run(
            {
                "inputs_embeds": np.ascontiguousarray(step_embeds, dtype=embeds_dtype),
                "position_ids": np.array([[position]], dtype=np.int64),
                "shared_kv_valid_len": np.array([[valid_len]], dtype=np.int64),
            }
        )
        drafts = [int(token) for token in draft_out["draft_tokens"].reshape(-1)]
        metrics.dlm_decode_time += time.time() - draft_start

        # ---- verify: the newest token followed by the k drafts, all positions kept
        block_start = confirmed_len - 1
        verify_start = time.time()
        outputs = run_tlm(
            np.array([[newest_token, *drafts]], dtype=np.int64),
            np.arange(block_start, block_start + block_size, dtype=np.int64).reshape(1, -1),
            np.zeros((1, block_size), dtype=np.int64),
            block_size,
        )
        verify_time = time.time() - verify_start
        metrics.tlm_verify_time += verify_time
        metrics.tlm_decode_time += verify_time
        kv_written = block_start + block_size

        # Greedy acceptance. As in DFlash, the counters cover emitted tokens only: an accepted EOS ends the
        # request without a bonus token, and drafts past ``generation_len`` are neither accepted nor rejected.
        predictions = outputs["on_device_sample"][0]
        accepted = 0
        stopped = False
        for index in range(min(num_drafts, generation_len - len(metrics.generated_ids))):
            if int(predictions[index]) != drafts[index]:
                metrics.total_rejected_tokens += num_drafts - index
                break
            accepted += 1
            _emit(metrics, drafts[index], "dlm")
            stopped = drafts[index] in eos
            if stopped:
                break
        if not stopped and len(metrics.generated_ids) < generation_len:
            # The target's token after the accepted drafts: the correction of a rejected draft, or the bonus token.
            _emit(metrics, int(predictions[accepted]), "tlm")
        metrics.total_accepted_tokens += accepted
        metrics.acceptance_history.append(accepted)
        newest_token = metrics.generated_ids[-1]

        confirmed_len = block_start + accepted + 2
        newest_embedding = outputs["on_device_embedding"][0, accepted]
        newest_hidden = outputs["target_hidden_states"][0, accepted]

    metrics.num_total_iters = iterations
    metrics.decode_wall_time += time.perf_counter() - decode_wall_start
    return metrics
