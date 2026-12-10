# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------

import json
import os
from time import perf_counter
from typing import List, Optional

import numpy as np
import pytest
import torch
from transformers import AutoConfig, AutoTokenizer

from QEfficient.generation.cloud_infer import QAICInferenceSession
from QEfficient.utils.constants import Constants
from QEfficient.utils.test_utils import load_qeff_causal_lm_model

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "../../configs/feature_configs.json")
with open(CONFIG_PATH, "r") as f:
    config_data = json.load(f)
    spd_models = config_data["spd_config"]

test_models_id = [model["id"] for model in spd_models]
model_config_dict = {model["id"]: model for model in spd_models}


def run_prefill_on_draft_and_target(
    tlm_session: QAICInferenceSession,
    dlm_session: QAICInferenceSession,
    inputs: dict,
    prefill_seq_len: int,
    slot_idx: int,
):
    input_len = inputs.input_ids.shape[1]
    num_chunks = input_len // prefill_seq_len
    cache_index = np.array([[0]], np.int64)
    batch_index = np.array([[slot_idx]], np.int64)
    inputs["batch_index"] = batch_index

    # Run chunked prefill
    for i in range(num_chunks):
        chunk_inputs = inputs.copy()
        chunk_inputs["input_ids"] = inputs["input_ids"][:, cache_index[0, 0] : cache_index[0, 0] + prefill_seq_len]
        chunk_inputs["position_ids"] = inputs["position_ids"][
            :, cache_index[0, 0] : cache_index[0, 0] + prefill_seq_len
        ]

        tlm_outputs = tlm_session.run(chunk_inputs)
        _ = dlm_session.run(chunk_inputs)
        cache_index += prefill_seq_len

    tlm_logits = tlm_outputs["logits"]
    return tlm_logits


def get_padded_input_len(input_len: int, prefill_seq_len: int, ctx_len: int):
    """return padded input length (must be factor of `prefill_seq_len`)

    Args:
        input_len (int): prompt length
        prefill_seq_len (int): prefill sequence length
        ctx_len (int): context length

    Returns:
        input_len_padded (int): padded input length
    """
    num_chunks = -(input_len // -prefill_seq_len)  # ceil divide without float
    input_len_padded = num_chunks * prefill_seq_len  # Convert input_len to a multiple of prefill_seq_len
    assert input_len_padded <= ctx_len, (
        "input_len rounded to nearest prefill_seq_len multiple should be less than ctx_len"
    )
    return input_len_padded


def split_dlm_bonus_token_inputs(dlm_decode_inputs):
    bonus_token_inputs = dict()
    bonus, regular = np.hsplit(dlm_decode_inputs["input_ids"], 2)
    bonus_token_inputs["input_ids"] = bonus
    dlm_decode_inputs["input_ids"] = regular
    bonus, regular = np.hsplit(dlm_decode_inputs["position_ids"], 2)
    bonus_token_inputs["position_ids"] = bonus
    dlm_decode_inputs["position_ids"] = regular
    bonus_token_inputs["batch_index"] = dlm_decode_inputs["batch_index"]
    return bonus_token_inputs, dlm_decode_inputs


def check_spec_decode_inference(
    model_id: str, manual_cleanup: callable, num_hidden_layers: Optional[int] = -1, config: Optional[AutoConfig] = None
):
    draft_model_name = model_config_dict[model_id]["draft_model_name"]
    target_model_name = model_config_dict[model_id]["target_model_name"]
    prompts = model_config_dict[model_id]["prompts"]
    num_speculative_tokens = model_config_dict[model_id]["num_speculative_tokens"]
    prefill_seq_len = model_config_dict[model_id]["prefill_seq_len"]
    ctx_len = model_config_dict[model_id]["ctx_len"]
    prefill_bsz = model_config_dict[model_id]["prefill_bsz"]
    full_batch_size = model_config_dict[model_id]["full_batch_size"]

    # assumes dlm and tlm are compiled to the same prompt-chunk-size, context length and full_batch_size/batch-size
    # get vocab size
    tokenizer = AutoTokenizer.from_pretrained(target_model_name, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    vocab_size = len(tokenizer)
    if target_model_name == "Qwen/Qwen2-0.5B":
        vocab_size = 151936

    # export_and_compile tlm and dlm
    continuous_batching = full_batch_size is not None
    qaic_config = dict(speculative_model_type="target")

    target_model = load_qeff_causal_lm_model(
        target_model_name,
        continuous_batching=continuous_batching,
        qaic_config=qaic_config,
        num_hidden_layers=num_hidden_layers,
        config=config,
    )
    draft_model = load_qeff_causal_lm_model(
        draft_model_name,
        continuous_batching=continuous_batching,
        num_hidden_layers=num_hidden_layers,
        config=config,
    )

    target_model_qpc_path: str = target_model.compile(
        num_cores=6,
        num_devices=1,
        prefill_seq_len=prefill_seq_len,
        ctx_len=ctx_len,
        aic_enable_depth_first=True,
        full_batch_size=full_batch_size,
        num_speculative_tokens=num_speculative_tokens,
    )
    draft_model_qpc_path: str = draft_model.compile(
        num_cores=2,
        prefill_seq_len=prefill_seq_len,
        ctx_len=ctx_len,
        aic_enable_depth_first=True,
        full_batch_size=full_batch_size,
    )
    # init qaic session
    target_model_session = QAICInferenceSession(target_model_qpc_path)
    draft_model_session = QAICInferenceSession(draft_model_qpc_path)

    # skip inputs/outputs buffers
    target_model_session.skip_buffers(set([x for x in target_model_session.input_names if x.startswith("past_")]))
    target_model_session.skip_buffers(
        set([x for x in target_model_session.output_names if x.endswith("_RetainedState")])
    )
    draft_model_session.skip_buffers(set([x for x in draft_model_session.input_names if x.startswith("past_")]))
    draft_model_session.skip_buffers(set([x for x in draft_model_session.output_names if x.endswith("_RetainedState")]))

    is_cb = full_batch_size is not None
    decode_batch_size = full_batch_size if is_cb else prefill_bsz
    if len(prompts) < decode_batch_size:
        prompts_exp = prompts * decode_batch_size
        prompts = prompts_exp[:decode_batch_size]
    # tokenize the prompts
    prompts_tokenized: List[dict] = []
    for p in prompts:
        input_len: int = tokenizer(p, return_tensors="np", padding=True).input_ids.shape[1]
        input_len_padded: int = get_padded_input_len(input_len, prefill_seq_len, ctx_len)
        p_tok: dict = tokenizer(p, return_tensors="np", padding="max_length", max_length=input_len_padded)
        position_ids = np.where(p_tok.pop("attention_mask"), np.arange(input_len_padded), -1)
        p_tok["position_ids"] = position_ids
        p_tok["num_logits_to_keep"] = np.zeros((1, 1), dtype=np.int64)
        prompts_tokenized.append(p_tok)
    # create caches to hold generated ids and input prompt lengths
    generated_ids = [[] for i in range(decode_batch_size)]
    input_lengths = [0] * decode_batch_size
    # run prefill on both draft and target models
    dlm_decode_inputs = dict()
    dlm_decode_inputs["position_ids"] = np.zeros((decode_batch_size, 1), np.int64)
    dlm_decode_inputs["input_ids"] = np.full((decode_batch_size, 1), tokenizer.pad_token_id)
    dlm_decode_inputs["batch_index"] = np.reshape(
        np.array(np.arange(decode_batch_size), np.int64), (decode_batch_size, 1)
    )
    # mock input key "logits" to store the first batch of output logits
    num_logits_to_keep = num_speculative_tokens + 1
    tlm_precode_inputs = dict(
        input_ids=np.zeros((decode_batch_size, num_speculative_tokens + 1), dtype=np.int64),
        position_ids=np.zeros((decode_batch_size, num_speculative_tokens + 1), dtype=np.int64),
        batch_index=np.arange(decode_batch_size, dtype=np.int64).reshape(-1, 1),
        num_logits_to_keep=np.zeros((num_logits_to_keep, 1), dtype=np.int64),
    )
    max_gen_len = [ctx_len] * decode_batch_size
    # setup buffers
    tlm_prefill_logits_ph = np.zeros((prefill_bsz, 1, vocab_size), dtype=np.float32)
    dlm_prefill_logits_ph = np.zeros((prefill_bsz, 1, vocab_size), dtype=np.float32)
    decode_logits_ph = np.zeros((decode_batch_size, 1, vocab_size), dtype=np.float32)
    precode_logits_ph = np.zeros((decode_batch_size, num_logits_to_keep, vocab_size), dtype=np.float32)

    target_model_session.set_buffers({"logits": tlm_prefill_logits_ph})
    draft_model_session.set_buffers({"logits": dlm_prefill_logits_ph})
    e2e_start = perf_counter()
    ttfts = []
    for bi in range(decode_batch_size):
        # assumes that prefill queue will always be popped from the front
        start = perf_counter()
        tlm_logits = run_prefill_on_draft_and_target(
            tlm_session=target_model_session,
            dlm_session=draft_model_session,
            inputs=prompts_tokenized[bi],
            prefill_seq_len=prefill_seq_len,
            slot_idx=bi,
        )
        ttft = perf_counter() - start
        ttfts.append(ttft)
        input_ids = tlm_logits.argmax(2).astype(np.int64)
        generated_ids[bi].append(input_ids.item())
        dlm_decode_inputs["input_ids"][bi, 0] = input_ids
        tlm_precode_inputs["input_ids"][bi, 0] = input_ids.item()
        input_len = prompts_tokenized[bi]["position_ids"].max(1).item() + 1
        dlm_decode_inputs["position_ids"][bi, 0] = input_len
        tlm_precode_inputs["position_ids"][bi] = np.arange(
            input_len, input_len + num_speculative_tokens + 1, dtype=np.int64
        )
        # assumes that prefill queue will always be popped from the front
        input_lengths[bi] = input_len
        max_gen_len[bi] -= input_lengths[bi]
    batch_ttft = perf_counter() - e2e_start

    # set decode logits buffers
    target_model_session.set_buffers({"logits": precode_logits_ph})
    draft_model_session.set_buffers({"logits": decode_logits_ph})
    # start decode phase
    valid_batch_indices = np.full(decode_batch_size, True, dtype=bool)
    all_accept = False
    it = 0
    decode_start = perf_counter()
    mean_num_accepted_tokens = 0
    all_accept = np.full(decode_batch_size, False, dtype=bool)
    while True:
        it += 1
        # generate proposals from draft model
        for k_ in range(num_speculative_tokens):
            if all_accept.any():
                # running decode one extra time in the first speculative iteration
                # workaround to avoid the incorrect precode with 3-specialized multi-batch DLM
                bonus_token_inputs, dlm_decode_inputs = split_dlm_bonus_token_inputs(dlm_decode_inputs)
                _ = draft_model_session.run(bonus_token_inputs)
                all_accept[:] = False
            dlm_outputs = draft_model_session.run(dlm_decode_inputs)
            input_ids = dlm_outputs["logits"].argmax(2)
            tlm_precode_inputs["input_ids"][:, k_ + 1] = input_ids.flatten()
            dlm_decode_inputs["input_ids"] = input_ids
            dlm_decode_inputs["position_ids"][valid_batch_indices] += 1
        # run precode on TLM to score the proposed tokens
        tlm_outputs = target_model_session.run(tlm_precode_inputs)
        target_logits = tlm_outputs["logits"]
        # greedy sampling from target model
        target_tokens = target_logits.argmax(-1)
        # exact matching between draft and target tokens
        draft_tokens = tlm_precode_inputs["input_ids"][:, 1:]
        matching = draft_tokens == target_tokens[:, :-1]  # shape: [decode_batch_size, num_speculative_tokens]
        num_tokens_selected = matching.cumprod(axis=1).sum(axis=1) + 1  # shape: [decode_batch_size]
        all_accept[valid_batch_indices] = num_tokens_selected[valid_batch_indices] == num_speculative_tokens + 1
        mean_num_accepted_tokens += num_tokens_selected[valid_batch_indices].mean().item()
        # append selected tokens to the generated_ids
        for bi, valid in enumerate(valid_batch_indices):
            if not valid:
                continue
            accepted_tokens = num_tokens_selected[bi]
            num_tokens_to_append = min(accepted_tokens, max_gen_len[bi] - len(generated_ids[bi]))
            generated_ids[bi].extend(target_tokens[bi, :num_tokens_to_append].tolist())
            if len(generated_ids[bi]) + num_logits_to_keep >= max_gen_len[bi]:
                valid_batch_indices[bi] = False
        # check if all generations are done
        if not valid_batch_indices.any():
            break
        # prepare decode inputs for next decode iteration
        num_valid_batch_indices = valid_batch_indices.sum().item()
        common_input_ids = target_tokens[valid_batch_indices, num_tokens_selected[valid_batch_indices] - 1].reshape(
            num_valid_batch_indices, 1
        )
        common_position_ids = (
            tlm_precode_inputs["position_ids"][
                valid_batch_indices, num_tokens_selected[valid_batch_indices] - 1
            ].reshape(num_valid_batch_indices, 1)
            + 1
        )
        if all_accept.any():
            # all_accept input_ids
            input_ids = np.zeros((decode_batch_size, 2), dtype=np.int64)
            last_spec_token_id = target_tokens[valid_batch_indices, -2].reshape(-1, 1)
            input_ids[valid_batch_indices] = np.concatenate([last_spec_token_id, common_input_ids], axis=1)
            dlm_decode_inputs["input_ids"] = input_ids
            # all_accept position_ids
            position_ids = np.full((decode_batch_size, 2), -1, dtype=np.int64)
            last_spec_position_id = tlm_precode_inputs["position_ids"][valid_batch_indices, -1].reshape(-1, 1)
            position_ids[valid_batch_indices] = np.concatenate([last_spec_position_id, common_position_ids], axis=1)
            dlm_decode_inputs["position_ids"] = position_ids
        else:
            dlm_decode_inputs["input_ids"][valid_batch_indices] = common_input_ids
            dlm_decode_inputs["position_ids"][valid_batch_indices] = common_position_ids
        tlm_precode_inputs["input_ids"][valid_batch_indices, 0] = common_input_ids.flatten()
        tlm_precode_inputs["position_ids"][valid_batch_indices] += num_tokens_selected[valid_batch_indices].reshape(
            num_valid_batch_indices, 1
        )
    end = perf_counter()
    decode_end = end - decode_start
    e2e_end = end - e2e_start
    mean_ttft = sum(ttfts) / len(ttfts)
    generated_tokens_per_prompt = [len(gid) + 1 for gid in generated_ids]
    decode_throughput = sum(generated_tokens_per_prompt) / decode_end
    e2e_throughput = (sum(generated_tokens_per_prompt) + decode_batch_size) / e2e_end
    batch_decode = tokenizer.batch_decode(generated_ids)
    mean_num_accepted_tokens /= it
    print(f"Avg TLM+DLM TTFT = {mean_ttft}")
    print(f"Total TLM+DLM Batch TTFT = {batch_ttft}")
    print(f"Decode Throughput = {decode_throughput}")
    print(f"E2E Throughput = {e2e_throughput}")
    print("Avg number of accepted tokens = ", mean_num_accepted_tokens)
    print("Max generation len = ", max_gen_len)
    print("Total Generated Tokens per Prompt: = ", generated_tokens_per_prompt)
    for prompt, generation in zip(prompts, batch_decode):
        print(f"{prompt=} {generation=}")
    # validation check
    assert mean_num_accepted_tokens == float(num_speculative_tokens + 1), (
        f"mean number of accepted tokens is {mean_num_accepted_tokens} but should be {num_speculative_tokens + 1}"
    )
    del target_model_session
    del draft_model_session
    generated_ids = np.asarray(generated_ids[0]).flatten()
    gen_len = generated_ids.shape[0]
    exec_info = draft_model.generate(tokenizer, Constants.INPUT_STR)
    cloud_ai_100_tokens = exec_info.generated_ids[0][
        :gen_len
    ]  # Because we always run for single input and single batch size
    all_matching = np.array_equal(cloud_ai_100_tokens, generated_ids)
    assert all_matching, "Tokens don't match for SpD output and vanilla DLM output."
    assert os.path.isfile(os.path.join(os.path.dirname(target_model_qpc_path), "qconfig.json"))
    assert os.path.isfile(os.path.join(os.path.dirname(draft_model_qpc_path), "qconfig.json"))
    manual_cleanup(target_model.onnx_path)
    manual_cleanup(draft_model.onnx_path)


@pytest.mark.full_layers
@pytest.mark.on_qaic
@pytest.mark.feature
@pytest.mark.parametrize("model_id", test_models_id)
def test_full_spd_inference(model_id, manual_cleanup):
    """Test full layer SPD inference."""
    torch.manual_seed(42)
    check_spec_decode_inference(model_id, manual_cleanup=manual_cleanup)


@pytest.mark.few_layers
@pytest.mark.on_qaic
@pytest.mark.feature
@pytest.mark.parametrize("model_id", test_models_id)
def test_few_spd_inference(model_id, manual_cleanup):
    """Test few layer SPD inference."""
    torch.manual_seed(42)
    check_spec_decode_inference(model_id, num_hidden_layers=2, manual_cleanup=manual_cleanup)


# llama error with SPD, skipping dummy layer test for now
@pytest.mark.skip(reason="Dummy layer test is currently failing for SPD, needs investigation")
@pytest.mark.dummy_layers
@pytest.mark.on_qaic
@pytest.mark.feature
@pytest.mark.parametrize("model_id", test_models_id)
def test_dummy_spd_inference(model_id, manual_cleanup):
    """Test dummy layer SPD inference."""
    torch.manual_seed(42)
    hf_config = AutoConfig.from_pretrained(
        model_config_dict[model_id]["draft_model_name"],
        trust_remote_code=True,
        **model_config_dict[model_id]["additional_params"],
    )
    check_spec_decode_inference(model_id, config=hf_config, manual_cleanup=manual_cleanup)


# ---------------------------------------------------------------------------
# Multi-spec logit correctness — hardware-level QPC test
# ---------------------------------------------------------------------------

_MULTI_SPEC_MODEL = "JackFram/llama-68m"
_MULTI_SPEC_NUM_LAYERS = 2
_MULTI_SPEC_PREFILL_LEN = 32
_MULTI_SPEC_CTX_LEN = 128
_MULTI_SPEC_N_STEPS = 8  # decode positions to verify per specialisation
_MULTI_SPEC_PROMPT = "My name is"


def _run_prefill(session, tokenized, vocab_size, num_logits_to_keep=None):
    """Run chunked prefill and return the logit from the last chunk."""
    inputs = dict(tokenized)
    if num_logits_to_keep is not None:
        inputs["num_logits_to_keep"] = num_logits_to_keep
    ph = np.zeros((1, 1, vocab_size), dtype=np.float32)
    session.set_buffers({"logits": ph})
    out = session.run(inputs)
    return out["logits"][0, 0, :]  # [vocab]


def _collect_vanilla_reference(session, first_token, start_pos, vocab_size, n_steps):
    """
    Teacher-forced decode: feed ground-truth tokens one at a time and collect
    (logit, next_token) at each position.

    Returns:
        ref_tokens : list[int]  – tokens[i] is fed at position start_pos+i
        ref_logits : list[ndarray]  – ref_logits[i] is the logit produced after
                                       feeding tokens[i], shape [vocab]
    """
    ref_tokens = [int(first_token)]
    ref_logits = []
    ph = np.zeros((1, 1, vocab_size), dtype=np.float32)
    session.set_buffers({"logits": ph})
    for step in range(n_steps):
        out = session.run(
            {
                "input_ids": np.array([[ref_tokens[-1]]], dtype=np.int64),
                "position_ids": np.array([[start_pos + step]], dtype=np.int64),
            }
        )
        logit = out["logits"][0, 0, :].copy()
        ref_logits.append(logit)
        ref_tokens.append(int(logit.argmax()))
    return ref_tokens, ref_logits


def _verify_tlm_spec(tlm_session, k, ref_tokens, ref_logits, start_pos, vocab_size):
    """
    Run TLM with seq_len=k+1 (teacher-forced in chunks) and assert that every
    output logit matches the corresponding vanilla reference logit.

    Both the accepted-token (argmax) and the full logit vector (atol=5e-2) are
    checked.  Chunks are non-overlapping; leftover positions at the end are skipped.

    Returns the number of (position, specialisation) pairs that were asserted.
    """
    seq_len = k + 1
    n_logits_to_keep = np.arange(seq_len, dtype=np.int64).reshape(-1, 1)
    ph = np.zeros((1, seq_len, vocab_size), dtype=np.float32)
    tlm_session.set_buffers({"logits": ph})

    n_assertions = 0
    n_chunks = len(ref_logits) // seq_len
    for chunk in range(n_chunks):
        chunk_tokens = ref_tokens[chunk * seq_len : chunk * seq_len + seq_len]
        chunk_positions = np.array([[start_pos + chunk * seq_len + i for i in range(seq_len)]], dtype=np.int64)
        out = tlm_session.run(
            {
                "input_ids": np.array([chunk_tokens], dtype=np.int64),
                "position_ids": chunk_positions,
                "num_logits_to_keep": n_logits_to_keep,
            }
        )
        tlm_logits = out["logits"]  # [1, seq_len, vocab]

        for i in range(seq_len):
            ref_pos = chunk * seq_len + i
            ref_logit = ref_logits[ref_pos]
            tlm_logit = tlm_logits[0, i, :]

            assert np.allclose(tlm_logit, ref_logit, atol=5e-2), (
                f"K={k}, chunk={chunk}, offset={i} (abs pos {start_pos + ref_pos}): "
                f"logit mismatch — max_diff={np.abs(tlm_logit - ref_logit).max():.3e}"
            )
            assert int(tlm_logit.argmax()) == int(ref_logit.argmax()), (
                f"K={k}, chunk={chunk}, offset={i} (abs pos {start_pos + ref_pos}): "
                f"accepted-token mismatch — "
                f"TLM={int(tlm_logit.argmax())} vs ref={int(ref_logit.argmax())}"
            )
            n_assertions += 1

    return n_assertions


@pytest.mark.on_qaic
@pytest.mark.feature
@pytest.mark.parametrize(
    "decode_ks",
    [
        [0],  # fallback-only (seq_len=1)
        [3],  # full-K only  (seq_len=4)
        [0, 3],  # fallback + full-K (typical PLD config)
        [1, 2, 3],  # suffix-decoding range
    ],
)
def test_multi_spec_qpc_logit_correctness(decode_ks, manual_cleanup):
    """
    Verify that every decode specialisation in `decode_ks` produces logits that
    match the vanilla (DLM) reference at every token position, for ALL output
    positions of each specialisation.

    Strategy
    --------
    1. Compile vanilla model (seq_len=1 decode) → collect ref_logits[pos] at each
       of _MULTI_SPEC_N_STEPS positions using teacher-forcing with greedy outputs.
    2. Compile TLM with all K values in decode_ks.
    3. For each K:  fresh TLM session (resets KV cache) → prefill same prompt →
       teacher-forced decode in non-overlapping K+1 chunks → assert ALL K+1 output
       logits per chunk match ref_logits at corresponding positions.

    Scaling: adding K values to decode_ks automatically adds new assertions.
    """
    tokenizer = AutoTokenizer.from_pretrained(_MULTI_SPEC_MODEL, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    vocab_size = len(tokenizer)

    # Tokenise prompt (padded to prefill_seq_len)
    raw = tokenizer(_MULTI_SPEC_PROMPT, return_tensors="np")
    input_len = int(raw.input_ids.shape[1])
    pad_len = _MULTI_SPEC_PREFILL_LEN
    tokenized = tokenizer(
        _MULTI_SPEC_PROMPT,
        return_tensors="np",
        padding="max_length",
        max_length=pad_len,
    )
    position_ids = np.where(
        tokenized.pop("attention_mask"),
        np.arange(pad_len),
        -1,
    )
    prefill_inputs = {
        "input_ids": tokenized["input_ids"],
        "position_ids": position_ids,
    }

    # ── 1. Compile vanilla (DLM) model ──────────────────────────────────────
    vanilla = load_qeff_causal_lm_model(_MULTI_SPEC_MODEL, num_hidden_layers=_MULTI_SPEC_NUM_LAYERS)
    vanilla_qpc = vanilla.compile(
        num_cores=2,
        prefill_seq_len=_MULTI_SPEC_PREFILL_LEN,
        ctx_len=_MULTI_SPEC_CTX_LEN,
        aic_enable_depth_first=True,
    )

    # ── 2. Compile TLM with all decode specialisations ───────────────────────
    tlm = load_qeff_causal_lm_model(
        _MULTI_SPEC_MODEL,
        num_hidden_layers=_MULTI_SPEC_NUM_LAYERS,
        qaic_config={"speculative_model_type": "target"},
    )
    tlm_qpc = tlm.compile(
        num_cores=2,
        prefill_seq_len=_MULTI_SPEC_PREFILL_LEN,
        ctx_len=_MULTI_SPEC_CTX_LEN,
        aic_enable_depth_first=True,
        num_speculative_tokens=decode_ks,
    )

    # ── 3. Collect vanilla reference logits ──────────────────────────────────
    van_session = QAICInferenceSession(vanilla_qpc)
    van_session.skip_buffers([x for x in van_session.input_names if x.startswith("past_")])
    van_session.skip_buffers([x for x in van_session.output_names if x.endswith("_RetainedState")])

    prefill_logit = _run_prefill(van_session, prefill_inputs, vocab_size)
    first_token = int(prefill_logit.argmax())
    ref_tokens, ref_logits = _collect_vanilla_reference(
        van_session, first_token, input_len, vocab_size, _MULTI_SPEC_N_STEPS
    )
    assert len(ref_logits) == _MULTI_SPEC_N_STEPS

    # ── 4. Verify each specialisation ────────────────────────────────────────
    total_assertions = 0
    for k in sorted(set(decode_ks)):
        # Fresh TLM session for each K (resets retained KV state)
        tlm_session = QAICInferenceSession(tlm_qpc)
        tlm_session.skip_buffers([x for x in tlm_session.input_names if x.startswith("past_")])
        tlm_session.skip_buffers([x for x in tlm_session.output_names if x.endswith("_RetainedState")])

        # Prefill TLM (num_logits_to_keep=[[1]])
        _run_prefill(
            tlm_session,
            prefill_inputs,
            vocab_size,
            num_logits_to_keep=np.ones((1, 1), dtype=np.int64),
        )

        n = _verify_tlm_spec(tlm_session, k, ref_tokens, ref_logits, input_len, vocab_size)
        assert n > 0, f"K={k}: no positions were verified — check _MULTI_SPEC_N_STEPS vs seq_len"
        total_assertions += n

    assert total_assertions > 0
    manual_cleanup([vanilla.onnx_path, tlm.onnx_path])


class _RejectingDrafter:
    """A drafter session whose proposals are all replaced by token 0, so the MTP runtime emits the target's greedy."""

    def __init__(self, session):
        self._session = session

    def __getattr__(self, name):
        return getattr(self._session, name)

    def run(self, feeds):
        outputs = dict(self._session.run(feeds))
        outputs["draft_tokens"] = np.zeros_like(outputs["draft_tokens"])
        return outputs


@pytest.mark.on_qaic
@pytest.mark.feature
def test_gemma4_mtp_spd_inference(manual_cleanup):
    """Tiny Gemma4 target + assistant on QAIC with an MXINT8 KV cache that the drafter reads as-is (see DFlash's
    test_dflash_spd_inference). The prompt wraps the sliding ring and pads its last chunk; the speculative output
    must equal the target QPC's own greedy decoding."""
    import copy

    from QEfficient import QEFFAutoModelForImageTextToText, QEFFAutoModelForMTPDraft
    from QEfficient.generation.mtp_generation import run_spd_inference_mtp
    from tests.unit_test.models.test_gemma4_accuracy import (
        CTX_LEN,
        MTP_K,
        PREFILL_LEN,
        VOCAB_SIZE,
        make_tiny_assistant,
        make_tiny_gemma4,
    )

    torch.manual_seed(0)
    model, text_config = make_tiny_gemma4()
    target = QEFFAutoModelForImageTextToText(model, kv_offload=True, qaic_config={"mtp_tlm": True})
    drafter_model = make_tiny_assistant(text_config)
    # The target's embedding module applies its own scale.
    drafter_model.target_embed_tokens = copy.deepcopy(target.model.get_input_embeddings())
    drafter_model.target_embed_scale = 1.0
    drafter = QEFFAutoModelForMTPDraft(drafter_model)

    compile_kwargs = {"ctx_len": CTX_LEN, "prefill_seq_len": PREFILL_LEN, "num_speculative_tokens": MTP_K}
    tlm_qpc = target.compile(num_cores=2, mxint8_kv_cache=True, skip_vision=True, mos=1, **compile_kwargs)
    dlm_qpc = drafter.compile(num_cores=2, mxint8_kv_cache=True, **compile_kwargs)

    prompt = torch.randint(3, VOCAB_SIZE, (1, 2 * PREFILL_LEN + 2)).numpy()

    def generate(wrap_drafter):
        tlm_session = QAICInferenceSession(str(tlm_qpc["lang_qpc_path"]))
        dlm_session = QAICInferenceSession(str(dlm_qpc))
        try:
            return run_spd_inference_mtp(
                tlm_session,
                wrap_drafter(dlm_session),
                prompt,
                layer_types=text_config.layer_types,
                num_speculative_tokens=MTP_K,
                generation_len=CTX_LEN,
            )
        finally:
            tlm_session.deactivate()
            dlm_session.deactivate()

    speculative = generate(lambda session: session)
    greedy = generate(_RejectingDrafter)
    assert speculative.num_total_iters > 0 and len(greedy.generated_ids) > 1
    assert speculative.generated_ids == greedy.generated_ids
    assert greedy.total_accepted_tokens == 0
