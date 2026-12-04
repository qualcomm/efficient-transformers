"""Greedy, top-one EAGLE-4 speculative decoding with sequential proposals."""

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class Eagle4Metrics:
    generated_ids: list[int] = field(default_factory=list)
    generated_sources: list[str] = field(default_factory=list)
    acceptance_history: list[int] = field(default_factory=list)
    total_proposed_tokens: int = 0
    prefill_seconds: float = 0.0
    draft_seconds: float = 0.0
    verify_seconds: float = 0.0
    commit_seconds: float = 0.0
    decode_seconds: float = 0.0

    @property
    def accepted_tokens(self):
        return sum(self.acceptance_history)

    @property
    def acceptance_fraction(self):
        return self.accepted_tokens / self.total_proposed_tokens if self.total_proposed_tokens else 0.0

    @property
    def tokens_per_second(self):
        return max(len(self.generated_ids) - 1, 0) / self.decode_seconds if self.decode_seconds else 0.0


def run_eagle4_spd(input_ids, target, draft, *, num_draft_tokens=7, max_new_tokens=128, eos_token_ids=(), topk=1):
    """Draft in a for-loop, verify a causal chain, then rebuild its accepted KV.

    Adapters supply prefill/verify/commit for the target and extend/step for the
    draft. Target commit must restore/replay only the root and accepted tokens;
    cropping attention KV alone is invalid for Qwen3.8's recurrent GDN state.
    The root is emitted once, including the initial target-generated token.
    """
    input_ids = np.asarray(input_ids, dtype=np.int64)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("EAGLE-4 SPD currently requires one nonempty, unpadded request.")
    if topk != 1:
        raise NotImplementedError("Only topk=1 linear chains are implemented; tree attention is disabled.")
    if num_draft_tokens < 1 or max_new_tokens < 0:
        raise ValueError("num_draft_tokens must be positive and max_new_tokens nonnegative.")
    metrics = Eagle4Metrics()
    if max_new_tokens == 0:
        return metrics
    required_context = input_ids.shape[1] + max_new_tokens + num_draft_tokens + 1
    if required_context > draft.context_length:
        raise ValueError(f"Draft context_length must be at least {required_context} for this request.")
    eos_token_ids = set(eos_token_ids)
    prefill_start = time.perf_counter()
    predictions, target_hidden = target.prefill(input_ids)
    root = int(predictions[0, -1])
    root_position = input_ids.shape[1]
    metrics.generated_ids.append(root)
    metrics.generated_sources.append("target")
    if root in eos_token_ids or max_new_tokens == 1:
        metrics.prefill_seconds = time.perf_counter() - prefill_start
        return metrics
    shifted_tokens = np.concatenate([input_ids[:, 1:], np.array([[root]], dtype=np.int64)], axis=1)
    shifted_positions = np.arange(1, root_position + 1, dtype=np.int64)[None, :]
    proposal, recurrent_hidden = draft.extend(shifted_tokens, target_hidden, shifted_positions)
    metrics.prefill_seconds = time.perf_counter() - prefill_start
    decode_start = time.perf_counter()

    while len(metrics.generated_ids) < max_new_tokens:
        remaining = max_new_tokens - len(metrics.generated_ids)
        depth = min(num_draft_tokens, remaining)
        chain = [root, int(proposal)]
        draft_start = time.perf_counter()
        for draft_depth in range(1, depth):
            proposal, recurrent_hidden = draft.step(
                chain[-1], recurrent_hidden, root_position + draft_depth, root_position
            )
            chain.append(int(proposal))
        metrics.draft_seconds += time.perf_counter() - draft_start
        metrics.total_proposed_tokens += depth
        block = np.asarray([chain], dtype=np.int64)
        positions = np.arange(root_position, root_position + depth + 1, dtype=np.int64)[None, :]
        verify_start = time.perf_counter()
        predictions, target_hidden = target.verify(block, positions)
        metrics.verify_seconds += time.perf_counter() - verify_start
        accepted = 0
        for draft_index in range(depth):
            if block[0, draft_index + 1] != predictions[0, draft_index]:
                break
            accepted += 1
        emitted_accepted = 0
        stopped = False
        for draft_index in range(accepted):
            token = int(block[0, draft_index + 1])
            metrics.generated_ids.append(token)
            metrics.generated_sources.append("draft")
            emitted_accepted += 1
            if token in eos_token_ids or len(metrics.generated_ids) == max_new_tokens:
                stopped = True
                break
        metrics.acceptance_history.append(emitted_accepted)
        commit_count = emitted_accepted + 1
        commit_start = time.perf_counter()
        target.commit(block, positions, commit_count)
        metrics.commit_seconds += time.perf_counter() - commit_start
        if stopped:
            break
        correction = int(predictions[0, accepted])
        metrics.generated_ids.append(correction)
        metrics.generated_sources.append("target")
        if correction in eos_token_ids or len(metrics.generated_ids) == max_new_tokens:
            break
        shifted_tokens = np.concatenate([block[:, 1 : accepted + 1], np.array([[correction]], dtype=np.int64)], axis=1)
        shifted_positions = positions[:, : accepted + 1] + 1
        draft_start = time.perf_counter()
        proposal, recurrent_hidden = draft.extend(shifted_tokens, target_hidden[:, : accepted + 1], shifted_positions)
        metrics.draft_seconds += time.perf_counter() - draft_start
        root_position += accepted + 1
        root = correction
    metrics.decode_seconds = time.perf_counter() - decode_start
    return metrics


class TorchEagle4Draft:
    def __init__(self, model, context_length=4096, prefill_seq_len=128):
        self.model = model.eval()
        self.context_length = context_length
        self.prefill_seq_len = prefill_seq_len
        self.key, self.value = model.empty_cache(context_length)

    @torch.inference_mode()
    def _run(self, tokens, hidden, positions, window_start):
        device = self.model.embed_tokens.weight.device
        dtype = self.model.embed_tokens.weight.dtype
        next_tokens, recurrent_hidden, self.key, self.value = self.model(
            torch.as_tensor(tokens, device=device, dtype=torch.long),
            torch.as_tensor(positions, device=device, dtype=torch.long),
            torch.as_tensor(hidden, device=device, dtype=dtype),
            torch.as_tensor(window_start, device=device, dtype=torch.long),
            self.key,
            self.value,
        )
        return int(next_tokens[0, -1]), recurrent_hidden[:, -1:].float().cpu().numpy()

    def extend(self, tokens, hidden, positions):
        result = None
        for chunk_start in range(0, tokens.shape[1], self.prefill_seq_len):
            chunk_end = chunk_start + self.prefill_seq_len
            chunk_positions = positions[:, chunk_start:chunk_end]
            lower_bound = np.ones_like(chunk_positions)
            if self.model.sliding_window:
                lower_bound = np.maximum(chunk_positions - self.model.sliding_window + 1, 1)
            result = self._run(
                tokens[:, chunk_start:chunk_end], hidden[:, chunk_start:chunk_end], chunk_positions, lower_bound
            )
        return result

    def step(self, token, hidden, position, root_position):
        lower_bound = max(root_position - self.model.sliding_window + 1, 1) if self.model.sliding_window else 1
        return self._run(np.array([[token]]), hidden, np.array([[position]]), np.array([[lower_bound]]))


class TorchEagle4Target:
    """HF target with isolated verification state and exact accepted-prefix replay."""

    def __init__(self, model, projection, target_layer_ids):
        self.model = model.eval()
        self.projection = projection.eval()
        self.target_layer_ids = list(target_layer_ids)
        self.cache = None

    @torch.inference_mode()
    def _run(self, tokens, positions, cache, capture=True):
        device = next(self.model.parameters()).device
        outputs = self.model(
            input_ids=torch.as_tensor(tokens, dtype=torch.long, device=device),
            position_ids=torch.as_tensor(positions, dtype=torch.long, device=device),
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=capture,
            return_dict=True,
        )
        hidden = None
        if capture:
            features = [outputs.hidden_states[index + 1] for index in self.target_layer_ids]
            projection_weight = self.projection.fc.weight
            features = torch.cat(features, dim=-1).to(device=projection_weight.device, dtype=projection_weight.dtype)
            hidden = self.projection(features).float().cpu().numpy()
        return outputs.logits.argmax(dim=-1).cpu().numpy(), hidden, outputs.past_key_values

    def prefill(self, tokens):
        positions = np.arange(tokens.shape[1], dtype=np.int64)[None, :]
        predictions, hidden, self.cache = self._run(tokens, positions, None)
        return predictions, hidden

    def verify(self, tokens, positions):
        predictions, hidden, _ = self._run(tokens, positions, copy.deepcopy(self.cache))
        return predictions, hidden

    def commit(self, tokens, positions, count):
        _, _, self.cache = self._run(tokens[:, :count], positions[:, :count], self.cache, capture=False)


class SessionEagle4Draft:
    """QAIC or ORT draft adapter with chunked extend and single-token recurrence."""

    def __init__(
        self,
        session,
        config,
        context_length,
        prefill_seq_len=128,
        extend_seq_len=8,
        backend="qaic",
        attention_context_lengths=None,
        output_mode="all_positions",
    ):
        if output_mode not in ("all_positions", "last_valid"):
            raise ValueError("Draft output_mode must be all_positions or last_valid.")
        self.session = session
        self.output_mode = output_mode
        self.config = config
        self.context_length = context_length
        self.prefill_seq_len = prefill_seq_len
        self.extend_seq_len = extend_seq_len
        self.backend = backend
        self.window = getattr(config, "sliding_window", None)
        shape = (1, config.num_key_value_heads, context_length, config.head_dim)
        self.key = np.zeros(shape, dtype=np.float32)
        self.value = np.zeros(shape, dtype=np.float32)
        self.reset_pending = set()
        if backend == "qaic":
            from QEfficient.generation.cloud_infer import is_retained_state_name

            self._output_shape = None
            self._step_tokens = np.empty((1, 1), dtype=np.int64)
            self._step_positions = np.empty((1, 1), dtype=np.int64)
            self._step_window_start = np.empty((1, 1), dtype=np.int64)
            session.skip_buffers(
                {name for name in session.input_names + session.output_names if is_retained_state_name(name)}
            )
        elif backend != "ort":
            raise ValueError("Draft backend must be qaic or ort.")
        input_names = (
            session.input_names
            if backend == "qaic"
            else [value.name for value in getattr(session, "get_inputs", list)()]
        )
        position_name = next((name for name in input_names if name.rsplit("/", 1)[-1] == "key_positions"), None)
        self._key_positions = {}
        self.attention_context_lengths = ()
        if position_name is not None:
            spans = attention_context_lengths
            if spans is None and backend == "qaic":
                binding_index = session.binding_index_map[position_name]
                spans = [shape[binding_index][1][-1] for shape in session.allowed_shapes]
            spans = sorted({int(value) for value in (spans or [context_length])})
            if spans[0] < 1 or spans[-1] != context_length:
                raise ValueError("Active attention spans must be positive and include the full retained context.")
            self.attention_context_lengths = tuple(spans)
            self._key_positions = {span: np.arange(span, dtype=np.int64) for span in spans}

    def reset(self):
        if self.backend == "ort":
            self.key.fill(0)
            self.value.fill(0)
        else:
            self.reset_pending = initialize_qaic_cache(self.session)

    def _run(self, tokens, hidden, positions, window_start):
        valid_indices = np.flatnonzero(positions[0] >= 0)
        if not valid_indices.size:
            raise ValueError("Draft calls require at least one valid position.")
        output_shape = (tokens.shape[0], 1) if self.output_mode == "last_valid" else tokens.shape
        copy_inputs = self.backend == "ort"
        feeds = {
            "input_ids": tokens.astype(np.int64, copy=copy_inputs),
            "position_ids": positions.astype(np.int64, copy=copy_inputs),
            "target_hidden": hidden.astype(np.float32, copy=copy_inputs),
            "window_start": window_start.astype(np.int64, copy=copy_inputs),
        }
        if self._key_positions:
            required_span = int(feeds["position_ids"].max()) + 1
            span = next((value for value in self.attention_context_lengths if value >= required_span), None)
            if span is None:
                raise ValueError("Draft positions exceed the full retained context; history cannot be truncated.")
            feeds["key_positions"] = np.broadcast_to(self._key_positions[span], (*tokens.shape, span))
        if self.backend == "ort":
            feeds.update(past_key=self.key, past_value=self.value)
            outputs = dict(zip([output.name for output in self.session.get_outputs()], self.session.run(None, feeds)))
            self.key, self.value = outputs["past_key_RetainedState"], outputs["past_value_RetainedState"]
        else:
            if self._output_shape != output_shape:
                self.session.set_buffers(
                    {
                        "next_token": np.zeros(output_shape, dtype=np.int64),
                        "hidden_states": np.zeros((*output_shape, self.config.hidden_size), dtype=np.float32),
                    }
                )
                self._output_shape = output_shape
            outputs = self.session.run(feeds)
            if self.reset_pending:
                self.session.skip_buffers(self.reset_pending)
                self.reset_pending = set()
        if outputs["next_token"].shape != output_shape or outputs["hidden_states"].shape != (
            *output_shape,
            self.config.hidden_size,
        ):
            raise ValueError("Draft output shapes do not match output_mode; use matching QPC metadata.")
        last_valid = 0 if self.output_mode == "last_valid" else int(valid_indices[-1])
        return int(outputs["next_token"][0, last_valid]), outputs["hidden_states"][:, last_valid : last_valid + 1]

    def extend(self, tokens, hidden, positions):
        chunk_length = self.prefill_seq_len if tokens.shape[1] > self.extend_seq_len else self.extend_seq_len
        result = None
        for chunk_start in range(0, tokens.shape[1], chunk_length):
            count = min(chunk_length, tokens.shape[1] - chunk_start)
            chunk_positions = np.full((1, chunk_length), -1, dtype=np.int64)
            chunk_tokens = np.zeros((1, chunk_length), dtype=np.int64)
            chunk_hidden = np.zeros((1, chunk_length, self.config.hidden_size), dtype=np.float32)
            chunk_positions[:, :count] = positions[:, chunk_start : chunk_start + count]
            chunk_tokens[:, :count] = tokens[:, chunk_start : chunk_start + count]
            chunk_hidden[:, :count] = hidden[:, chunk_start : chunk_start + count]
            lower_bound = (
                np.maximum(chunk_positions - self.window + 1, 1) if self.window else np.ones_like(chunk_positions)
            )
            result = self._run(chunk_tokens, chunk_hidden, chunk_positions, lower_bound)
        return result

    def step(self, token, hidden, position, root_position):
        lower_bound = max(root_position - self.window + 1, 1) if self.window else 1
        if self.backend == "ort":
            return self._run(np.array([[token]]), hidden, np.array([[position]]), np.array([[lower_bound]]))
        self._step_tokens[0, 0] = token
        self._step_positions[0, 0] = position
        self._step_window_start[0, 0] = lower_bound
        return self._run(self._step_tokens, hidden, self._step_positions, self._step_window_start)


class QAICQwenEagle4Target:
    """Qwen3.8 text target using DFlash's fused accepted-prefix replay + verify.

    The first B rows replay the previous accepted prefix; the second B rows
    verify the current chain. cache_commit=0 leaves GDN state at the boundary
    after replay. Rejected verification states never become committed history.
    """

    def __init__(self, session, *, block_size=8, prefill_seq_len=128, hidden_size=5120, pad_token_id=248044):
        from QEfficient.generation.cloud_infer import is_retained_state_name

        self.session = session
        self.block_size = block_size
        self.prefill_seq_len = prefill_seq_len
        self.hidden_size = hidden_size
        self.pad_token_id = pad_token_id
        self.reset_pending = set()
        if "cache_commit" not in session.input_names:
            raise ValueError("Qwen EAGLE-4 requires a target QPC with the hybrid cache_commit contract.")
        self.replay_ids = np.full((1, block_size), pad_token_id, dtype=np.int64)
        self.replay_positions = np.full((1, block_size), -1, dtype=np.int64)
        retained = {
            name
            for name in session.input_names + session.output_names
            if is_retained_state_name(name) or name.endswith("_RetainedState")
        }
        session.skip_buffers(retained)
        self.extra = {"image_idx": np.array([[0]], dtype=np.int64)}
        for name in ("vision_embeds", "deepstack_features"):
            if name in session.input_names:
                binding = session.bindings[session.binding_index_map[name]]
                dtype = session.aic_to_np_dtype_mapping[binding.type]
                self.extra[name] = np.zeros(tuple(binding.dims), dtype=dtype)

    def reset(self):
        self.replay_ids.fill(self.pad_token_id)
        self.replay_positions.fill(-1)
        self.extra = {name: np.zeros_like(value) for name, value in self.extra.items()}
        self.reset_pending = initialize_qaic_cache(self.session)

    def _run(self, tokens, positions, num_logits, commit):
        self.session.set_buffers(
            {
                "logits": np.zeros((1, num_logits), dtype=np.int32),
                "hidden_states": np.zeros((1, tokens.shape[1], self.hidden_size), dtype=np.float32),
            }
        )
        feeds = {
            "input_ids": tokens,
            "position_ids": np.broadcast_to(positions[None, :, :], (4, 1, tokens.shape[1])).copy(),
            "cache_commit": np.array([commit], dtype=np.int64),
            "num_logits_to_keep": np.zeros((num_logits, 1), dtype=np.int64),
            **self.extra,
        }
        feeds = {name: value for name, value in feeds.items() if name in self.session.input_names}
        outputs = self.session.run(feeds)
        if self.reset_pending:
            self.session.skip_buffers(self.reset_pending)
            self.reset_pending = set()
        if "image_idx_output" in outputs:
            self.extra["image_idx"] = outputs["image_idx_output"]
        return outputs["logits"], outputs["hidden_states"]

    def prefill(self, tokens):
        hidden_chunks = []
        predictions = None
        for chunk_start in range(0, tokens.shape[1], self.prefill_seq_len):
            count = min(self.prefill_seq_len, tokens.shape[1] - chunk_start)
            padded_tokens = np.full((1, self.prefill_seq_len), self.pad_token_id, dtype=np.int64)
            positions = np.full_like(padded_tokens, -1)
            padded_tokens[:, :count] = tokens[:, chunk_start : chunk_start + count]
            positions[:, :count] = np.arange(chunk_start, chunk_start + count)
            predictions, hidden = self._run(padded_tokens, positions, 1, 1)
            hidden_chunks.append(hidden[:, :count])
        return predictions, np.concatenate(hidden_chunks, axis=1)

    def verify(self, tokens, positions):
        if tokens.shape[1] > self.block_size:
            raise ValueError("Proposal chain exceeds the compiled target block size.")
        padded_tokens = np.full((1, self.block_size), self.pad_token_id, dtype=np.int64)
        padded_positions = np.full_like(padded_tokens, -1)
        padded_tokens[:, : tokens.shape[1]] = tokens
        padded_positions[:, : tokens.shape[1]] = positions
        predictions, hidden = self._run(
            np.concatenate([self.replay_ids, padded_tokens], axis=1),
            np.concatenate([self.replay_positions, padded_positions], axis=1),
            self.block_size,
            0,
        )
        return predictions[:, self.block_size - tokens.shape[1] :], hidden[:, -self.block_size :][:, : tokens.shape[1]]

    def commit(self, tokens, positions, count):
        self.replay_ids.fill(self.pad_token_id)
        self.replay_positions.fill(-1)
        self.replay_ids[:, :count] = tokens[:, :count]
        self.replay_positions[:, :count] = positions[:, :count]


def initialize_qaic_cache(session):
    """Zero device state once, then let the next invocation retain it locally."""
    from QEfficient.generation.cloud_infer import is_retained_state_name

    buffers = {}
    for name in session.input_names:
        if is_retained_state_name(name):
            binding = session.bindings[session.binding_index_map[name]]
            dtype = session.aic_to_np_dtype_mapping[binding.type]
            buffers[name] = np.zeros(tuple(binding.dims), dtype=dtype)
    session.set_buffers(buffers)
    return set(buffers)


class QAICQwenGreedyTarget:
    """Native one-token Qwen baseline, without speculative feature/head work."""

    def __init__(self, session, *, prefill_seq_len=128, pad_token_id=248044):
        from QEfficient.generation.cloud_infer import is_retained_state_name

        self.session = session
        self.prefill_seq_len = prefill_seq_len
        self.pad_token_id = pad_token_id
        self.reset_pending = set()
        retained = {
            name
            for name in session.input_names + session.output_names
            if is_retained_state_name(name) or name.endswith("_RetainedState")
        }
        session.skip_buffers(retained)
        self.extra = {"image_idx": np.array([[0]], dtype=np.int64)}
        for name in ("vision_embeds", "deepstack_features"):
            if name in session.input_names:
                binding = session.bindings[session.binding_index_map[name]]
                dtype = session.aic_to_np_dtype_mapping[binding.type]
                self.extra[name] = np.zeros(tuple(binding.dims), dtype=dtype)
        binding = session.bindings[session.binding_index_map["logits"]]
        self.logits_dtype = session.aic_to_np_dtype_mapping[binding.type]
        self.vocab_size = binding.dims[-1]

    def reset(self):
        self.extra = {name: np.zeros_like(value) for name, value in self.extra.items()}
        self.reset_pending = initialize_qaic_cache(self.session)

    def _run(self, tokens, positions):
        self.session.set_buffers({"logits": np.zeros((1, 1, self.vocab_size), dtype=self.logits_dtype)})
        feeds = {
            "input_ids": tokens,
            "position_ids": np.broadcast_to(positions[None], (4, 1, tokens.shape[1])).copy(),
            **self.extra,
        }
        outputs = self.session.run({name: value for name, value in feeds.items() if name in self.session.input_names})
        if self.reset_pending:
            self.session.skip_buffers(self.reset_pending)
            self.reset_pending = set()
        if "image_idx_output" in outputs:
            self.extra["image_idx"] = outputs["image_idx_output"]
        return outputs["logits"].argmax(axis=-1), None

    def prefill(self, tokens):
        result = None
        for offset in range(0, tokens.shape[1], self.prefill_seq_len):
            count = min(tokens.shape[1] - offset, self.prefill_seq_len)
            padded = np.full((1, self.prefill_seq_len), self.pad_token_id, dtype=np.int64)
            positions = np.full_like(padded, -1)
            padded[:, :count] = tokens[:, offset : offset + count]
            positions[:, :count] = np.arange(offset, offset + count)
            result = self._run(padded, positions)
        return result

    def verify(self, tokens, positions):
        if tokens.shape != (1, 1):
            raise ValueError("The native baseline decodes one token per invocation.")
        return self._run(tokens, positions)

    def commit(self, tokens, positions, count):
        if count != 1:
            raise ValueError("The native baseline already commits one token on each invocation.")
