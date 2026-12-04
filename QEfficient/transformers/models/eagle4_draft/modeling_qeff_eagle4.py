"""Native QEfficient ONNX/QPC wrapper for a sequential EAGLE-4 draft."""

from pathlib import Path
from typing import ClassVar

import torch

from QEfficient.base.modeling_qeff import QEFFBaseModel
from QEfficient.transformers.models.eagle4_draft import Eagle4Draft
from QEfficient.transformers.models.pytorch_transforms import CustomOpsTransform


class QEffEagle4Draft(QEFFBaseModel):
    _pytorch_transforms: ClassVar[list] = [CustomOpsTransform]

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.hash_params["eagle4_protocol"] = "shifted_linear_chain_candidate_head_v1"
        self.hash_params["eagle4_output_mode"] = self.model.output_mode
        self.hash_params["config"] = self.config.to_dict()
        self.attention_context_lengths = ()
        self.is_transformed = True

    @classmethod
    def from_pretrained(cls, checkpoint_path, dtype=torch.float32, **kwargs):
        return cls(Eagle4Draft.from_pretrained(checkpoint_path, dtype=dtype, **kwargs))

    @property
    def get_model_config(self):
        return self.config.to_dict()

    @property
    def output_mode(self):
        return self.model.output_mode

    def export(
        self,
        export_dir=None,
        context_length=4096,
        sequence_length=8,
        offload_pt_weights=False,
        attention_context_lengths=None,
        **kwargs,
    ):
        if context_length < sequence_length + 1 or context_length > self.config.max_position_embeddings:
            raise ValueError("Draft context_length must exceed sequence_length and fit the RoPE table.")
        self._model_offloaded_check()
        self.hash_params["eagle4_output_mode"] = self.output_mode
        reference = self.model.embed_tokens.weight
        key, value = self.model.empty_cache(context_length)
        positions = torch.arange(1, sequence_length + 1, device=reference.device).unsqueeze(0)
        example_inputs = {
            "input_ids": torch.zeros_like(positions),
            "position_ids": positions,
            "target_hidden": reference.new_zeros((1, sequence_length, self.config.hidden_size)),
            "window_start": torch.ones_like(positions),
            "past_key": key,
            "past_value": value,
        }
        self.attention_context_lengths = tuple(sorted(set(attention_context_lengths or ())))
        if self.attention_context_lengths:
            if self.attention_context_lengths[0] < 1 or self.attention_context_lengths[-1] != context_length:
                raise ValueError("Active attention spans must include the full positive retained context.")
            span = next(value for value in self.attention_context_lengths if value > sequence_length)
            example_inputs["key_positions"] = (
                torch.arange(span, device=reference.device).view(1, 1, -1).expand(1, sequence_length, span)
            )
            self.hash_params["eagle4_attention_contract"] = "full_kv_active_position_span_v1"
        else:
            self.hash_params.pop("eagle4_attention_contract", None)
        output_names = ["next_token", "hidden_states", "past_key_RetainedState", "past_value_RetainedState"]
        dynamic_axes = {
            name: {0: "batch_size", 1: "seq_len"}
            for name in ("input_ids", "position_ids", "target_hidden", "window_start")
        }
        dynamic_axes.update(
            {
                name: {0: "batch_size"} if self.output_mode == "last_valid" else {0: "batch_size", 1: "seq_len"}
                for name in ("next_token", "hidden_states")
            }
        )
        dynamic_axes.update(
            {
                name: {0: "batch_size", 2: "ctx_len"}
                for name in ("past_key", "past_value", "past_key_RetainedState", "past_value_RetainedState")
            }
        )
        if self.attention_context_lengths:
            dynamic_axes["key_positions"] = {0: "batch_size", 1: "seq_len", 2: "attn_ctx"}
        return self._export(
            example_inputs=example_inputs,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            export_dir=export_dir,
            offload_pt_weights=offload_pt_weights,
            **kwargs,
        )

    def compile(
        self,
        compile_dir=None,
        context_length=4096,
        prefill_seq_len=128,
        extend_seq_len=8,
        num_devices=1,
        num_cores=16,
        attention_context_lengths=None,
        **compiler_options,
    ):
        if min(prefill_seq_len, extend_seq_len) < 1:
            raise ValueError("Draft prefill and extend lengths must be positive.")
        spans = tuple(sorted(set(attention_context_lengths or self.attention_context_lengths)))
        if spans and (spans[0] < 1 or spans[-1] != context_length):
            raise ValueError("Active attention spans must include the full positive retained context.")
        if self.onnx_path is None:
            self.export(context_length=context_length, sequence_length=extend_seq_len, attention_context_lengths=spans)
        elif spans or Path(self.onnx_path).is_file():
            import onnx

            graph = onnx.load(self.onnx_path, load_external_data=False).graph
            if spans and not any(value.name == "key_positions" for value in graph.input):
                raise ValueError("Re-export with attention_context_lengths before compiling active-context attention.")
            for name in ("next_token", "hidden_states"):
                output = next(value for value in graph.output if value.name == name)
                sequence_axis = output.type.tensor_type.shape.dim[1]
                if (sequence_axis.dim_value == 1) != (self.output_mode == "last_valid"):
                    raise ValueError("Re-export with the matching draft output_mode before compiling.")
        specializations = [
            {"batch_size": 1, "seq_len": length, "ctx_len": context_length}
            for length in sorted({1, prefill_seq_len, extend_seq_len})
        ]
        if spans:
            specializations = [{**entry, "attn_ctx": span} for entry in specializations for span in spans]
        custom_io = {name: "float" for name in ("target_hidden", "hidden_states")}
        custom_io.update(
            {
                name: "float16"
                for name in ("past_key", "past_value", "past_key_RetainedState", "past_value_RetainedState")
            }
        )
        return self._compile(
            onnx_path=self.onnx_path,
            compile_dir=compile_dir,
            specializations=specializations,
            custom_io=custom_io,
            mdp_ts_num_devices=num_devices,
            aic_num_cores=num_cores,
            convert_to_fp16=True,
            retained_state=True,
            **compiler_options,
        )
