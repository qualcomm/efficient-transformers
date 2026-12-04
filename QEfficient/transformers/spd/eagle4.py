"""Target-side EAGLE-4 features using the existing SPD replay contract."""

from torch import nn
from transformers import AutoConfig

from QEfficient.transformers.models.eagle4_draft import Eagle4TargetProjection, validate_eagle4_config


def eagle4_cache_precision(state_name, kv_cache_dtype):
    state_name = state_name.rsplit("/", 1)[-1]
    if state_name.startswith(("conv_state.", "recurrent_state.")):
        return "float"
    return kv_cache_dtype


class Eagle4TLMTransform:
    """Move pre-FC norms and FC to the target without DFlash's FC rescaling.

    Existing forwarding computes hidden_norm(fc(concat(features))). EAGLE-4
    supplies a pre-normalizing projection as fc and an identity afterward.
    The decoder hidden_norm and final output norm stay on the recurrent draft.
    """

    @classmethod
    def apply(cls, model, qaic_config=None, **kwargs):
        if not qaic_config or not qaic_config.get("eagle4_dlm_repo"):
            return model, False
        if qaic_config.get("eagle4_tree_nodes") is not None:
            raise NotImplementedError("This EAGLE-4 port supports normal argmax verification only.")
        checkpoint = qaic_config["eagle4_dlm_repo"]
        draft_config = AutoConfig.from_pretrained(checkpoint)
        layer_ids, _ = validate_eagle4_config(draft_config)
        target_config = getattr(model.config, "text_config", model.config)
        if getattr(draft_config, "target_hidden_size", draft_config.hidden_size) != target_config.hidden_size:
            raise ValueError("EAGLE-4 target_hidden_size does not match the target decoder.")
        if max(layer_ids) >= target_config.num_hidden_layers:
            raise ValueError("Auxiliary layer IDs exceed the target decoder depth.")
        target_ids = [index + 1 for index in layer_ids]
        if qaic_config.get("target_layer_ids") != target_ids:
            raise ValueError(f"EAGLE-4 needs post-decoder HF hidden-state indices {target_ids}.")
        decoder = model.model
        if hasattr(decoder, "language_model"):
            decoder = decoder.language_model
        reference = decoder.embed_tokens.weight
        projection = qaic_config.get("eagle4_target_projection")
        if projection is None:
            projection = Eagle4TargetProjection.from_pretrained(checkpoint, dtype=reference.dtype)
        decoder.fc = projection.to(device=reference.device, dtype=reference.dtype)
        decoder.hidden_norm = nn.Identity()
        decoder.target_layer_ids = target_ids
        decoder.eagle4_tlm = True
        return model, True
