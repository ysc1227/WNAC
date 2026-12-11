import torch


def get_clap_audio_features(model, **kwargs) -> torch.Tensor:
    """Return CLAP audio embeddings across Transformers 4.x and 5.x.

    Transformers 4.x returns the embedding tensor directly. Transformers 5.x
    returns a BaseModelOutputWithPooling whose ``pooler_output`` contains the
    projected, normalized embedding.
    """
    output = model.get_audio_features(**kwargs)
    if torch.is_tensor(output):
        return output

    pooled_output = getattr(output, "pooler_output", None)
    if torch.is_tensor(pooled_output):
        return pooled_output

    raise TypeError(
        "Unsupported CLAP get_audio_features() return type: "
        f"{type(output).__name__}"
    )
