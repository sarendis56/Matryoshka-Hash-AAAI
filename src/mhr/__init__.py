import os

if os.environ.get("MHR_TRUST_REMOTE_CODE") == "1":
    # ponytail: nomic-embed ships custom modeling code; one opt-in default here instead of a
    # trust_remote_code kwarg threaded through every deephash/mhr from_pretrained call site.
    from transformers import AutoConfig, AutoModel

    for _cls in (AutoConfig, AutoModel):
        _orig = _cls.from_pretrained.__func__

        def _patched(cls, *args, _orig=_orig, **kwargs):
            kwargs.setdefault("trust_remote_code", True)
            return _orig(cls, *args, **kwargs)

        _cls.from_pretrained = classmethod(_patched)

    from transformers import PreTrainedModel

    _orig_get_emb = PreTrainedModel.get_input_embeddings

    def _get_input_embeddings(self):
        # NomicBertModel does not implement it; PEFT's gradient checkpointing needs it.
        emb = getattr(self, "embeddings", None)
        if emb is not None and hasattr(emb, "word_embeddings"):
            return emb.word_embeddings
        return _orig_get_emb(self)

    PreTrainedModel.get_input_embeddings = _get_input_embeddings
