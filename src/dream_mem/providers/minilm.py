"""Pinned, fully local all-MiniLM-L6-v2. No hub calls, pickle or remote code."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .local import LocalDeterministicProvider


@lru_cache(maxsize=1)
def _load():
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError("Install the local-embed extra to use MiniLM") from exc
    folder = Path(__file__).with_name("minilm_data")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    tokenizer.enable_truncation(max_length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(folder / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


class MiniLMProvider(LocalDeterministicProvider):
    signature = "minilm-l6-v2-751bff37-mean256-v1"

    def embed(self, texts):
        tok, encoder = _load()
        result = np.empty((len(texts), 384), dtype="<f4")
        for start in range(0, len(texts), 24):
            batch = tok.encode_batch(texts[start : start + 24])
            feed = {
                key: np.asarray([getattr(row, attr) for row in batch], dtype=np.int64)
                for key, attr in (
                    ("input_ids", "ids"),
                    ("token_type_ids", "type_ids"),
                    ("attention_mask", "attention_mask"),
                )
            }
            hidden = encoder.run(None, {v.name: feed[v.name] for v in encoder.get_inputs()})[0]
            mask = feed["attention_mask"][..., None].astype(np.float32)
            mean = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
            result[start : start + len(batch)] = mean / np.linalg.norm(
                mean, axis=1, keepdims=True
            ).clip(min=1e-9)
        return result
