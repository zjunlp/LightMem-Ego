"""Text embeddings for deployments using an OpenAI-compatible hosted endpoint."""
import os

import numpy as np


class OpenAITextEmbeddingModel:
    def __init__(self, model_name, device=None):
        from openai import OpenAI

        self.model_name = model_name
        self.client = OpenAI(timeout=float(os.getenv("EM2MEM_TEXT_EMBED_TIMEOUT_SECONDS", "60")), max_retries=1)

    def encode_text(self, texts, batch_size=None, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        size = max(1, int(batch_size or os.getenv("EM2MEM_TEXT_EMBED_BATCH_SIZE", "64")))
        rows = []
        for start in range(0, len(texts), size):
            batch = texts[start:start + size]
            response = self.client.embeddings.create(model=self.model_name, input=batch, encoding_format="float")
            ordered = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in ordered] != list(range(len(batch))):
                raise ValueError("Embedding response has missing or duplicate indices")
            rows.extend(item.embedding for item in ordered)
        vectors = np.asarray(rows, dtype=np.float32)
        if vectors.ndim != 2 or not vectors.shape[1] or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding matrix")
        return vectors

    encode = encode_text

    def close(self):
        self.client.close()
