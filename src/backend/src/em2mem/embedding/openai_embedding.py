"""Bounded, ordered text embeddings for OpenAI-compatible providers."""
import base64
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np


class OpenAITextEmbeddingModel:
    def __init__(self, model_name, device=None):
        from openai import OpenAI

        self.model_name = model_name
        workers = max(1, min(8, int(os.getenv("EM2MEM_EMBED_INFLIGHT", "3"))))
        # Share this budget across semantic, episodic and frame workers.
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="text-vector")
        self._binary = model_name.startswith("text-embedding-3-")
        self.client = OpenAI(timeout=float(os.getenv("EM2MEM_TEXT_EMBED_TIMEOUT_SECONDS", "60")), max_retries=1)

    def _request(self, batch):
        fmt = "base64" if getattr(self, "_binary", False) else "float"
        try:
            response = self.client.embeddings.create(model=self.model_name, input=batch, encoding_format=fmt)
        except Exception as exc:
            if (fmt != "base64" or getattr(exc, "status_code", None) not in (400, 422)
                    or not any(s in str(exc).lower() for s in ("encoding_format", "base64"))):
                raise
            self._binary = False
            response = self.client.embeddings.create(model=self.model_name, input=batch, encoding_format="float")
        ordered = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in ordered] != list(range(len(batch))):
            raise ValueError("Embedding response has missing or duplicate indices")
        # Some compatible providers always return numeric arrays.
        return [np.frombuffer(base64.b64decode(item.embedding, validate=True), dtype="<f4")
                if isinstance(item.embedding, str) else item.embedding for item in ordered]

    def encode_text(self, texts, batch_size=None, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        size = max(1, int(batch_size or os.getenv("EM2MEM_TEXT_EMBED_BATCH_SIZE", "64")))
        if getattr(self, "_binary", False):
            # Keep the response of a 1536-dimensional model around 256 KiB.
            size = min(size, 32)
        batches = (texts[i:i + size] for i in range(0, len(texts), size))
        pool = getattr(self, "_pool", None)
        if pool is None:
            rows = [row for batch in batches for row in self._request(batch)]
        else:
            # Limit queued work as well as active requests. The three index
            # producers can make progress even when one has a large backlog.
            pending = deque(pool.submit(self._request, batch) for batch in islice(batches, 2))
            rows = []
            try:
                while pending:
                    rows.extend(pending.popleft().result())
                    if (batch := next(batches, None)) is not None:
                        pending.append(pool.submit(self._request, batch))
            finally:
                for future in pending:
                    future.cancel()
        vectors = np.asarray(rows, dtype=np.float32)
        if vectors.ndim != 2 or not vectors.shape[1] or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding matrix")
        return vectors

    encode = encode_text

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)
        self.client.close()
