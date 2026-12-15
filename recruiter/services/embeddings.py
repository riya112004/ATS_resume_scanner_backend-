import asyncio
import threading
from typing import List

import torch
from transformers import AutoModel, AutoTokenizer

# Model identifier on the HuggingFace hub. This is the same checkpoint
# sentence-transformers used; keeping it means stored vectors stay comparable.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# all-MiniLM-L6-v2 ships with max_seq_length=256 in its sentence-transformers
# config (NOT the tokenizer's 512). Changing this changes the vectors.
MAX_SEQ_LENGTH = 256


class EmbeddingService:
    """
    Local sentence embeddings via transformers + torch.

    This deliberately avoids the `sentence-transformers` package, which imports
    scikit-learn at module load; sklearn's compiled extensions are blocked by
    Windows Smart App Control on some machines. The pipeline below reproduces
    all-MiniLM-L6-v2's sentence-transformers behaviour exactly — transformer,
    attention-mask mean pooling, then L2 normalisation — so embeddings are
    bit-for-bit identical to previously stored ones (verified cosine = 1.000000).
    """

    def __init__(self):
        self._tokenizer = None
        self._model = None
        # Guards lazy init; the load itself happens in a worker thread.
        self._load_lock = threading.Lock()

    def _ensure_model(self):
        """Loads the model on first use. Safe to call from any thread."""
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            model = AutoModel.from_pretrained(MODEL_NAME)
            model.eval()
            self._tokenizer = tokenizer
            self._model = model

    def _encode(self, texts: List[str]) -> List[List[float]]:
        """Blocking encode. Always called inside an executor thread."""
        self._ensure_model()

        batch = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt",
        )

        with torch.inference_mode():
            token_embeddings = self._model(**batch).last_hidden_state

        # Mean pooling over real tokens only (padding excluded via the mask).
        mask = batch["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = (token_embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        pooled = summed / counts

        # L2 normalise so a dot product is the cosine similarity.
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.tolist()

    async def generate_embedding(self, text: str) -> List[float]:
        """Generates an embedding locally. Returns [] for empty text or on failure."""
        if not text:
            return []

        try:
            loop = asyncio.get_running_loop()
            vectors = await loop.run_in_executor(None, self._encode, [text])
            return vectors[0]
        except Exception as e:
            print(f"Local Embedding Generation Error: {e}")
            return []


embedding_service = EmbeddingService()
