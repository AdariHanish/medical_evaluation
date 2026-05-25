from __future__ import annotations
import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer
class VectorSearchEngine:
    _COLLECTION = "medicine_vectors_v2"
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        milvus_host: str = "localhost",
        milvus_port: int = 19530,
        dim: int = 384,
    ) -> None:
        self.dim = dim
        self._model = SentenceTransformer(model_name)
        logger.info(
            f"SentenceTransformer '{model_name}' loaded (dim={dim})"
        )
        self._vecs: np.ndarray = np.empty((0, dim), dtype=np.float32)
        self._meds: list[dict] = []
        self._milvus_ok = False
        self._try_connect_milvus(milvus_host, milvus_port)
    def _try_connect_milvus(self, host: str, port: int) -> None:
        try:
            from pymilvus import connections
            connections.connect(
                alias="default",
                host=host,
                port=port,
                timeout=5,
            )
            self._milvus_ok = True
            logger.info(f"Milvus connected at {host}:{port}")
        except Exception as exc:
            logger.warning(
                f"Milvus unavailable ({exc}). "
                "Using in-memory vector search."
            )
    def _index_milvus(
        self,
        medicines: list[dict],
        texts: list[str],
        vecs: np.ndarray,
    ) -> None:
        try:
            from pymilvus import (
                Collection,
                CollectionSchema,
                FieldSchema,
                DataType,
                utility,
            )
            if utility.has_collection(self._COLLECTION):
                Collection(self._COLLECTION).drop()
            fields = [
                FieldSchema(
                    "pk",
                    DataType.INT64,
                    is_primary=True,
                    auto_id=True,
                ),
                FieldSchema(
                    "med_id",
                    DataType.VARCHAR,
                    max_length=64,
                ),
                FieldSchema(
                    "label",
                    DataType.VARCHAR,
                    max_length=512,
                ),
                FieldSchema(
                    "vec",
                    DataType.FLOAT_VECTOR,
                    dim=self.dim,
                ),
            ]
            col = Collection(
                self._COLLECTION,
                CollectionSchema(fields),
            )
            col.create_index(
                "vec",
                {
                    "metric_type": "COSINE",
                    "index_type": "IVF_FLAT",
                    "params": {"nlist": 128},
                },
            )
            col.insert([
                [m["id"] for m in medicines],
                [t[:512] for t in texts],
                [v.tolist() for v in vecs],
            ])
            col.flush()
            col.load()
            logger.info(
                f"Milvus: indexed {len(medicines)} medicines"
            )
        except Exception as exc:
            logger.error(f"Milvus indexing failed: {exc}")
    def index(self, medicines: list[dict]) -> None:
        logger.info(f"Indexing {len(medicines)} medicines...")
        texts = [self._rich_text(m) for m in medicines]
        vecs = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        self._meds = list(medicines)
        self._vecs = np.array(vecs, dtype=np.float32)
        if self._milvus_ok:
            self._index_milvus(medicines, texts, vecs)
        logger.info(
            f"Indexing complete. "
            f"Backend: "
            f"{'milvus+memory' if self._milvus_ok else 'in_memory'}"
        )
    def search(
        self, query: str, top_k: int = 15
    ) -> list[dict]:
        if self._vecs.shape[0] == 0:
            logger.warning(
                "Vector index is empty — call index() first"
            )
            return []
        q_vec = self._model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        sims = self._vecs @ q_vec
        top_indices = np.argsort(sims)[::-1][:top_k]
        results = []
        for i in top_indices:
            score = float(sims[i])
            if score > 0.15:
                results.append({
                    "medicine": self._meds[i],
                    "vector_score": round(score * 100, 2),
                })
        return results
    @staticmethod
    def _rich_text(med: dict) -> str:
        parts = [
            med.get("brand_name", ""),
            med.get("generic_name", ""),
            med.get("form", ""),
            med.get("category", ""),
            med.get("strength", ""),
            " ".join(med.get("components", [])),
            " ".join(med.get("aliases", [])),
        ]
        return " ".join(p for p in parts if p)
