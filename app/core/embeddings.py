"""bge-m3 임베딩 (dense + sparse 동시 추출).

모델(약 2.3GB)은 처음 get_embedder()를 부를 때 한 번만 읽어 온다.
"""
from dataclasses import dataclass
from functools import lru_cache

from app.core.config import settings

MODEL_NAME = "BAAI/bge-m3"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
DENSE_SIZE = 1024
# 기본값(512 토큰)이면 큰 표가 있는 절의 뒷부분이 잘려 검색되지 않는다.
MAX_LENGTH = 8192


@dataclass
class Embedding:
    dense: list[float]
    sparse_indices: list[int]  # 토큰 ID
    sparse_values: list[float]  # 토큰별 가중치


class BgeM3Embedder:
    def __init__(self, device: str) -> None:
        # torch 로딩이 무거워서 실제로 모델을 쓸 때만 import 한다.
        from FlagEmbedding import BGEM3FlagModel

        self._model = BGEM3FlagModel(MODEL_NAME, devices=device, use_fp16=False)

    def encode(self, texts: list[str]) -> list[Embedding]:
        """절 본문과 질문에 같은 방식으로 쓴다."""
        if not texts:
            return []
        output = self._model.encode(
            texts,
            batch_size=8,
            max_length=MAX_LENGTH,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        return [
            Embedding(
                dense=dense.tolist(),
                sparse_indices=[int(token_id) for token_id in weights],
                sparse_values=[float(weight) for weight in weights.values()],
            )
            for dense, weights in zip(output["dense_vecs"], output["lexical_weights"])
        ]


@lru_cache(maxsize=1)
def get_embedder() -> BgeM3Embedder:
    return BgeM3Embedder(settings.embedding_device)


class BgeReranker:
    def __init__(self, device: str) -> None:
        from FlagEmbedding import FlagReranker

        self._model = FlagReranker(RERANKER_MODEL_NAME, devices=device, use_fp16=False)

    def score(self, query: str, passages: list[str]) -> list[float]:
        """질문과 각 본문의 관련도를 0~1로 채점한다(입력 순서 유지)."""
        if not passages:
            return []
        scores = self._model.compute_score(
            [(query, passage) for passage in passages],
            batch_size=8,
            max_length=MAX_LENGTH,
            normalize=True,
        )
        return [float(score) for score in scores]


@lru_cache(maxsize=1)
def get_reranker() -> BgeReranker:
    return BgeReranker(settings.embedding_device)
