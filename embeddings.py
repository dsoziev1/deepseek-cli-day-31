#!/usr/bin/env python3
"""Шаг 2 — генерация эмбеддингов (День 21).

Единый интерфейс Embedder за двумя бэкендами (оба на выбор в меню):

  * fastembed              — BAAI/bge-small-en-v1.5, ONNX, без torch, dim=384.
                             Дефолт: лёгкая установка, быстрый CPU.
  * sentence-transformers  — all-MiniLM-L6-v2, dim=384 (тянет torch).

Оба бэкенда при ПЕРВОМ запуске скачивают модель с HuggingFace (~50-100 МБ),
дальше берут её из локального кэша HF.

Векторы сразу L2-НОРМИРУЕМ: тогда косинусная близость = скалярное
произведение, а значит и numpy-поиск, и FAISS IndexFlatIP считают одно и
то же. Тот же Embedder эмбеддит и поисковый запрос — модель обязана
совпадать с той, что строила индекс.

Кэш: эмбеддинги чанков кэшируются по хэшу (имя_модели + список текстов),
чтобы повторная сборка индекса не пересчитывала векторы.
"""

from __future__ import annotations

import hashlib
import sys
import time

import numpy as np

from config import CACHE_DIR, EMBEDDERS


class Embedder:
    """Обёртка над конкретным бэкендом эмбеддингов."""

    def __init__(self, name: str):
        if name not in EMBEDDERS:
            raise KeyError(f"Неизвестный эмбеддер: {name}. Есть: {list(EMBEDDERS)}")
        self.name = name
        self.backend, self.model_name, self.dim = EMBEDDERS[name]
        self._model = None  # ленивая инициализация (модель грузим при первом embed)

    # --- ленивая загрузка модели -------------------------------------------
    def _ensure_model(self):
        if self._model is not None:
            return
        if self.backend == "fastembed":
            try:
                from fastembed import TextEmbedding
            except ImportError as e:
                raise RuntimeError(
                    "Нет пакета fastembed. Установите: pip install fastembed"
                ) from e
            # threads: сколько потоков onnxruntime (intra-op) даём одной модели.
            # По умолчанию — все ядра CPU; переопределяется EMBED_THREADS.
            import os
            et = os.getenv("EMBED_THREADS")
            threads = int(et) if et else (os.cpu_count() or 4)
            print(f"  [embed] загрузка fastembed:{self.model_name} "
                  f"(threads={threads}) ...")
            self._model = TextEmbedding(model_name=self.model_name, threads=threads)
        elif self.backend == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError(
                    "Нет пакета sentence-transformers. "
                    "Установите: pip install sentence-transformers"
                ) from e
            print(f"  [embed] загрузка sentence-transformers:{self.model_name} ...")
            self._model = SentenceTransformer(self.model_name)
        elif self.backend == "ollama":
            # «Модель» для ollama — это просто HTTP-клиент; проверяем, что
            # сервер жив и нужная модель скачана.
            import httpx
            from config import OLLAMA_URL
            try:
                tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()
            except Exception as e:
                raise RuntimeError(
                    f"Ollama-сервер недоступен на {OLLAMA_URL}. "
                    f"Запустите `ollama serve`. ({e})") from e
            names = {m["name"].split(":")[0] for m in tags.get("models", [])}
            if self.model_name.split(":")[0] not in names:
                raise RuntimeError(
                    f"Модель '{self.model_name}' не скачана. "
                    f"Выполните: ollama pull {self.model_name}")
            print(f"  [embed] Ollama:{self.model_name} @ {OLLAMA_URL}")
            self._model = OLLAMA_URL
        else:
            raise ValueError(f"Неизвестный backend: {self.backend}")

    # --- эмбеддинги через локальный Ollama ----------------------------------
    def _encode_ollama(self, texts: list[str]) -> np.ndarray:
        import httpx
        url = self._model  # базовый OLLAMA_URL
        vecs = []
        n = len(texts)
        t0 = time.time()
        with httpx.Client(timeout=300.0) as client:
            i = 0
            while i < n:
                batch = texts[i:i + 16]
                try:  # новый батч-эндпоинт /api/embed
                    r = client.post(f"{url}/api/embed",
                                    json={"model": self.model_name, "input": batch})
                    r.raise_for_status()
                    emb = r.json()["embeddings"]
                except Exception:  # фолбэк: старый /api/embeddings по одному
                    emb = []
                    for t in batch:
                        rr = client.post(f"{url}/api/embeddings",
                                         json={"model": self.model_name, "prompt": t})
                        rr.raise_for_status()
                        emb.append(rr.json()["embedding"])
                vecs.extend(emb)
                i += len(batch)
                self._progress(min(i, n), n, t0)
        sys.stderr.write("\n")
        return np.array(vecs, dtype=np.float32)

    # --- индикатор прогресса ------------------------------------------------
    @staticmethod
    def _progress(done: int, total: int, t0: float) -> None:
        frac = done / total if total else 1.0
        bar = "#" * int(frac * 30)
        elapsed = time.time() - t0
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else 0.0
        sys.stderr.write(
            f"\r  [embed] {done:>5}/{total} [{bar:<30}] "
            f"{frac * 100:4.0f}%  {rate:4.1f} чанк/с  ETA {eta:4.0f}s")
        sys.stderr.flush()

    # --- сырое кодирование (с прогрессом) -----------------------------------
    def _encode(self, texts: list[str], progress: bool = True) -> np.ndarray:
        self._ensure_model()
        n = len(texts)
        # для одиночных запросов (поиск) бар не рисуем — только для батчей
        progress = progress and n > 1
        if self.backend == "ollama":
            return self._encode_ollama(texts)
        if self.backend == "fastembed":
            # fastembed.embed() — генератор (по одному вектору на текст):
            # потребляем его вручную и (по желанию) рисуем прогресс-бар.
            # parallel=None: одна ONNX-сессия (onnxruntime сама распараллеливает
            # по ядрам CPU). Многопроцессный режим (parallel=0/N) поднимает по
            # копии модели на процесс → oversubscription ядер и х8 памяти без
            # выигрыша, поэтому по умолчанию НЕ используем. Можно принудительно
            # включить через EMBED_PARALLEL.
            import os
            env_par = os.getenv("EMBED_PARALLEL")
            parallel = int(env_par) if env_par not in (None, "") else None
            vecs = []
            t0 = time.time()
            for i, v in enumerate(
                    self._model.embed(texts, batch_size=256, parallel=parallel), 1):
                vecs.append(v)
                if progress and (i == n or i % 128 == 0):
                    self._progress(i, n, t0)
            if progress:
                sys.stderr.write("\n")
            return np.array(vecs, dtype=np.float32)
        else:  # sentence_transformers — свой tqdm-бар
            return self._model.encode(
                texts, batch_size=64, show_progress_bar=progress,
                convert_to_numpy=True,
            ).astype(np.float32)

    @staticmethod
    def _l2norm(vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    # --- публичное API ------------------------------------------------------
    def embed(self, texts: list[str], use_cache: bool = True) -> np.ndarray:
        """Вернуть L2-нормированную матрицу (N, dim). С дисковым кэшем."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        key = hashlib.sha1(
            (self.name + "\x00" + "\x00".join(texts)).encode("utf-8")
        ).hexdigest()[:16]
        cache_file = CACHE_DIR / f"emb_{self.name}_{key}.npy"
        if use_cache and cache_file.is_file():
            print(f"  [embed] кэш-хит: {cache_file.name}")
            return np.load(cache_file)

        t0 = time.time()
        vecs = self._l2norm(self._encode(texts))
        print(f"  [embed] {len(texts)} чанков -> ({vecs.shape}) "
              f"за {time.time() - t0:.1f}s")
        if use_cache:
            np.save(cache_file, vecs)
        return vecs

    def embed_query(self, query: str) -> np.ndarray:
        """Эмбеддинг одного запроса (без кэша и без прогресс-бара)."""
        return self._l2norm(self._encode([query], progress=False))[0]
