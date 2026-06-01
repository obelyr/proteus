"""Vector + keyword store for the skills library — default backend is sqlite-vec (vec0 + FTS5).

The store keeps, per skill: its ``name`` (unique key), ``description`` (the embedded + FTS-indexed text),
the on-disk ``path``, and the description's embedding. Retrieval is **hybrid**: a semantic KNN over the
``vec0`` virtual table and a keyword search over the ``FTS5`` table, fused with **Reciprocal Rank Fusion
(RRF)**. Both indexes live in the *same* SQLite database (the sqlite-vec recommendation).

The registry depends on the abstract ``SkillStore`` so the backend is swappable (modularity rule); the
default ``SqliteVecStore`` is the concrete sqlite-vec implementation. Embeddings are computed by the caller
(the registry, via an ``Embedder``) and passed in — the store is backend plumbing, not a model client.
"""

from __future__ import annotations

import abc
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SkillRow:
    name: str
    description: str
    path: str


@dataclass
class ScoredSkill:
    name: str
    description: str
    path: str
    score: float


class SkillStore(abc.ABC):
    """Abstract skills index: upsert a skill + its embedding; hybrid search; get; delete."""

    @abc.abstractmethod
    def upsert(self, row: SkillRow, embedding: list[float]) -> None: ...

    @abc.abstractmethod
    def get(self, name: str) -> SkillRow | None: ...

    @abc.abstractmethod
    def delete(self, name: str) -> None: ...

    @abc.abstractmethod
    def names(self) -> list[str]: ...

    @abc.abstractmethod
    def search(self, query_embedding: list[float], query_text: str, k: int) -> list[ScoredSkill]: ...


def _serialize_f32(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


class SqliteVecStore(SkillStore):
    """sqlite-vec backed store: a ``vec0`` KNN table + an ``FTS5`` keyword table, fused with RRF."""

    def __init__(self, db_path: Path | str, dim: int, *, rrf_k: int = 60) -> None:
        import sqlite_vec

        self._dim = dim
        self._rrf_k = rrf_k
        self._db = sqlite3.connect(str(db_path))
        self._db.enable_load_extension(True)
        sqlite_vec.load(self._db)
        self._db.enable_load_extension(False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS skills ("
            "  rowid INTEGER PRIMARY KEY AUTOINCREMENT,"
            "  name TEXT UNIQUE NOT NULL,"
            "  description TEXT NOT NULL,"
            "  path TEXT NOT NULL)"
        )
        self._db.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS skills_vec USING vec0("
            f"  embedding float[{self._dim}])"
        )
        self._db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS skills_fts USING fts5("
            "  name, description)"
        )
        self._db.commit()

    def _rowid_for(self, name: str) -> int | None:
        cur = self._db.execute("SELECT rowid FROM skills WHERE name = ?", (name,))
        row = cur.fetchone()
        return row[0] if row else None

    def upsert(self, row: SkillRow, embedding: list[float]) -> None:
        if len(embedding) != self._dim:
            raise ValueError(f"embedding dim {len(embedding)} != store dim {self._dim}")
        existing = self._rowid_for(row.name)
        if existing is not None:
            self.delete(row.name)
        cur = self._db.execute(
            "INSERT INTO skills(name, description, path) VALUES (?, ?, ?)",
            (row.name, row.description, row.path),
        )
        rowid = cur.lastrowid
        self._db.execute(
            "INSERT INTO skills_vec(rowid, embedding) VALUES (?, ?)",
            (rowid, _serialize_f32(embedding)),
        )
        self._db.execute(
            "INSERT INTO skills_fts(rowid, name, description) VALUES (?, ?, ?)",
            (rowid, row.name, row.description),
        )
        self._db.commit()

    def get(self, name: str) -> SkillRow | None:
        cur = self._db.execute(
            "SELECT name, description, path FROM skills WHERE name = ?", (name,)
        )
        r = cur.fetchone()
        return SkillRow(name=r[0], description=r[1], path=r[2]) if r else None

    def delete(self, name: str) -> None:
        rowid = self._rowid_for(name)
        if rowid is None:
            return
        self._db.execute("DELETE FROM skills WHERE rowid = ?", (rowid,))
        self._db.execute("DELETE FROM skills_vec WHERE rowid = ?", (rowid,))
        self._db.execute("DELETE FROM skills_fts WHERE rowid = ?", (rowid,))
        self._db.commit()

    def names(self) -> list[str]:
        cur = self._db.execute("SELECT name FROM skills ORDER BY name")
        return [r[0] for r in cur.fetchall()]

    def _semantic_ranking(self, query_embedding: list[float], k: int) -> list[int]:
        cur = self._db.execute(
            "SELECT rowid FROM skills_vec WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
            (_serialize_f32(query_embedding), k),
        )
        return [r[0] for r in cur.fetchall()]

    def _keyword_ranking(self, query_text: str, k: int) -> list[int]:
        match = _fts_query(query_text)
        if not match:
            return []
        try:
            cur = self._db.execute(
                "SELECT rowid FROM skills_fts WHERE skills_fts MATCH ? ORDER BY rank LIMIT ?",
                (match, k),
            )
            return [r[0] for r in cur.fetchall()]
        except sqlite3.OperationalError:
            return []

    def search(self, query_embedding: list[float], query_text: str, k: int) -> list[ScoredSkill]:
        """Hybrid search: fuse semantic-KNN and keyword rankings with Reciprocal Rank Fusion."""
        # Pull a few extra from each arm so fusion has material to work with.
        pool = max(k * 3, k)
        sem = self._semantic_ranking(query_embedding, pool)
        kw = self._keyword_ranking(query_text, pool)

        scores: dict[int, float] = {}
        for ranking in (sem, kw):
            for rank, rowid in enumerate(ranking):
                scores[rowid] = scores.get(rowid, 0.0) + 1.0 / (self._rrf_k + rank + 1)

        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        results: list[ScoredSkill] = []
        for rowid, score in ordered:
            cur = self._db.execute(
                "SELECT name, description, path FROM skills WHERE rowid = ?", (rowid,)
            )
            r = cur.fetchone()
            if r:
                results.append(ScoredSkill(name=r[0], description=r[1], path=r[2], score=score))
        return results

    def close(self) -> None:
        self._db.close()


_FTS_SPECIAL = set('"().*:^')


def _fts_query(text: str) -> str:
    """Build a safe FTS5 OR-query from free text (quote each alnum token; drop punctuation)."""
    tokens = []
    for raw in text.split():
        tok = "".join(ch for ch in raw if ch not in _FTS_SPECIAL).strip()
        if tok:
            tokens.append(f'"{tok}"')
    return " OR ".join(tokens)
