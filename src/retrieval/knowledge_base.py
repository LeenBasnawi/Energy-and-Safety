"""
knowledge_base.py — TF-IDF retrieval engine for the Energy & Safety project.

Prototype project guidance only. Not an approved site SOP, not a certified
safety standard, and not a substitute for facility-specific procedures.
All operational decisions require authorised human approval.

Loads the three corpus Markdown files from knowledge/, chunks them by Markdown
heading, fits a single TF-IDF index at init time, and exposes retrieve().

No external dependencies beyond scikit-learn (already pinned in requirements.txt).
No embeddings. No vector database. No network calls.
"""

from __future__ import annotations

import os
import re
import pathlib
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CORPUS_DISCLAIMER = (
    "Prototype project guidance only. Not an approved site SOP, not a certified "
    "safety standard, and not a substitute for facility-specific procedures."
)

# Allowed source IDs — exactly three corpus files.
_ALLOWED_SOURCE_IDS = {
    "model_limitations",
    "risk_classification_guidance",
    "sensor_data_requirements",
}

# Mapping from source_id to a human-readable document title.
_SOURCE_TITLES = {
    "model_limitations": "Model Limitations and Scope",
    "risk_classification_guidance": "Risk Classification Guidance",
    "sensor_data_requirements": "Sensor Data Requirements",
}

# Minimum cosine similarity to include a result.
_MIN_SCORE = 0.10

# Maximum excerpt length in characters.
_MAX_EXCERPT = 300

# ---------------------------------------------------------------------------
# SOP / site-procedure safeguard
# ---------------------------------------------------------------------------
# Queries that explicitly request approved operational/safety procedures must
# return NO_RELEVANT_GUIDANCE.  The corpus contains no such procedures.

_SOP_PATTERNS = re.compile(
    r"\b("
    r"shutdown\s+procedure|isolation\s+procedure|emergency\s+procedure|"
    r"emergency\s+response|evacuation\s+procedure|lockout|tagout|"
    r"permit\s+to\s+work|safe\s+work|maintenance\s+standard|"
    r"valve\s+isolation|well\s+isolation|isolation\s+valve|"
    r"approved\s+procedure|site\s+procedure|site\s+sop|"
    r"operating\s+procedure|standard\s+operating"
    r")\b",
    re.IGNORECASE,
)

# Domain vocabulary guard
# ---------------------------------------------------------------------------
# TF-IDF can produce spurious low scores on completely off-domain queries due
# to common English stop-word co-occurrence.  If a query contains no word that
# belongs to the project domain vocabulary, return NO_RELEVANT_GUIDANCE before
# running TF-IDF — this is cheaper and more principled than raising the
# global threshold (which would make paraphrased relevant queries brittle).

_DOMAIN_TOKENS = re.compile(
    r"\b("
    r"model|limit|scope|binary|classif|risk|medium|high|low|threshold|"
    r"probabilit|alarm|flow|instabilit|instability|normal|prediction|"
    r"sensor|sample|p.?tpt|pressure|window|well|imputation|nan|finite|"
    r"inferenc|feature|v6|compact|prototype|evidence|review|autonomous"
    r")\b",
    re.IGNORECASE,
)


def _is_sop_query(query: str) -> bool:
    """Return True if the query is explicitly asking for a site procedure/SOP."""
    return bool(_SOP_PATTERNS.search(query))


def _has_domain_terms(query: str) -> bool:
    """Return True if the query contains at least one project domain term."""
    return bool(_DOMAIN_TOKENS.search(query))


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _chunk_markdown(source_id: str, text: str) -> list[dict[str, str]]:
    """
    Split a Markdown document into chunks at each heading (## or ###).

    Each chunk retains:
        source_id  — allowed ID string
        title      — document-level title
        section    — heading of this chunk
        text       — body text of this chunk (stripped)

    The document preamble (before the first heading) is attached to a
    pseudo-section named "Overview".
    """
    doc_title = _SOURCE_TITLES[source_id]
    chunks: list[dict[str, str]] = []

    # Split on lines that start with one or more '#' followed by a space.
    lines = text.split("\n")
    current_section = "Overview"
    current_lines: list[str] = []

    for line in lines:
        heading_match = re.match(r"^#{1,6}\s+(.+)$", line)
        if heading_match:
            # Flush the current accumulated lines as a chunk.
            body = "\n".join(current_lines).strip()
            if body:
                chunks.append(
                    {
                        "source_id": source_id,
                        "title": doc_title,
                        "section": current_section,
                        "text": body,
                    }
                )
            current_section = heading_match.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)

    # Flush remaining lines.
    body = "\n".join(current_lines).strip()
    if body:
        chunks.append(
            {
                "source_id": source_id,
                "title": doc_title,
                "section": current_section,
                "text": body,
            }
        )

    return chunks


# ---------------------------------------------------------------------------
# KnowledgeBase class
# ---------------------------------------------------------------------------

class KnowledgeBase:
    """
    TF-IDF knowledge base over the three project corpus Markdown files.

    Loads and indexes the corpus once at construction time.  retrieve() is
    deterministic: identical queries return identical ordering and scores.
    """

    def __init__(self, knowledge_dir: str | None = None) -> None:
        """
        Parameters
        ----------
        knowledge_dir:
            Path to the directory containing the three corpus .md files.
            Defaults to the ``knowledge/`` directory at the project root
            (two levels above this file: src/retrieval/ → src/ → project root).
        """
        if knowledge_dir is None:
            # Resolve relative to this file: src/retrieval/knowledge_base.py
            # → project_root/knowledge/
            here = pathlib.Path(__file__).resolve().parent  # src/retrieval/
            project_root = here.parent.parent               # project root
            knowledge_dir = str(project_root / "knowledge")

        self._knowledge_dir = knowledge_dir
        self._chunks: list[dict[str, str]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None

        self._load_and_index()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_and_index(self) -> None:
        """Load all corpus files, chunk by heading, fit TF-IDF index once."""
        kdir = pathlib.Path(self._knowledge_dir)

        # Only load the three authorised source files.
        source_file_map = {
            "model_limitations": kdir / "model_limitations.md",
            "risk_classification_guidance": kdir / "risk_classification_guidance.md",
            "sensor_data_requirements": kdir / "sensor_data_requirements.md",
        }

        all_chunks: list[dict[str, str]] = []
        for source_id, filepath in source_file_map.items():
            if not filepath.exists():
                raise FileNotFoundError(
                    f"Corpus file not found: {filepath.name} "
                    f"(expected in knowledge/). "
                    "Re-run PHASE 2B STEP 1 setup."
                )
            raw_text = filepath.read_text(encoding="utf-8")
            all_chunks.extend(_chunk_markdown(source_id, raw_text))

        if not all_chunks:
            raise RuntimeError("Knowledge corpus is empty after loading.")

        self._chunks = all_chunks

        # Fit TF-IDF on all chunk texts — once only.
        texts = [c["text"] for c in self._chunks]
        self._vectorizer = TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(texts)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def chunk_count(self) -> int:
        """Total number of indexed chunks."""
        return len(self._chunks)

    def retrieve(self, query: str, top_k: int = 3) -> dict[str, Any]:
        """
        Retrieve the most relevant chunks for a query.

        Parameters
        ----------
        query:
            Non-empty text query.
        top_k:
            Maximum number of results to return.  Capped to available chunks.

        Returns
        -------
        dict with keys:
            query, results, knowledge_status, corpus_disclaimer

        Raises
        ------
        ValueError:
            If query is empty/whitespace or top_k is not a positive integer.
        """
        # --- Input validation ---
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string containing non-whitespace text.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        # Cap top_k to available chunks.
        effective_top_k = min(top_k, len(self._chunks))

        # --- SOP safeguard ---
        # Queries explicitly requesting site procedures must not return
        # project prototype documentation as though it answers them.
        if _is_sop_query(query):
            return {
                "query": query,
                "results": [],
                "knowledge_status": "NO_RELEVANT_GUIDANCE",
                "corpus_disclaimer": CORPUS_DISCLAIMER,
            }

        # --- Domain vocabulary guard ---
        # Queries with no domain terms at all (e.g. general-knowledge questions)
        # cannot have relevant answers in this corpus.  Return early rather than
        # relying solely on the cosine threshold to filter them out — TF-IDF can
        # produce spurious sub-threshold hits on common English words.
        if not _has_domain_terms(query):
            return {
                "query": query,
                "results": [],
                "knowledge_status": "NO_RELEVANT_GUIDANCE",
                "corpus_disclaimer": CORPUS_DISCLAIMER,
            }

        # --- Retrieval ---
        try:
            query_vec = self._vectorizer.transform([query])
            scores = cosine_similarity(query_vec, self._tfidf_matrix)[0]
        except Exception:
            # Return a stable safe response without exposing internals.
            return {
                "query": query,
                "results": [],
                "knowledge_status": "RETRIEVAL_ERROR",
                "corpus_disclaimer": CORPUS_DISCLAIMER,
            }

        # Sort descending by score, apply threshold, cap to effective_top_k.
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        results = []
        for idx, raw_score in ranked[:effective_top_k]:
            if raw_score < _MIN_SCORE:
                break
            chunk = self._chunks[idx]
            # Build excerpt: strip Markdown syntax, truncate to _MAX_EXCERPT chars.
            excerpt = _make_excerpt(chunk["text"])
            results.append(
                {
                    "source_id": chunk["source_id"],
                    "title": chunk["title"],
                    "section": chunk["section"],
                    "excerpt": excerpt,
                    "score": round(float(raw_score), 3),
                }
            )

        knowledge_status = "FOUND" if results else "NO_RELEVANT_GUIDANCE"

        return {
            "query": query,
            "results": results,
            "knowledge_status": knowledge_status,
            "corpus_disclaimer": CORPUS_DISCLAIMER,
        }


# ---------------------------------------------------------------------------
# Excerpt helper
# ---------------------------------------------------------------------------

def _make_excerpt(text: str) -> str:
    """
    Return a plain-text excerpt from a chunk body, max _MAX_EXCERPT characters.

    Strips leading Markdown decoration (>, *, -, |, #) but does NOT fabricate
    or reorder text.  Whitespace is normalised.
    """
    # Remove blockquote markers and table pipes; normalise whitespace.
    cleaned_lines = []
    for line in text.split("\n"):
        line = line.strip()
        # Skip pure Markdown decoration lines.
        if re.match(r"^[>\-\*\#|]{0,3}\s*$", line):
            continue
        # Strip leading >, |, * bullet markers.
        line = re.sub(r"^[>|*\-]\s*", "", line)
        if line:
            cleaned_lines.append(line)

    flat = " ".join(cleaned_lines)
    # Collapse runs of whitespace.
    flat = re.sub(r"\s+", " ", flat).strip()

    if len(flat) <= _MAX_EXCERPT:
        return flat
    # Truncate at a word boundary.
    truncated = flat[: _MAX_EXCERPT]
    last_space = truncated.rfind(" ")
    if last_space > _MAX_EXCERPT // 2:
        truncated = truncated[:last_space]
    return truncated + "…"


# ---------------------------------------------------------------------------
# Module-level singleton and public retrieve() function
# ---------------------------------------------------------------------------

_kb: KnowledgeBase | None = None


def _get_kb() -> KnowledgeBase:
    """Return the module-level singleton KnowledgeBase, initialising on first call."""
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb


def retrieve(query: str, top_k: int = 3) -> dict[str, Any]:
    """
    Retrieve the most relevant knowledge chunks for a query.

    This is the primary public API.  The KnowledgeBase is initialised once and
    reused across calls.  Identical queries return identical results.

    Parameters
    ----------
    query:
        Non-empty text query.  Must contain non-whitespace characters.
    top_k:
        Maximum number of results.  Must be a positive integer.
        Capped safely to the number of available chunks.

    Returns
    -------
    dict:
        {
            "query": str,
            "results": list[dict],   # may be empty
            "knowledge_status": "FOUND" | "NO_RELEVANT_GUIDANCE" | "RETRIEVAL_ERROR",
            "corpus_disclaimer": str,
        }

    Raises
    ------
    ValueError:
        If query is empty/whitespace or top_k is not a positive integer.
    """
    return _get_kb().retrieve(query, top_k)
