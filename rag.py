"""In-memory BM25 retrieval for small document collections."""

from __future__ import annotations

import re
import string
from collections.abc import Iterator
from dataclasses import dataclass
from heapq import nlargest
from pathlib import Path

from rank_bm25 import BM25Okapi

# --- RAG Configuration ---

MAX_CHUNK_CHARS = 500
_TOKEN_RE = re.compile(r"[\wáéíóúüñ]+", re.IGNORECASE)
_PUNCTUATION_RE = re.compile(rf"[{re.escape(string.punctuation)}¿¡«»“”]")
_FRONT_MATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)
_SPANISH_STOPWORDS = frozenset(
    {
        "a", "al", "algo", "ante", "antes", "como", "con", "contra", "cual",
        "cuando", "cuándo", "de", "del", "desde", "donde", "dónde", "durante",
        "e", "el", "ella",
        "ellas", "ellos", "en", "entre", "era", "eres", "es", "esa", "ese",
        "eso", "esta", "está", "este", "esto", "fue", "fueron", "ha", "habia", "había", "han",
        "hasta", "hay", "la", "las", "le", "les", "lo", "los", "mas", "me",
        "mi", "mis", "muy", "ni", "nos", "o", "para", "pero", "por", "porque",
        "que", "qué", "quien", "quién", "se", "sea", "ser", "si", "sí",
        "sobre", "su", "sus", "tambien", "también", "te", "ti", "tiene",
        "todo", "tu", "tus", "un", "una",
        "uno", "unos", "y", "ya",
    }
)


# --- Retrieved Chunk ---

@dataclass
class RetrievedChunk:
    """Retrieved excerpt with its source and normalized BM25 score.

    Attributes:
        content: Text of the document excerpt.
        source: Name of the source document.
        score: Normalized BM25 relevance score.
        chunk_id: Identifier assigned to the excerpt within its source.
    """

    content: str
    source: str
    score: float
    chunk_id: str = ""


# --- Tokenization and Chunking ---

def _tokenize(text: str) -> list[str]:
    """Normalize Spanish text and remove common stop words.

    Args:
        text: Document or query text in Spanish.

    Returns:
        Lowercase tokens after removing punctuation, stop words, and single characters.
    """
    normalized = _PUNCTUATION_RE.sub(" ", text.lower())
    return [
        token
        for token in _TOKEN_RE.findall(normalized)
        if len(token) > 1 and token not in _SPANISH_STOPWORDS
    ]


def chunk_by_paragraphs(text: str, max_size: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split text at paragraph and sentence boundaries while limiting chunk size.

    Args:
        text: Document text to divide into excerpts.
        max_size: Positive character limit for each excerpt.

    Returns:
        A list of excerpts in their original document order.

    Raises:
        ValueError: If max_size is less than one.
    """
    if max_size < 1:
        raise ValueError("max_size debe ser mayor que cero.")

    chunks: list[str] = []
    paragraphs = (part.strip() for part in re.split(r"\n\s*\n", text))

    for paragraph in paragraphs:
        if not paragraph:
            continue

        buffer = ""
        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(sentence) <= max_size:
                candidate = f"{buffer} {sentence}".strip()
                if len(candidate) <= max_size:
                    buffer = candidate
                else:
                    if buffer:
                        chunks.append(buffer)
                    buffer = sentence
                continue

            if buffer:
                chunks.append(buffer)
                buffer = ""

            # Split long sentences by word and split oversized words by character.
            piece = ""
            for word in sentence.split():
                if len(word) > max_size:
                    if piece:
                        chunks.append(piece)
                        piece = ""
                    chunks.extend(
                        word[offset : offset + max_size]
                        for offset in range(0, len(word), max_size)
                    )
                    continue

                candidate = f"{piece} {word}".strip()
                if len(candidate) <= max_size:
                    piece = candidate
                else:
                    if piece:
                        chunks.append(piece)
                    piece = word
            if piece:
                chunks.append(piece)

        if buffer:
            chunks.append(buffer)

    return chunks


# --- BM25 Index ---

class MiniRAG:
    """Index text and Markdown documents in memory and retrieve excerpts with BM25.

    Attributes:
        data_dir: Directory used to discover default documents.
        chunks: Indexed document excerpts.
        index: BM25 index, or None if there are no tokenized excerpts.
    """

    SUPPORTED_SUFFIXES = frozenset({".txt", ".md"})

    def __init__(
        self,
        data_dir: str | Path = "data",
        *,
        paths: list[Path] | None = None,
        uploaded_document: tuple[str, str] | None = None,
    ) -> None:
        """Build the index from local files and an optional in-memory upload.

        Args:
            data_dir: Directory to scan when paths is None.
            paths: Optional explicit list of local document paths.
            uploaded_document: Optional (file name, decoded text) pair held in memory.

        Returns:
            None. Initializes the instance and builds its index.
        """
        self.data_dir = Path(data_dir)
        self.chunks: list[RetrievedChunk] = []
        self.index: BM25Okapi | None = None
        paths = self.document_paths(self.data_dir) if paths is None else paths
        self._ingest(self._documents(paths, uploaded_document))

    @classmethod
    def document_paths(cls, data_dir: Path) -> list[Path]:
        """List supported document files in a stable order.

        Args:
            data_dir: Directory to scan for .txt and .md files.

        Returns:
            Sorted paths to supported files, or an empty list if the directory is absent.
        """
        if not data_dir.is_dir():
            return []
        return sorted(
            path
            for path in data_dir.iterdir()
            if path.suffix.lower() in cls.SUPPORTED_SUFFIXES and path.is_file()
        )

    @staticmethod
    def _documents(
        paths: list[Path], uploaded_document: tuple[str, str] | None
    ) -> Iterator[tuple[str, str]]:
        """Yield each available UTF-8 document and the optional in-memory upload.

        Args:
            paths: Local files to read as UTF-8.
            uploaded_document: Optional (file name, decoded text) pair to yield last.

        Returns:
            An iterator of (file name, document text) pairs.
        """
        for path in paths:
            try:
                yield path.name, path.read_text(encoding="utf-8", errors="ignore")
            except FileNotFoundError:
                continue
        if uploaded_document is not None:
            yield uploaded_document

    def _ingest(self, documents: Iterator[tuple[str, str]]) -> None:
        """Tokenize excerpts and build the BM25 index.

        Args:
            documents: Iterator of (file name, document text) pairs.

        Returns:
            None. Populates the chunk list and builds the index when tokens are available.
        """
        tokenized_chunks = []
        for name, text in documents:
            path = Path(name)
            if path.suffix.lower() == ".md":
                text = _FRONT_MATTER_RE.sub("", text, count=1)

            for index, content in enumerate(chunk_by_paragraphs(text)):
                tokens = _tokenize(content)
                if tokens:
                    tokenized_chunks.append(tokens)
                    self.chunks.append(
                        RetrievedChunk(
                            content=content,
                            source=name,
                            score=0.0,
                            chunk_id=f"{path.stem}-{index}",
                        )
                    )

        if tokenized_chunks:
            self.index = BM25Okapi(tokenized_chunks)

    @staticmethod
    def _tokens(text: str) -> list[str]:
        """Preserve the previous MiniRAG tokenization interface.

        Args:
            text: Document or query text to tokenize.

        Returns:
            The normalized tokens used by BM25.
        """
        return _tokenize(text)

    # --- Retrieval and Ranking ---
    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        """Return up to k relevant excerpts with scores normalized to the range [0, 1].

        Args:
            query: Search text to match against the indexed excerpts.
            k: Maximum number of results to return.

        Returns:
            Ranked excerpts with normalized scores, or an empty list if no
                excerpt has a positive score.
        """
        if self.index is None or not self.chunks or k <= 0:
            return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        scores = self.index.get_scores(tokens)
        max_score = max(scores, default=0.0)
        if max_score <= 0:
            return []

        # Select the top k scores without sorting the entire corpus.
        ranked_indices = nlargest(k, range(len(scores)), key=scores.__getitem__)
        results: list[RetrievedChunk] = []
        for index in ranked_indices:
            if scores[index] <= 0:
                break
            chunk = self.chunks[index]
            results.append(
                RetrievedChunk(
                    content=chunk.content,
                    source=chunk.source,
                    score=float(scores[index] / max_score),
                    chunk_id=chunk.chunk_id,
                )
            )
        return results

    def count(self) -> int:
        """Return the number of indexed excerpts.

        Returns:
            The number of excerpts stored in this index.
        """
        return len(self.chunks)
