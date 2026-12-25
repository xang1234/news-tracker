"""
Keyword Extraction Service using TextRank algorithm.

Provides keyword extraction for financial news content using the pure-Rust
``rapid_textrank.BaseTextRank`` engine by default (zero spaCy pipeline overhead
and zero spaCy StringStore memory growth), with graceful compatibility if a
custom spaCy pipeline is explicitly injected onto ``self._nlp``.

Architecture:
- Lazy initialization on first extract() call
- Pure-Rust BaseTextRank fast path (no spaCy/JSON round-trip)
- Graceful degradation (returns empty list on errors)
- Configurable via environment variables (KEYWORDS_*)
"""

import contextlib
import logging
from typing import Any

from src.keywords.config import KeywordsConfig
from src.keywords.schemas import ExtractedKeyword

logger = logging.getLogger(__name__)


class KeywordsService:
    """
    Keyword extraction service using TextRank algorithm.

    Extracts important keywords and phrases from text using the
    rapid-textrank library, which implements the TextRank algorithm for
    unsupervised keyword extraction.

    Usage:
        >>> service = KeywordsService()
        >>> keywords = service.extract_sync("Nvidia announced HBM3E support for H200 GPUs")
        >>> for kw in keywords:
        ...     print(f"{kw.rank}. {kw.text} (score: {kw.score:.3f})")
        1. HBM3E support (score: 0.125)
        2. H200 GPUs (score: 0.108)
        3. Nvidia (score: 0.095)

    Note:
        The extractor is loaded lazily on first extract() call to avoid
        startup overhead when keyword extraction is disabled.
    """

    def __init__(
        self,
        config: KeywordsConfig | None = None,
    ):
        """
        Initialize keywords service.

        Args:
            config: Keywords configuration. If None, uses default config.
        """
        self.config = config or KeywordsConfig()
        self._nlp: Any = None
        self._extractor: Any = None
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        """Check if the keyword extractor is loaded."""
        return self._initialized

    def _initialize(self) -> None:
        """
        Initialize the pure-Rust rapid_textrank BaseTextRank extractor.

        This is called lazily on first extract() call.
        """
        if self._initialized:
            return

        if self._nlp is not None:
            self._initialized = True
            return

        try:
            from rapid_textrank import BaseTextRank
        except ImportError as e:
            logger.error(
                "rapid-textrank is required for keyword extraction. "
                "Install with: pip install rapid-textrank"
            )
            raise ImportError(
                "rapid-textrank is required for keyword extraction. "
                "Install with: pip install rapid-textrank"
            ) from e

        self._extractor = BaseTextRank(
            top_n=self.config.top_n,
            language=self.config.language,
        )
        self._initialized = True
        logger.info("Keywords service initialized with rapid_textrank BaseTextRank")

    def _phrases_to_keywords(self, phrases: Any) -> list[ExtractedKeyword]:
        """Convert rapid_textrank Phrase objects into ExtractedKeyword items."""
        keywords: list[ExtractedKeyword] = []
        rank = 0
        for phrase in phrases[: self.config.top_n]:
            if phrase.score < self.config.min_score:
                continue

            rank += 1
            lemma = getattr(phrase, "lemma", None) or phrase.text.lower()
            count = getattr(phrase, "count", 1)

            keywords.append(
                ExtractedKeyword(
                    text=str(phrase.text),
                    score=float(phrase.score),
                    rank=rank,
                    lemma=str(lemma),
                    count=int(count),
                    metadata={"algorithm": "rapid_textrank"},
                )
            )
        return keywords

    def _spacy_memory_zone(self):
        """Return spaCy's memory_zone() context manager when available."""
        memory_zone = getattr(self._nlp, "memory_zone", None)
        return memory_zone() if callable(memory_zone) else contextlib.nullcontext()

    def extract_sync(self, text: str) -> list[ExtractedKeyword]:
        """
        Extract keywords from text (synchronous).

        Args:
            text: Text to extract keywords from.

        Returns:
            List of extracted ExtractedKeyword objects, sorted by score descending.
        """
        if not text or (isinstance(text, str) and not text.strip()):
            return []

        # Lazy initialization
        if not self._initialized:
            try:
                self._initialize()
            except ImportError:
                logger.warning("Keywords extraction unavailable - library not installed")
                return []

        # Truncate if too long
        if len(text) > self.config.max_text_length:
            text = text[: self.config.max_text_length]
            logger.debug(f"Text truncated to {self.config.max_text_length} chars")

        try:
            if self._nlp is not None:
                with self._spacy_memory_zone():
                    doc = self._nlp(text)
                    keywords = self._phrases_to_keywords(doc._.phrases)
            else:
                result = self._extractor.extract_keywords(text)
                keywords = self._phrases_to_keywords(result.phrases)

            logger.debug(f"Extracted {len(keywords)} keywords from text")
            return keywords

        except Exception as e:
            logger.warning(f"Keyword extraction failed: {e}")
            return []

    async def extract(self, text: str) -> list[ExtractedKeyword]:
        """
        Extract keywords from text (async wrapper).

        Note: TextRank processing is CPU-bound, so this is a simple
        wrapper around extract_sync. For batch processing, use
        extract_batch with multiple texts.

        Args:
            text: Text to extract keywords from.

        Returns:
            List of extracted ExtractedKeyword objects.
        """
        return self.extract_sync(text)

    async def extract_batch(self, texts: list[str]) -> list[list[ExtractedKeyword]]:
        """
        Extract keywords from multiple texts.

        Args:
            texts: List of texts to process.

        Returns:
            List of keyword lists, one per input text.
        """
        if not texts:
            return []

        # Lazy initialization
        if not self._initialized:
            try:
                self._initialize()
            except ImportError:
                return [[] for _ in texts]

        if self._nlp is not None:
            results: list[list[ExtractedKeyword]] = [[] for _ in texts]
            non_empty: list[tuple[int, str]] = []
            max_len = self.config.max_text_length
            for idx, text in enumerate(texts):
                if not text or (isinstance(text, str) and not text.strip()):
                    continue
                non_empty.append((idx, text[:max_len] if len(text) > max_len else text))

            if non_empty:
                try:
                    with self._spacy_memory_zone():
                        for (idx, _), doc in zip(
                            non_empty,
                            self._nlp.pipe(t for _, t in non_empty),
                            strict=True,
                        ):
                            results[idx] = self._phrases_to_keywords(doc._.phrases)
                except Exception as e:
                    logger.warning(f"Batch keyword extraction failed: {e}")
            return results

        return [self.extract_sync(text) for text in texts]
