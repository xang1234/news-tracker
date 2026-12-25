"""
Document preprocessing pipeline.

Implements spam detection, bot detection, ticker extraction, NER, and
content enrichment. All preprocessing is rule-based with ML-ready
structure for future model integration.

Components:
- SpamDetector: Rule-based spam scoring
- BotDetector: Bot probability estimation
- TickerExtractor: Ticker extraction with fuzzy matching
- NERService: Named entity recognition (optional)
- Preprocessor: Orchestrates all preprocessing steps
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz import process as rf_process

from src.config.settings import get_settings
from src.config.tickers import (
    COMPANY_TO_TICKER,
    SEMICONDUCTOR_KEYWORDS,
    SEMICONDUCTOR_TICKERS,
)
from src.ingestion.schemas import NormalizedDocument, Platform

if TYPE_CHECKING:
    from src.authority.service import AuthorityService
    from src.event_extraction.patterns import PatternExtractor
    from src.keywords.service import KeywordsService
    from src.ner.service import NERService

logger = logging.getLogger(__name__)


@dataclass
class SpamSignal:
    """A single spam detection signal with score and reason."""

    score: float
    reason: str


class SpamDetector:
    """
    Rule-based spam detection.

    Analyzes documents for spam indicators and returns a score from 0.0-1.0.
    Documents with spam_score > threshold (default 0.7) should be filtered.

    ML-Ready Structure:
        - Each rule produces a signal with score and reason
        - Signals can be used as features for future ML models
        - Easy to add new rules or adjust weights

    Common spam patterns detected:
        - Ticker spam (>5 tickers in one post)
        - Emoji spam (excessive rocket/moon emojis)
        - Promotional content (discord/telegram links)
        - ALL CAPS content
        - Very short content
        - URL spam
    """

    def __init__(
        self,
        threshold: float | None = None,
    ):
        """
        Initialize spam detector.

        Args:
            threshold: Spam threshold (0.0-1.0), default from settings
        """
        settings = get_settings()
        self.threshold = settings.spam_threshold if threshold is None else threshold

        # Promotional keywords (case-insensitive)
        self.promo_patterns = [
            r"\b(join|check out)\s+(my|our)\s+(discord|telegram|channel)\b",
            r"\bDM\s+me\b",
            r"\blink\s+in\s+bio\b",
            r"\bfree\s+(signals?|picks?|tips?)\b",
            r"\bguaranteed\s+(gains?|profits?|returns?)\b",
            r"\b\d+%\s+guaranteed\b",
        ]
        self._compiled_promo_patterns = [
            (pattern, re.compile(pattern, re.IGNORECASE)) for pattern in self.promo_patterns
        ]
        self._promo_re = re.compile(
            "|".join(f"(?:{p})" for p in self.promo_patterns),
            re.IGNORECASE,
        )
        self._default_user_re = re.compile(r"^[a-z]+\d{6,}$")

    def detect(self, doc: NormalizedDocument) -> tuple[float, list[SpamSignal]]:
        """
        Analyze document for spam indicators.

        Args:
            doc: Document to analyze

        Returns:
            Tuple of (spam_score, list of signals)
        """
        signals: list[SpamSignal] = []

        # Platform-specific signals
        if doc.platform == Platform.TWITTER:
            signals.extend(self._twitter_signals(doc))

        # Content signals (all platforms)
        signals.extend(self._content_signals(doc))

        # Author signals
        signals.extend(self._author_signals(doc))

        # Calculate total score (capped at 1.0)
        total_score = min(1.0, sum(s.score for s in signals))

        return total_score, signals

    def _twitter_signals(self, doc: NormalizedDocument) -> list[SpamSignal]:
        """Twitter-specific spam signals."""
        signals = []

        # Low follower count
        if doc.author_followers is not None and doc.author_followers < 10:
            signals.append(SpamSignal(0.2, "Very low follower count (<10)"))

        # Ticker spam (many tickers in one tweet)
        if len(doc.tickers_mentioned) > 5:
            signals.append(SpamSignal(0.3, f"Ticker spam ({len(doc.tickers_mentioned)} tickers)"))

        # Emoji spam (excessive bullish emojis)
        rocket_count = doc.content.count("🚀")
        if rocket_count > 3:
            signals.append(SpamSignal(0.2, f"Emoji spam ({rocket_count} rockets)"))

        return signals

    def _content_signals(self, doc: NormalizedDocument) -> list[SpamSignal]:
        """Content-based spam signals."""
        signals = []
        content = doc.content

        # Very short content
        if len(content) < 20:
            signals.append(SpamSignal(0.2, "Very short content (<20 chars)"))

        # ALL CAPS
        if content.isupper() and len(content) > 20:
            signals.append(SpamSignal(0.15, "ALL CAPS content"))

        # Promotional patterns (single combined scan; identify matching pattern only on hit)
        if self._promo_re.search(content) is not None:
            for pattern, compiled in self._compiled_promo_patterns:
                if compiled.search(content) is not None:
                    signals.append(SpamSignal(0.4, f"Promotional pattern: {pattern}"))
                    break  # One promotional signal is enough

        # Excessive URLs
        url_count = len(doc.urls_mentioned)
        if url_count > 3:
            signals.append(SpamSignal(0.2, f"Many URLs ({url_count})"))

        # Repetitive content (same word repeated many times).
        # At least 11 words requires >= 21 chars (11 1-char words + 10 spaces).
        if len(content) >= 21:
            words = content.lower().split()
            if len(words) > 10:
                top_count = Counter(words).most_common(1)[0][1]
                if (top_count / len(words)) > 0.3:
                    signals.append(SpamSignal(0.2, "Repetitive content"))

        return signals

    def _author_signals(self, doc: NormalizedDocument) -> list[SpamSignal]:
        """Author-based spam signals."""
        signals = []

        # Suspicious username patterns (common bot patterns)
        username = doc.author_name.lower()

        # Default Twitter username pattern: word + 6+ numbers
        if self._default_user_re.match(username):
            signals.append(SpamSignal(0.3, "Default username pattern"))

        # Crypto/trading guru patterns
        if any(x in username for x in ("crypto_", "trading_", "forex_", "_signals")):
            signals.append(SpamSignal(0.2, "Suspicious username keywords"))

        return signals

    def is_spam(self, doc: NormalizedDocument) -> bool:
        """Quick check if document is spam."""
        score, _ = self.detect(doc)
        return score >= self.threshold


class BotDetector:
    """
    Bot probability estimation.

    Uses heuristics to estimate if an author is likely a bot.
    Returns probability from 0.0 (definitely human) to 1.0 (definitely bot).

    NOTE: For production, consider training a classifier on labeled data.
    """

    def detect(self, doc: NormalizedDocument) -> float:
        """
        Estimate bot probability.

        Args:
            doc: Document to analyze

        Returns:
            Bot probability (0.0-1.0)
        """
        signals: list[float] = []

        # Platform-specific signals
        if doc.platform == Platform.TWITTER:
            signals.extend(self._twitter_signals(doc))

        # Generic signals
        signals.extend(self._generic_signals(doc))

        # Calculate probability (average of signals, capped at 0-1)
        if not signals:
            return 0.0

        prob = sum(signals) / len(signals)
        return max(0.0, min(1.0, prob))

    _DEFAULT_USERNAME_RE = re.compile(r"^[A-Za-z]+\d{6,}$")

    def _twitter_signals(self, doc: NormalizedDocument) -> list[float]:
        """Twitter-specific bot signals."""
        signals = []

        # Default username pattern
        if self._DEFAULT_USERNAME_RE.match(doc.author_name):
            signals.append(0.6)

        # Very low engagement ratio (followers but no engagement)
        if doc.author_followers and doc.author_followers > 1000:
            engagement = doc.engagement.engagement_score
            if engagement < 5:
                signals.append(0.4)

        # Verified accounts are less likely to be bots
        if doc.author_verified:
            signals.append(-0.5)

        return signals

    def _generic_signals(self, doc: NormalizedDocument) -> list[float]:
        """Generic bot signals."""
        signals = []

        # Very repetitive/templated content structure
        content = doc.content
        if content.count("!") > 5:
            signals.append(0.2)

        return signals


class TickerExtractor:
    """
    Ticker extraction with fuzzy matching.

    Extracts stock ticker symbols from text using:
    1. Cashtag pattern matching ($NVDA)
    2. Company name lookup (Nvidia -> NVDA)
    3. Fuzzy matching for variations (NVIDIA Corp -> NVDA)
    """

    _SYMBOL_SPLIT_RE = re.compile(r"([.-])")
    _NUMERIC_CONTEXT_RE = re.compile(r"[\+\-]?\d+(\.\d+)?\s*%|\$\s*\d")
    _TOKEN_RE = re.compile(r"\w+|[^\w\s]+")
    _WORD_RUN_RE = re.compile(r"\w+")
    _SIMPLE_WORD_RE = re.compile(r"^\w+$")
    _SIMPLE_PHRASE_RE = re.compile(r"^\w+(?: \w+)+$")
    _FUZZY_WORD_RE = re.compile(r"[a-zA-Z]{4,}")

    def __init__(
        self,
        fuzzy_threshold: int = 80,
        tickers: set[str] | None = None,
        company_map: dict[str, str] | None = None,
        keywords: set[str] | None = None,
        *,
        ambiguous_tickers: set[str] | None = None,
        require_context_for_ambiguous: bool = True,
        enable_company_lookup: bool = True,
        enable_fuzzy: bool = True,
    ):
        """
        Initialize ticker extractor.

        Args:
            fuzzy_threshold: Minimum fuzzy match score (0-100)
            tickers: Universe of valid ticker symbols (normalized form)
            company_map: Mapping of company/alias text -> ticker
            keywords: Domain keywords for relevance checks
            ambiguous_tickers: Tickers that are common words (e.g., COIN, STOP).
                These are only accepted when they appear in a stronger context
                (cashtag/exchange/parenthetical) or near market-language.
            require_context_for_ambiguous: Whether to apply extra context checks
                for ambiguous tickers when they appear as bare symbols.
            enable_company_lookup: Whether to map company/alias text to tickers.
            enable_fuzzy: Whether to run fuzzy matching (best for small maps).
        """
        self.fuzzy_threshold = fuzzy_threshold
        self.tickers = tickers or SEMICONDUCTOR_TICKERS
        self.company_map = company_map or COMPANY_TO_TICKER
        self.keywords = keywords or SEMICONDUCTOR_KEYWORDS
        self.ambiguous_tickers = ambiguous_tickers or set()
        self.require_context_for_ambiguous = require_context_for_ambiguous
        self.enable_company_lookup = enable_company_lookup
        self.enable_fuzzy = enable_fuzzy

        # Pre-compiled patterns for efficient, candidate-first extraction.
        # Note: direct/bare symbol extraction is intentionally case-sensitive;
        # we do NOT uppercase the whole input, to avoid false positives like
        # "stop" -> "STOP" when scaling to a large ticker universe.
        self._cashtag_re = re.compile(r"(?<![A-Za-z0-9_])\$([A-Za-z]{1,5}(?:[.-][A-Za-z]{1,2})?)\b")
        self._exchange_re = re.compile(
            r"\b(?:NASDAQ|NYSE|AMEX|OTC|TSX|LSE|ASX|HKEX|TSE|SSE|SZSE)\s*[:\-]\s*"
            r"([A-Za-z]{1,5}(?:[.-][A-Za-z]{1,2})?)\b",
            re.IGNORECASE,
        )
        self._paren_symbol_re = re.compile(r"\(([A-Za-z]{1,5}(?:[.-][A-Za-z]{1,2})?)\)")
        self._bare_symbol_re = re.compile(r"\b[A-Z]{2,5}(?:[.-][A-Z]{1,2})?\b")
        self._market_context_re = re.compile(
            r"\b("
            r"stock|shares?|ticker|symbol|equity|earnings|guidance|revenue|"
            r"price|target|pt|upgrade|downgrade|analyst|"
            r"options?|calls?|puts?|volume|market\s+cap|"
            r"buy|sell|hold|long|short|"
            r"nasdaq|nyse|amex|otc"
            r")\b",
            re.IGNORECASE,
        )

        # Pre-compiled single combined alternation for semiconductor relevance checks.
        sorted_kws = sorted((k.lower() for k in self.keywords if k), key=len, reverse=True)
        self._keyword_re: re.Pattern[str] | None = (
            re.compile(r"\b(?:" + "|".join(re.escape(k) for k in sorted_kws) + r")\b")
            if sorted_kws
            else None
        )

        # Build O(len(text)) token-indexed company lookup that scales to 22k+ aliases
        # while preserving exact \b...\b regex parity (including punctuation like "c.c. wei").
        self._single_word_companies: dict[str, str] = {}
        self._multi_word_by_first: dict[str, list[tuple[list[str], str]]] = {}
        self._punct_by_anchor: dict[str, list[tuple[str, str, re.Pattern[str] | None]]] = {}
        self._fallback_company_patterns: list[tuple[re.Pattern[str], str]] = []

        if self.enable_company_lookup and self.company_map:
            for company, ticker in sorted(
                self.company_map.items(), key=lambda kv: len(kv[0]), reverse=True
            ):
                if ticker not in self.tickers:
                    continue
                company_norm = company.strip().lower()
                if not company_norm:
                    continue

                if self._SIMPLE_WORD_RE.match(company_norm) is not None:
                    existing = self._single_word_companies.get(company_norm)
                    if existing is None:
                        self._single_word_companies[company_norm] = ticker
                    elif existing != ticker:
                        self._punct_by_anchor.setdefault(company_norm, []).append(
                            (company_norm, ticker, None)
                        )
                elif self._SIMPLE_PHRASE_RE.match(company_norm) is not None:
                    parts = company_norm.split(" ")
                    self._multi_word_by_first.setdefault(parts[0], []).append((parts, ticker))
                else:
                    # Punctuated or irregular-whitespace aliases (e.g. "c.c. wei", "at&t").
                    # Index by the longest \w+ run; lazily compile exact \b...\b regex on hit.
                    word_runs = self._WORD_RUN_RE.findall(company_norm)
                    if word_runs:
                        anchor = max(word_runs, key=len)
                        self._punct_by_anchor.setdefault(anchor, []).append(
                            (company_norm, ticker, None)
                        )
                    else:
                        escaped = re.escape(company_norm).replace(r"\ ", r"\s+")
                        self._fallback_company_patterns.append(
                            (re.compile(rf"\b{escaped}\b"), ticker)
                        )

        self._single_word_keys: frozenset[str] = frozenset(self._single_word_companies)
        self._multi_first_keys: frozenset[str] = frozenset(self._multi_word_by_first)
        self._punct_anchor_keys: frozenset[str] = frozenset(self._punct_by_anchor)
        self._has_company_index = bool(
            self._single_word_keys
            or self._multi_first_keys
            or self._punct_anchor_keys
            or self._fallback_company_patterns
        )

        # Precompute fuzzy candidate list once (mirrors baseline's single-token filter).
        self._fuzzy_companies: list[tuple[str, str]] = []
        if self.enable_fuzzy and self.company_map and len(self.company_map) <= 250:
            for company, ticker in self.company_map.items():
                if ticker not in self.tickers:
                    continue
                company_norm = company.strip().lower()
                if not company_norm or " " in company_norm:
                    continue
                self._fuzzy_companies.append((company_norm, ticker))

    @classmethod
    def _normalize_symbol(cls, raw: str) -> str:
        raw = raw.strip()
        if not raw:
            return ""
        # Normalize segments while preserving separators like "." and "-"
        parts = cls._SYMBOL_SPLIT_RE.split(raw)
        return "".join(p.upper() if p not in {".", "-"} else p for p in parts)

    def _has_market_context(self, text: str, start: int, end: int) -> bool:
        """
        Heuristic: treat nearby market language or price/percent patterns as
        evidence that a bare token is likely a ticker mention.
        """
        window = 48
        lo = max(0, start - window)
        hi = min(len(text), end + window)
        snippet = text[lo:hi]

        if self._market_context_re.search(snippet) is not None:
            return True
        # Simple numeric/price context (+5%, -2.3%, $123, 123%)
        return self._NUMERIC_CONTEXT_RE.search(snippet) is not None

    def extract_exact(self, text: str) -> list[str]:
        """Extract tickers using exact symbol/company matching without fuzzy fallback."""
        return self.extract(text, allow_fuzzy=False)

    def extract(self, text: str, *, allow_fuzzy: bool = True) -> list[str]:
        """
        Extract ticker symbols from text.

        Args:
            text: Text to search
            allow_fuzzy: Whether to allow fuzzy fallback when enabled on this extractor

        Returns:
            List of unique ticker symbols
        """
        tickers_found: set[str] = set()

        if not text:
            return []

        # 1) Strong signal: cashtags ($NVDA, $coin)
        for match in self._cashtag_re.finditer(text):
            symbol = self._normalize_symbol(match.group(1))
            if symbol and symbol in self.tickers:
                tickers_found.add(symbol)

        # 2) Strong signal: exchange-tagged symbols (NASDAQ: NVDA)
        for match in self._exchange_re.finditer(text):
            symbol = self._normalize_symbol(match.group(1))
            if symbol and symbol in self.tickers:
                tickers_found.add(symbol)

        # 3) Medium signal: parenthetical symbols (Company (NVDA))
        for match in self._paren_symbol_re.finditer(text):
            raw = match.group(1)
            # Avoid normal words in parentheses unless explicitly symbol-like.
            if raw != raw.upper():
                continue
            symbol = self._normalize_symbol(raw)
            if symbol and symbol in self.tickers:
                tickers_found.add(symbol)

        # 4) Bare symbol candidates (case-sensitive, single pass).
        # This scales to large ticker universes: O(len(text) + matches).
        for match in self._bare_symbol_re.finditer(text):
            symbol = match.group(0)
            if symbol not in self.tickers:
                continue
            if (
                self.require_context_for_ambiguous
                and symbol in self.ambiguous_tickers
                and symbol not in tickers_found
                and not self._has_market_context(text, match.start(), match.end())
            ):
                continue
            tickers_found.add(symbol)

        # 5) Company name / alias lookup (O(len(text)) token-indexed exact match)
        run_company = self.enable_company_lookup and self._has_company_index
        run_fuzzy_eligible = (
            allow_fuzzy and self.enable_fuzzy and bool(self._fuzzy_companies)
        )
        if not run_company and not (run_fuzzy_eligible and len(tickers_found) < 3):
            return sorted(tickers_found)

        text_lower = text.lower()
        if run_company:
            tokens = self._TOKEN_RE.findall(text_lower)
            if tokens:
                token_set = set(tokens)

                # Single-word aliases via C-speed set intersection
                if self._single_word_keys:
                    single_map = self._single_word_companies
                    for tok in token_set & self._single_word_keys:
                        tickers_found.add(single_map[tok])

                # Multi-word aliases via first-word set intersection + token slice check.
                # Punctuation is emitted as separate tokens, so consecutive \w+ tokens
                # in `tokens` correspond strictly to whitespace-separated words.
                if self._multi_first_keys:
                    first_hits = token_set & self._multi_first_keys
                    if first_hits:
                        n_tok = len(tokens)
                        multi_map = self._multi_word_by_first
                        for i, tok in enumerate(tokens):
                            if tok not in first_hits:
                                continue
                            for parts, ticker in multi_map[tok]:
                                if ticker in tickers_found:
                                    continue
                                plen = len(parts)
                                if i + plen <= n_tok and tokens[i : i + plen] == parts:
                                    tickers_found.add(ticker)

                # Punctuated / irregular-whitespace aliases (e.g. "c.c. wei") via anchor hit
                if self._punct_anchor_keys:
                    anchor_hits = token_set & self._punct_anchor_keys
                    if anchor_hits:
                        punct_map = self._punct_by_anchor
                        for tok in anchor_hits:
                            entries = punct_map[tok]
                            for idx, (norm, ticker, compiled) in enumerate(entries):
                                if ticker in tickers_found:
                                    continue
                                if compiled is None:
                                    escaped = re.escape(norm).replace(r"\ ", r"\s+")
                                    compiled = re.compile(rf"\b{escaped}\b")
                                    entries[idx] = (norm, ticker, compiled)
                                if compiled.search(text_lower) is not None:
                                    tickers_found.add(ticker)

            for pattern, ticker in self._fallback_company_patterns:
                if ticker not in tickers_found and pattern.search(text_lower) is not None:
                    tickers_found.add(ticker)

        # 6) Fuzzy matching for variations (best for small curated maps)
        if run_fuzzy_eligible and len(tickers_found) < 3:
            missing = [(c, t) for c, t in self._fuzzy_companies if t not in tickers_found]
            if missing:
                unique_words = list(set(self._FUZZY_WORD_RE.findall(text_lower)))
                if unique_words:
                    c_names = [c for c, _ in missing]
                    scores = rf_process.cdist(
                        c_names,
                        unique_words,
                        scorer=fuzz.ratio,
                        score_cutoff=self.fuzzy_threshold,
                        dtype=np.float64,
                    )
                    row_hits = scores.max(axis=1) >= self.fuzzy_threshold
                    for hit, (_, ticker) in zip(row_hits, missing, strict=True):
                        if hit:
                            tickers_found.add(ticker)

        return sorted(tickers_found)

    def is_semiconductor_relevant(self, text: str) -> bool:
        """
        Check if text is relevant to semiconductor sector.

        Args:
            text: Text to check

        Returns:
            True if text mentions semiconductor-related content
        """
        if not text:
            return False

        # Check for keywords via single pre-compiled word-boundary alternation
        if self._keyword_re is not None and self._keyword_re.search(text.lower()) is not None:
            return True

        # Check for tickers
        tickers = self.extract(text)
        return len(tickers) > 0


class Preprocessor:
    """
    Main preprocessing pipeline orchestrator.

    Applies all preprocessing steps to documents:
    1. Spam detection
    2. Bot detection
    3. Ticker extraction
    4. NER extraction (optional)
    5. Content enrichment

    Usage:
        preprocessor = Preprocessor()
        doc = preprocessor.process(doc)

        if doc.should_filter:
            continue  # Skip this document

        # With NER enabled:
        from src.ner.service import NERService
        preprocessor = Preprocessor(ner_service=NERService(), enable_ner=True)
    """

    def __init__(
        self,
        spam_detector: SpamDetector | None = None,
        bot_detector: BotDetector | None = None,
        ticker_extractor: TickerExtractor | None = None,
        ner_service: NERService | None = None,
        enable_ner: bool = False,
        keywords_service: KeywordsService | None = None,
        enable_keywords: bool = False,
        event_extractor: PatternExtractor | None = None,
        enable_events: bool = False,
        authority_service: AuthorityService | None = None,
        enable_authority: bool = False,
    ):
        """
        Initialize preprocessor.

        Args:
            spam_detector: Custom spam detector (or use default)
            bot_detector: Custom bot detector (or use default)
            ticker_extractor: Custom ticker extractor (or use default)
            ner_service: NER service for entity extraction (optional)
            enable_ner: Whether to run NER extraction (default False)
            keywords_service: Keywords service for keyword extraction (optional)
            enable_keywords: Whether to run keyword extraction (default False)
            event_extractor: PatternExtractor for event extraction (optional)
            enable_events: Whether to run event extraction (default False)
            authority_service: Authority service for Bayesian scoring (optional)
            enable_authority: Whether to compute authority scores (default False)
        """
        self.spam_detector = spam_detector or SpamDetector()
        self.bot_detector = bot_detector or BotDetector()
        self.ticker_extractor = ticker_extractor or TickerExtractor()
        self._ner_service = ner_service
        self._enable_ner = enable_ner
        self._keywords_service = keywords_service
        self._enable_keywords = enable_keywords
        self._event_extractor = event_extractor
        self._enable_events = enable_events
        self._authority_service = authority_service
        self._enable_authority = enable_authority

    def process(self, doc: NormalizedDocument) -> NormalizedDocument:
        """
        Process a document through the preprocessing pipeline.

        Args:
            doc: Document to preprocess

        Returns:
            Preprocessed document with updated fields
        """
        # 1. Extract tickers (if not already done by adapter)
        if not doc.tickers_mentioned:
            tickers = self.ticker_extractor.extract(doc.content)
            doc.tickers_mentioned = tickers

        # 2. Calculate spam score
        spam_score, _ = self.spam_detector.detect(doc)
        doc.spam_score = spam_score

        # 3. Calculate bot probability
        bot_prob = self.bot_detector.detect(doc)
        doc.bot_probability = bot_prob

        # 4. NER extraction (if enabled)
        if self._enable_ner and self._ner_service is not None:
            try:
                entities = self._ner_service.extract_sync(doc.content)
                doc.entities_mentioned = [e.to_dict() for e in entities]
            except Exception as e:
                logger.warning(f"NER extraction failed for {doc.id}: {e}")
                doc.entities_mentioned = []

        # 5. Keywords extraction (if enabled)
        if self._enable_keywords and self._keywords_service is not None:
            try:
                keywords = self._keywords_service.extract_sync(doc.content)
                doc.keywords_extracted = [kw.to_dict() for kw in keywords]
            except Exception as e:
                logger.warning(f"Keywords extraction failed for {doc.id}: {e}")
                doc.keywords_extracted = []

        # 6. Event extraction (if enabled)
        if self._enable_events and self._event_extractor is not None:
            try:
                events = self._event_extractor.extract(doc)
                doc.events_extracted = [ev.to_dict() for ev in events]
            except Exception as e:
                logger.warning(f"Event extraction failed for {doc.id}: {e}")
                doc.events_extracted = []

        # 7. Authority scoring (if enabled)
        if self._enable_authority and self._authority_service is not None:
            try:
                doc.authority_score = self._authority_service.compute_score_simple(
                    author_verified=doc.author_verified,
                    author_name=doc.author_name,
                    author_followers=doc.author_followers,
                    platform=doc.platform,
                )
            except Exception as e:
                logger.warning(f"Authority scoring failed for {doc.id}: {e}")

        logger.debug(
            f"Preprocessed {doc.id}: "
            f"spam={doc.spam_score:.2f}, "
            f"bot={doc.bot_probability:.2f}, "
            f"tickers={doc.tickers_mentioned}, "
            f"entities={len(doc.entities_mentioned)}, "
            f"keywords={len(doc.keywords_extracted)}, "
            f"events={len(doc.events_extracted)}"
        )

        return doc

    def process_batch(
        self,
        docs: list[NormalizedDocument],
    ) -> list[NormalizedDocument]:
        """
        Process a batch of documents.

        Args:
            docs: Documents to preprocess

        Returns:
            List of preprocessed documents (filtered documents removed)
        """
        processed = []
        filtered = 0

        for doc in docs:
            doc = self.process(doc)
            if doc.should_filter:
                filtered += 1
                continue
            processed.append(doc)

        logger.info(
            f"Preprocessed batch: {len(docs)} input, {len(processed)} passed, {filtered} filtered"
        )

        return processed
