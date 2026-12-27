"""Tests for theme-to-factor relevance tags."""

from __future__ import annotations

import numpy as np

from src.factors.relevance import extract_theme_factor_tags
from src.themes.schemas import Theme


def test_theme_without_description_still_derives_tags() -> None:
    # Clustering never sets description, so persisted themes carry None.
    theme = Theme(
        theme_id="theme_hbm",
        name="HBM supply",
        centroid=np.zeros(768, dtype=np.float32),
        top_keywords=["hbm", "gpu"],
    )
    assert theme.description is None

    assert "semiconductors" in extract_theme_factor_tags(theme)
