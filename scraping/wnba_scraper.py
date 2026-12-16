"""
WNBA (and eventually other league) enrichment scraper.

Placeholder for Month 1 work: after WikiData IDs are known, pull additional
biography text (photos are handled by scraping/photo_scraper.py).
"""

from __future__ import annotations

from typing import Any

from scraping.base_scraper import BaseScraper


class WNBAScraper(BaseScraper):
    """
    Scrape supplementary WNBA athlete biography content.

    WikiData provides identity and P18 photos; this scraper may enrich bio
    text for Prompt A/B when seed fields are thin.
    """

    def __init__(self, delay_seconds: float = 1.0) -> None:
        super().__init__(name="wnba", delay_seconds=delay_seconds)

    def scrape(self, **kwargs: Any) -> list[dict[str, Any]]:
        """
        Fetch enrichment fields for WNBA athletes.

        Expected future kwargs:
            athletes: list[dict] — WikiData seed records to enrich

        TODO:
          - Resolve official / Wikipedia / team bio pages (BeautifulSoup)
          - Return enriched athlete dicts (biography text)
        """
        _athletes = kwargs.get("athletes", [])
        raise NotImplementedError(
            "WNBAScraper.scrape is a placeholder — implement bio enrichment "
            "after WikiData seed list is finalized"
        )


# ---------------------------------------------------------------------------
# Future league scrapers (same pattern): WTAScraper, LPGAScraper, WSLScraper,
# FrauenBundesligaScraper, NWSLScraper, PWHLScraper
# ---------------------------------------------------------------------------
