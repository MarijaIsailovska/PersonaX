"""
WNBA (and eventually other league) enrichment scraper.

Placeholder for Month 1 work: after WikiData IDs are known, pull additional
biography / photo / interview / social signals per athlete.
"""

from __future__ import annotations

from typing import Any

from scraping.base_scraper import BaseScraper


class WNBAScraper(BaseScraper):
    """
    Scrape supplementary WNBA athlete content (bios, interviews, media).

    WikiData provides identity; this scraper will enrich records for prompt
    variants B–D.
    """

    def __init__(self, delay_seconds: float = 1.0) -> None:
        super().__init__(name="wnba", delay_seconds=delay_seconds)

    def scrape(self, **kwargs: Any) -> list[dict[str, Any]]:
        """
        Fetch enrichment fields for WNBA athletes.

        Expected future kwargs:
            athletes: list[dict] — WikiData seed records to enrich
            include_interviews: bool
            include_social: bool

        TODO:
          - Resolve official / Wikipedia / team bio pages (BeautifulSoup)
          - Download portrait images where available
          - Collect interview transcripts (sources TBD)
          - Collect public social media text (sources TBD; respect ToS)
          - Return enriched athlete dicts
        """
        _athletes = kwargs.get("athletes", [])
        raise NotImplementedError(
            "WNBAScraper.scrape is a placeholder — implement bio/interview "
            "enrichment after WikiData seed list is finalized"
        )


# ---------------------------------------------------------------------------
# Future league scrapers (same pattern): WTAScraper, LPGAScraper, WSLScraper,
# FrauenBundesligaScraper, NWSLScraper, PWHLScraper
# ---------------------------------------------------------------------------
