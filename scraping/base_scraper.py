"""
Shared scraper interface and utilities for FemAthletePersona data collection.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseScraper(ABC):
    """
    Abstract scraper for a data source (WikiData, league sites, photo Commons, …).

    Concrete scrapers implement `scrape` and may use the helpers below for
    rate limiting and JSON persistence.
    """

    name: str

    def __init__(self, name: str, delay_seconds: float = 1.0) -> None:
        self.name = name
        self.delay_seconds = delay_seconds

    @abstractmethod
    def scrape(self, **kwargs: Any) -> list[dict[str, Any]]:
        """
        Run the scrape and return a list of athlete (or record) dicts.

        Subclasses define which kwargs they accept (e.g. league, limit).
        """
        ...

    def pause(self) -> None:
        """Sleep for `delay_seconds` to avoid overloading upstream APIs."""
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)

    def save_json(self, data: Any, path: Path) -> Path:
        """Write `data` as UTF-8 JSON, creating parent directories as needed."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def load_json(self, path: Path) -> Any:
        """Load JSON from `path`."""
        return json.loads(Path(path).read_text(encoding="utf-8"))
