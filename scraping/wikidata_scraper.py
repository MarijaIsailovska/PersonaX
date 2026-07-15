"""
WikiData SPARQL scraper for female professional athletes across 7 leagues.

Feasibility-tested: finds humans linked to each league via team membership
(P54 + P118), direct league/org membership (P118 / P463), and for WTA/LPGA
via official player IDs (P597 / P2810).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Allow `python scraping/wikidata_scraper.py` from any cwd
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from SPARQLWrapper import JSON, SPARQLWrapper

from config.config import (
    LEAGUE_QIDS,
    RAW_DATA_DIR,
    WIKIDATA_DELAY_SECONDS,
    WIKIDATA_ENDPOINT,
    WIKIDATA_USER_AGENT,
)
from scraping.base_scraper import BaseScraper

# Extra SPARQL clauses for sports where athletes aren't linked via P54/P118.
EXTERNAL_ID_FALLBACKS = {
    "WTA": "wdt:P597",  # Women's Tennis Association player ID
    "LPGA": "wdt:P2810",  # LPGA Tour golf player ID
}

DEFAULT_OUTPUT_PATH = RAW_DATA_DIR / "wikidata_test_results.json"


class WikidataScraper(BaseScraper):
    """Query the WikiData Query Service for athletes in target female leagues."""

    def __init__(
        self,
        delay_seconds: float | None = None,
        endpoint: str = WIKIDATA_ENDPOINT,
    ) -> None:
        super().__init__(
            name="wikidata",
            delay_seconds=WIKIDATA_DELAY_SECONDS if delay_seconds is None else delay_seconds,
        )
        self.endpoint = endpoint
        self.leagues = dict(LEAGUE_QIDS)

    def build_query(self, league_name: str, league_qid: str) -> str:
        """
        Find humans linked to a league by any of:
          1. member of sports team (P54) whose team is in that league (P118)
          2. direct league or competition (P118) on the person
          3. member of (P463) the league/organization
          4. (WTA/LPGA only) has an official player ID for that tour
        """
        external = EXTERNAL_ID_FALLBACKS.get(league_name)
        external_union = ""
        if external:
            external_union = f"""
  UNION
  {{
    ?athlete {external} ?extId .
  }}
"""

        return f"""
SELECT DISTINCT ?athlete ?athleteLabel ?dob ?nationalityLabel ?teamLabel WHERE {{
  {{
    ?team wdt:P118 wd:{league_qid} .
    ?athlete wdt:P54 ?team .
  }}
  UNION
  {{
    ?athlete wdt:P118 wd:{league_qid} .
  }}
  UNION
  {{
    ?athlete wdt:P463 wd:{league_qid} .
  }}
{external_union}
  ?athlete wdt:P31 wd:Q5 .
  OPTIONAL {{ ?athlete wdt:P569 ?dob . }}
  OPTIONAL {{ ?athlete wdt:P27 ?nationality . }}
  OPTIONAL {{ ?athlete wdt:P54 ?team . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
"""

    def run_query(self, league_name: str, league_qid: str) -> list[dict]:
        """Execute a SPARQL query against the WikiData endpoint."""
        sparql = SPARQLWrapper(self.endpoint)
        sparql.setQuery(self.build_query(league_name, league_qid))
        sparql.setReturnFormat(JSON)
        sparql.setTimeout(120)
        sparql.addCustomHttpHeader("User-Agent", WIKIDATA_USER_AGENT)
        results = sparql.query().convert()
        return results["results"]["bindings"]

    def parse_bindings(
        self,
        bindings: list[dict],
        league_name: str,
        league_qid: str,
    ) -> list[dict[str, Any]]:
        """Deduplicate SPARQL bindings into athlete record dicts."""
        athletes: dict[str, dict[str, Any]] = {}
        for row in bindings:
            uri = row["athlete"]["value"]
            qid = uri.rsplit("/", 1)[-1]
            team = row.get("teamLabel", {}).get("value")

            if qid in athletes:
                if team and team not in athletes[qid]["teams"]:
                    athletes[qid]["teams"].append(team)
                continue

            athletes[qid] = {
                "name": row.get("athleteLabel", {}).get("value", qid),
                "wikidata_id": qid,
                "date_of_birth": row.get("dob", {}).get("value"),
                "nationality": row.get("nationalityLabel", {}).get("value"),
                "teams": [team] if team else [],
                "league": league_name,
                "league_qid": league_qid,
            }
        return list(athletes.values())

    def query_league(self, league_name: str, league_qid: str) -> dict[str, Any]:
        """Query one league; return a status envelope with athlete list."""
        print(f"\n[{league_name}] Querying WikiData ({league_qid})...")
        try:
            bindings = self.run_query(league_name, league_qid)
            athletes = self.parse_bindings(bindings, league_name, league_qid)
            print(f"  -> {len(athletes)} athletes found")
            return {
                "league": league_name,
                "league_qid": league_qid,
                "count": len(athletes),
                "status": "ok",
                "athletes": athletes,
            }
        except Exception as e:
            print(f"  -> ERROR: {e}")
            return {
                "league": league_name,
                "league_qid": league_qid,
                "count": 0,
                "status": "error",
                "error": str(e),
                "athletes": [],
            }

    def scrape(self, **kwargs: Any) -> list[dict[str, Any]]:
        """
        Scrape athletes for one or all configured leagues.

        kwargs:
            leagues: optional iterable of league names (default: all)
            save_path: optional Path to write the full feasibility JSON
            print_summary: bool (default True)

        Returns:
            Flat list of athlete dicts across requested leagues.
        """
        league_names = list(kwargs.get("leagues") or self.leagues.keys())
        save_path = Path(kwargs["save_path"]) if kwargs.get("save_path") else None
        print_summary = kwargs.get("print_summary", True)

        results: list[dict[str, Any]] = []
        for i, name in enumerate(league_names):
            qid = self.leagues.get(name)
            if not qid:
                print(f"\n[{name}] ERROR: no WikiData Q-ID configured")
                results.append(
                    {
                        "league": name,
                        "league_qid": None,
                        "count": 0,
                        "status": "error",
                        "error": "missing Q-ID",
                        "athletes": [],
                    }
                )
                continue

            results.append(self.query_league(name, qid))
            if i < len(league_names) - 1:
                print(f"  waiting {self.delay_seconds:.0f}s before next league...")
                self.pause()

        summary = {r["league"]: r["count"] for r in results}
        total = sum(summary.values())
        flat: list[dict[str, Any]] = []
        for r in results:
            flat.extend(r["athletes"])

        if print_summary:
            self._print_summary(summary, results, total)

        if save_path is not None:
            payload = {
                "summary": summary,
                "total_athletes": total,
                "notes": {
                    "WTA": "Includes athletes with WTA player ID (P597)",
                    "LPGA": "Includes athletes with LPGA Tour player ID (P2810)",
                },
                "leagues": results,
            }
            self.save_json(payload, save_path)
            print(f"\nSaved full results to {save_path}")

        return flat

    @staticmethod
    def _print_summary(
        summary: dict[str, int],
        results: list[dict[str, Any]],
        total: int,
    ) -> None:
        errors = [r["league"] for r in results if r["status"] != "ok"]
        print("\n" + "=" * 60)
        print("SUMMARY — athletes found per league")
        print("=" * 60)
        for league, count in summary.items():
            status = next(r["status"] for r in results if r["league"] == league)
            flag = "" if status == "ok" else f" ({status})"
            print(f"  {league:20s}  {count:5d}{flag}")
        print("-" * 60)
        print(f"  {'TOTAL':20s}  {total:5d}")
        if errors:
            print(f"  Failed leagues: {', '.join(errors)}")
        print("=" * 60)


def main() -> None:
    """CLI entry: run the multi-league WikiData feasibility scrape."""
    print("=" * 60)
    print("FemAthletePersona — WikiData feasibility test")
    print("=" * 60)
    scraper = WikidataScraper()
    print(f"Delay between leagues: {scraper.delay_seconds:.0f}s (rate-limit friendly)")
    scraper.scrape(save_path=DEFAULT_OUTPUT_PATH)


if __name__ == "__main__":
    main()
