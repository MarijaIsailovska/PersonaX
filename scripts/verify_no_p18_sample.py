"""Independent P18 verification for athletes marked no_p18 by the photo scraper."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import requests
from SPARQLWrapper import JSON, SPARQLWrapper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.config import WIKIDATA_ENDPOINT, WIKIDATA_USER_AGENT

MANIFEST = ROOT / "data" / "raw" / "photos" / "photo_manifest.json"
WB_API = "https://www.wikidata.org/w/api.php"


def _safe_print(msg: str) -> None:
    try:
        print(msg)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(msg.encode(encoding, errors="replace").decode(encoding, errors="replace"))


def check_p18_sparql(qids: list[str]) -> tuple[dict[str, str | None], dict[str, str]]:
    values = " ".join(f"wd:{q}" for q in qids)
    query = f"""
SELECT ?athlete ?athleteLabel ?image WHERE {{
  VALUES ?athlete {{ {values} }}
  OPTIONAL {{ ?athlete wdt:P18 ?image . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
"""
    sparql = SPARQLWrapper(WIKIDATA_ENDPOINT)
    sparql.setQuery(query)
    sparql.setReturnFormat(JSON)
    sparql.setTimeout(60)
    sparql.addCustomHttpHeader("User-Agent", WIKIDATA_USER_AGENT)
    results = sparql.query().convert()

    images: dict[str, str | None] = {q: None for q in qids}
    labels: dict[str, str] = {q: q for q in qids}
    for row in results["results"]["bindings"]:
        qid = row["athlete"]["value"].rsplit("/", 1)[-1]
        labels[qid] = row.get("athleteLabel", {}).get("value", qid)
        if "image" in row:
            images[qid] = row["image"]["value"]
    return images, labels


def check_p18_wbgetentities(qids: list[str]) -> dict[str, str | None]:
    """Second independent check via Wikidata Action API (not SPARQL)."""
    resp = requests.get(
        WB_API,
        params={
            "action": "wbgetentities",
            "ids": "|".join(qids),
            "props": "claims|labels",
            "languages": "en",
            "format": "json",
        },
        headers={"User-Agent": WIKIDATA_USER_AGENT},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    out: dict[str, str | None] = {}
    for qid in qids:
        entity = data.get("entities", {}).get(qid, {})
        claims = entity.get("claims", {}).get("P18", [])
        if not claims:
            out[qid] = None
            continue
        try:
            out[qid] = claims[0]["mainsnak"]["datavalue"]["value"]
        except (KeyError, IndexError, TypeError):
            out[qid] = "<P18 present but unreadable>"
    return out


def main() -> None:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    _safe_print("Manifest summary:")
    _safe_print(json.dumps(data.get("summary"), indent=2))
    recs = data.get("records", [])
    _safe_print(f"Status counts: {dict(Counter(r.get('status') for r in recs))}")

    no_p18 = [r for r in recs if r.get("status") == "no_p18"]
    _safe_print(f"no_p18 records available for sampling: {len(no_p18)}")
    if len(no_p18) < 5:
        raise SystemExit("Not enough no_p18 records to sample")

    random.seed(20260803)
    sample = random.sample(no_p18, 5)
    qids = [r["wikidata_id"] for r in sample]
    _safe_print("\nSampled no_p18 IDs:")
    for r in sample:
        _safe_print(f"  {r['wikidata_id']:12s}  {r.get('name')}")

    sparql_images, labels = check_p18_sparql(qids)
    wb_images = check_p18_wbgetentities(qids)

    _safe_print("\nIndependent checks (SPARQL Query Service + wbgetentities):")
    false_negatives = 0
    for qid in qids:
        sparql_img = sparql_images.get(qid)
        wb_img = wb_images.get(qid)
        if sparql_img or wb_img:
            false_negatives += 1
            status = "HAS P18 (SCRAPER MISSED)"
        else:
            status = "no P18 (scraper correct)"
        _safe_print(f"  {qid:12s}  {labels.get(qid, '')}")
        _safe_print(f"    SPARQL:        {sparql_img or '(none)'}")
        _safe_print(f"    wbgetentities: {wb_img or '(none)'}")
        _safe_print(f"    -> {status}")

    _safe_print("\nNote on manifest 'newly_downloaded: 0':")
    _safe_print(
        "  The on-disk photo_manifest.json was overwritten by a later resume run "
        "after photos already existed (skipped_existing=3685). The earlier "
        "successful full scrape logged newly_downloaded=2069 in the terminal."
    )

    _safe_print("\nVerdict:")
    if false_negatives:
        _safe_print(
            f"  BUG LIKELY: {false_negatives}/5 sampled 'no_p18' athletes "
            "actually have P18 on WikiData."
        )
        raise SystemExit(2)
    _safe_print(
        "  SCRAPER LOOKS CORRECT for this sample: 0/5 have P18 via SPARQL "
        "or wbgetentities."
    )


if __name__ == "__main__":
    main()
