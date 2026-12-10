import json
import os
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HIST_CACHE = PROJECT_ROOT / "data" / "raw" / "historical"

BASE_URL = "https://api.the-odds-api.com/v4/sports"
HISTORICAL_BASE_URL = "https://api.the-odds-api.com/v4/historical/sports"

TARGET_SPORTS = {
    "nfl": "americanfootball_nfl",
    "nba": "basketball_nba",
    "mlb": "baseball_mlb",
    "nhl": "icehockey_nhl",
    "wnba": "basketball_wnba",
    "ufc": "mma_mixed_martial_arts",
    "ncaaf": "americanfootball_ncaaf",
}

H2H_ONLY_SPORTS = {
    "mma_mixed_martial_arts",
    "boxing_boxing",
}

# US_BOOKS also includes Pinnacle (EU-based sharp book) for accurate consensus pricing.
# NOTE: espnbet = theScore sportsbook; williamhill_us = Caesars.
US_BOOKS = [
    "pinnacle",
    "draftkings",
    "fanduel",
    "betmgm",
    "williamhill_us",
    "betrivers",
    "fanatics",
    "hardrockbet",
    "espnbet",
    "bovada",
]


def get_api_key() -> str:
    """Load ODDS_API_KEY (free tier) from .env file."""
    load_dotenv()
    api_key = os.getenv("ODDS_API_KEY")
    if not api_key:
        raise ValueError("ODDS_API_KEY not found. Check your .env file.")
    return api_key


def get_sub_api_key() -> str:
    """Load ODDS_API_SUB_KEY (paid tier for historical pulls) from .env file."""
    load_dotenv()
    api_key = os.getenv("ODDS_API_SUB_KEY")
    if not api_key:
        raise ValueError("ODDS_API_SUB_KEY not found. Check your .env file.")
    return api_key


def parse_odds_json(events: list[dict]) -> pd.DataFrame:
    """Flatten The Odds API event list into a tidy long-format DataFrame."""
    rows = []
    for event in events:
        for book in event.get("bookmakers", []):
            for market in book.get("markets", []):
                for outcome in market.get("outcomes", []):
                    rows.append(
                        {
                            "event_id": event.get("id"),
                            "sport_key": event.get("sport_key"),
                            "commence_time": event.get("commence_time"),
                            "home_team": event.get("home_team"),
                            "away_team": event.get("away_team"),
                            "book_key": book.get("key"),
                            "book_title": book.get("title"),
                            "last_update": market.get("last_update"),
                            "market_key": market.get("key"),
                            "outcome_name": outcome.get("name"),
                            "american_odds": outcome.get("price"),
                            "point": outcome.get("point"),
                        }
                    )
    return pd.DataFrame(rows)


def fetch_live_odds(
    sport_key: str,
    markets: str = "h2h,spreads,totals",
    bookmakers: list[str] | None = None,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch live pregame odds for a sport and optionally cache raw CSV."""
    target_books = bookmakers if bookmakers is not None else US_BOOKS

    if sport_key in H2H_ONLY_SPORTS:
        markets = "h2h"

    params = {
        "apiKey": get_api_key(),
        "bookmakers": ",".join(sorted(target_books)),
        "markets": markets,
        "oddsFormat": "american",
    }

    url = f"{BASE_URL}/{sport_key}/odds"
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    remaining = response.headers.get("x-requests-remaining", "unknown")
    used = response.headers.get("x-requests-used", "unknown")
    print(f"[{sport_key}] Success. Credits used: {used} | Remaining: {remaining}")

    df = parse_odds_json(response.json())

    if save_path is not None and not df.empty:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df

#--------------------------------
#HISTORICAL DATA API PULL
#--------------------------------
def fetch_historical_odds(
    sport_key: str,
    date_iso: str,
    cache_dir: str | Path = DEFAULT_HIST_CACHE,
    markets: str = "h2h,spreads,totals",
    bookmakers: list[str] | None = None,
) -> pd.DataFrame:
    """
    Fetch a historical odds snapshot at `date_iso` (e.g., '2026-11-15T23:00:00Z').
    Automatically caches raw JSON to disk so repeated runs consume 0 credits.
    """
    if sport_key in H2H_ONLY_SPORTS:
        markets = "h2h"

    target_books = set(bookmakers) if bookmakers is not None else set(US_BOOKS)

    safe_ts = date_iso.replace(":", "").replace("-", "")
    sport_cache_dir = Path(cache_dir) / sport_key
    sport_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = sport_cache_dir / f"{safe_ts}.json"

    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        print(f"[CACHE HIT] {sport_key} @ {date_iso} (0 credits)")
    else:
        url = f"{HISTORICAL_BASE_URL}/{sport_key}/odds"
        params = {
            "apiKey": get_sub_api_key(),
            "bookmakers": ",".join(sorted(target_books)),
            "markets": markets,
            "oddsFormat": "american",
            "date": date_iso,
        }
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        used = resp.headers.get("x-requests-last", "?")
        remaining = resp.headers.get("x-requests-remaining", "?")
        print(f"[API PULL]  {sport_key} @ {date_iso} | Cost: {used} | Remaining: {remaining}")

    df = parse_odds_json(payload.get("data", []))
    if not df.empty:
        df = df[df["book_key"].isin(target_books)].copy()
        df["snapshot_timestamp"] = payload.get("timestamp")

    return df