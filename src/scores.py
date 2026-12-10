import json
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCORES_CACHE = PROJECT_ROOT / "data" / "raw" / "scores"

ESPN_BASE_URL = "https://site.api.espn.com/apis/site/v2/sports"

# Maps The Odds API sport_key -> ESPN's scoreboard URL path
ESPN_SPORT_PATHS = {
    "americanfootball_nfl": "football/nfl",
    "americanfootball_ncaaf": "football/college-football",
    "basketball_nba": "basketball/nba",
    "basketball_wnba": "basketball/wnba",
    "baseball_mlb": "baseball/mlb",
    "icehockey_nhl": "hockey/nhl",
    "mma_mixed_martial_arts": "mma/ufc",
}


def fetch_espn_scores(
    sport_key: str,
    date_yyyymmdd: str,
    cache_dir: str | Path = DEFAULT_SCORES_CACHE,
) -> pd.DataFrame:
    """
    Fetch final scores/results from ESPN's free public scoreboard for a single date
    (format: 'YYYYMMDD', e.g., '20261115'). Caches raw JSON to disk.
    """
    if sport_key not in ESPN_SPORT_PATHS:
        raise ValueError(f"Unsupported sport_key for ESPN scores: {sport_key}")

    espn_path = ESPN_SPORT_PATHS[sport_key]
    sport_cache_dir = Path(cache_dir) / sport_key
    sport_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = sport_cache_dir / f"{date_yyyymmdd}.json"

    if cache_file.exists():
        with open(cache_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        url = f"{ESPN_BASE_URL}/{espn_path}/scoreboard"
        params = {"dates": date_yyyymmdd, "limit": 500}
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    rows = []
    for event in payload.get("events", []):
        # UFC cards have multiple bouts per event; team sports have 1 competition per event
        for comp in event.get("competitions", []):
            is_final = comp["status"]["type"].get("completed", False)
            if not is_final:
                continue

            if sport_key == "mma_mixed_martial_arts":
                fighters = comp.get("competitors", [])
                if len(fighters) != 2:
                    continue

                f1_name = fighters[0]["athlete"]["displayName"]
                f2_name = fighters[1]["athlete"]["displayName"]

                winner = None
                if fighters[0].get("winner"):
                    winner = f1_name
                elif fighters[1].get("winner"):
                    winner = f2_name

                rows.append(
                    {
                        "game_date_utc": comp.get("date", event["date"]),
                        "home_team": f1_name,
                        "away_team": f2_name,
                        "home_score": None,
                        "away_score": None,
                        "winner": winner,
                    }
                )
            else:
                home = None
                away = None
                for team in comp.get("competitors", []):
                    if team.get("homeAway") == "home":
                        home = team
                    elif team.get("homeAway") == "away":
                        away = team

                if home and away:
                    h_name = home["team"]["displayName"]
                    a_name = away["team"]["displayName"]
                    h_score = float(home["score"])
                    a_score = float(away["score"])

                    if h_score > a_score:
                        winner = h_name
                    elif a_score > h_score:
                        winner = a_name
                    else:
                        winner = None

                    rows.append(
                        {
                            "game_date_utc": event["date"],
                            "home_team": h_name,
                            "away_team": a_name,
                            "home_score": h_score,
                            "away_score": a_score,
                            "winner": winner,
                        }
                    )

    return pd.DataFrame(rows)


def _make_matchup_key(df: pd.DataFrame) -> pd.Series:
    """Create an order-independent key ('Team A | Team B') so flipped UFC order still matches."""
    return df.apply(
        lambda r: " | ".join(sorted([str(r["home_team"]), str(r["away_team"])])),
        axis=1,
    )


def _grade_single_bet(row: pd.Series) -> str:
    """Return 'win', 'loss', or 'push' for one bet row."""
    market = row["market_key"]
    pick = row["outcome_name"]
    line = row["point"]

    # 1. Moneyline (h2h) — works for both team sports and UFC
    if market == "h2h":
        if pd.isna(row["winner"]):
            return "push"
        return "win" if pick == row["winner"] else "loss"

    h_score = row["home_score"]
    a_score = row["away_score"]

    # 2. Point Spread (spreads)
    if market == "spreads":
        if pick == row["home_team"]:
            adjusted_margin = (h_score + line) - a_score
        else:
            adjusted_margin = (a_score + line) - h_score

        if adjusted_margin > 0:
            return "win"
        elif adjusted_margin == 0:
            return "push"
        else:
            return "loss"

    # 3. Over / Under (totals)
    if market == "totals":
        total_points = h_score + a_score
        if total_points == line:
            return "push"
        if pick == "Over":
            return "win" if total_points > line else "loss"
        else:
            return "win" if total_points < line else "loss"

    return "unknown"


def _calc_profit(row: pd.Series) -> float:
    """Calculate 1-unit flat-bet profit based on result and decimal odds."""
    if row["result"] == "win":
        return row["decimal_odds"] - 1.0
    elif row["result"] == "loss":
        return -1.0
    else:
        return 0.0


def grade_bets(df_ev: pd.DataFrame, df_scores: pd.DataFrame) -> pd.DataFrame:
    """
    Match +EV bets to final ESPN results and add 'result' and 'realized_profit'.
    """
    bets = df_ev.copy()
    scores = df_scores.copy()

    bets["slate_date"] = (
        pd.to_datetime(bets["commence_time"], utc=True)
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y%m%d")
    )
    scores["slate_date"] = (
        pd.to_datetime(scores["game_date_utc"], utc=True)
        .dt.tz_convert("America/New_York")
        .dt.strftime("%Y%m%d")
    )

    bets["matchup_key"] = _make_matchup_key(bets)
    scores["matchup_key"] = _make_matchup_key(scores)

    merged = pd.merge(
        bets,
        scores[["slate_date", "matchup_key", "home_score", "away_score", "winner"]],
        on=["slate_date", "matchup_key"],
        how="inner",
    )

    merged["result"] = merged.apply(_grade_single_bet, axis=1)
    merged["realized_profit"] = merged.apply(_calc_profit, axis=1)

    return merged