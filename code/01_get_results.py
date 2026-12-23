# Downloads the official regular-season results (one row per team per game)
# from the NHL stats API, for seasons 2008-09 to the current one.
# We need these because the MoneyPuck data doesn't say who won shootouts.

import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.nhle.com/stats/rest/en/team/summary"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "nhl_team_games.csv"
SEASONS = [f"{y}{y + 1}" for y in range(2008, 2027)]
PAGE_SIZE = 100


def fetch_season(season):
    rows = []
    start = 0
    while True:
        params = {
            "isAggregate": "false",
            "isGame": "true",
            "start": start,
            "limit": PAGE_SIZE,
            # sort by date and team so the pages don't overlap
            "sort": '[{"property":"gameDate","direction":"ASC"},{"property":"teamId","direction":"ASC"}]',
            "factCayenneExp": "gamesPlayed>=1",
            "cayenneExp": f"gameTypeId=2 and seasonId<={season} and seasonId>={season}",  # 2 = regular season
        }
        r = requests.get(URL, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        rows += data["data"]
        start += PAGE_SIZE
        if start >= data["total"]:
            break
        time.sleep(0.3)
    print(season, len(rows), "rows")
    return rows


rows = []
for season in SEASONS:
    rows += fetch_season(season)

games = pd.DataFrame(rows)
games = games[games["gameDate"] <= "2026-12-20"] # the current season keeps growing, so we stop at a fixed date to keep reruns identical
OUT.parent.mkdir(parents=True, exist_ok=True)
games.to_csv(OUT, index=False)
print("saved", len(games), "rows to", OUT)
