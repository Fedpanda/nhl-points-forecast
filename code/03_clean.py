# Builds the clean tables the rest of the project works from:
#   data/processed/team_games.parquet     one row per team per regular-season game
#   data/processed/goalie_games.parquet   one row per goalie per regular-season game
#   data/processed/playoff_teams.parquet  the teams that made the playoffs, for every season
# Results and points come from the official NHL file, game stats from MoneyPuck.
# Stats are kept as counts (not percentages), so they can be added up over games later.

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
LAST_DATE = "2026-12-20"  # same cutoff as 01_get_results.py

# MoneyPuck stats we keep, for each game situation
# (hits, takeaways and giveaways are left out: arenas count them very differently, see 02_inspect_data)
STATS = [
    "goalsFor", "goalsAgainst",
    "shotsOnGoalFor", "shotsOnGoalAgainst",
    "xGoalsFor", "xGoalsAgainst",
    "scoreVenueAdjustedxGoalsFor", "scoreVenueAdjustedxGoalsAgainst",
    "highDangerxGoalsFor", "highDangerxGoalsAgainst",
    "shotAttemptsFor", "shotAttemptsAgainst",                                    # Corsi
    "scoreAdjustedShotsAttemptsFor", "scoreAdjustedShotsAttemptsAgainst",
    "unblockedShotAttemptsFor", "unblockedShotAttemptsAgainst",                  # Fenwick
    "scoreAdjustedUnblockedShotAttemptsFor", "scoreAdjustedUnblockedShotAttemptsAgainst",
    "faceOffsWonFor", "faceOffsWonAgainst",
    "penaltiesFor", "penaltiesAgainst",                                          # For = taken by the team
    "iceTime",
]
SITUATIONS = {"all": "all", "5on5": "ev", "5on4": "pp", "4on5": "pk"}  # MoneyPuck name -> our prefix


def nhl_team_codes(team, season):
    """MoneyPuck team codes -> NHL codes. MoneyPuck uses old codes for four teams and calls Phoenix
    "ARI" even before the 2014 rename."""
    team = team.replace({"L.A": "LAK", "N.J": "NJD", "S.J": "SJS", "T.B": "TBL"})
    return team.mask((team == "ARI") & (season <= 2013), "PHX")



# ---- official results ----
nhl = pd.read_csv(RAW / "nhl_team_games.csv")
nhl["home_or_away"] = nhl["homeRoad"].map({"H": "HOME", "R": "AWAY"})

# the file only has the opponent's abbreviation, so a team's own one comes from the other row of the game
own = nhl[["gameId", "home_or_away", "opponentTeamAbbrev"]].rename(columns={"opponentTeamAbbrev": "team"})
own["home_or_away"] = own["home_or_away"].map({"HOME": "AWAY", "AWAY": "HOME"})
nhl = nhl.merge(own, on=["gameId", "home_or_away"], validate="one_to_one")

# a game went to a shootout if one of the two teams won it in a shootout
nhl["shootout"] = nhl.groupby("gameId")["winsInShootout"].transform("sum").astype(int)

results = pd.DataFrame({
    "season": nhl["gameId"] // 1_000_000,   # start year, e.g. 2008 for 2008-09
    "game_id": nhl["gameId"],
    "date": pd.to_datetime(nhl["gameDate"]),
    "team": nhl["team"],
    "opponent": nhl["opponentTeamAbbrev"],
    "home_or_away": nhl["home_or_away"],
    "points": nhl["points"],
    "win": nhl["wins"],
    "ot_loss": nhl["otLosses"],             # includes shootout losses
    "shootout": nhl["shootout"],
    "shootout_win": nhl["winsInShootout"],
})

assert (results["game_id"].value_counts() == 2).all(), "every game should appear once per team"
assert (results["points"] == 2 * results["win"] + results["ot_loss"]).all()


# ---- MoneyPuck game stats ----
mp = pd.read_csv(RAW / "Game-level All Teams.csv",
                 usecols=["season", "gameId", "team", "gameDate", "situation", "playoffGame"] + STATS)
# match on team, not home/away: MoneyPuck's home/away column is wrong for Arizona in 2011-2013
mp["team"] = nhl_team_codes(mp["team"], mp["season"])

# a team that played a playoff game made the playoffs (needed in 07), after that we only keep the regular season
playoff_teams = mp.loc[mp["playoffGame"] == 1, ["season", "team"]].drop_duplicates()
mp = mp[(mp["playoffGame"] == 0) & (mp["gameDate"] <= int(LAST_DATE.replace("-", "")))]

# one column per stat and situation, e.g. ev_xGoalsFor for 5-on-5 expected goals
stats = mp[mp["situation"] == "all"][["gameId", "team"]]
for situation, prefix in SITUATIONS.items():
    part = mp[mp["situation"] == situation][["gameId", "team"] + STATS]
    part = part.rename(columns={s: f"{prefix}_{s}" for s in STATS})
    stats = stats.merge(part, on=["gameId", "team"], validate="one_to_one")


# ---- merge ----
# keep every official game; the few games MoneyPuck is missing get empty stats
team_games = results.merge(stats, left_on=["game_id", "team"], right_on=["gameId", "team"],
                           how="left", validate="one_to_one", indicator=True).drop(columns="gameId")
assert len(stats) == (team_games["_merge"] == "both").sum(), "some MoneyPuck rows found no official game"
team_games = team_games.drop(columns="_merge")

missing = team_games[team_games["all_xGoalsFor"].isna()]
print(len(missing) // 2, "games missing in MoneyPuck:", sorted(missing["game_id"].unique().tolist()))

# the team's game number within its season: 1 for its first game, 82 for its last
team_games = team_games.sort_values(["season", "team", "date"])
team_games["game_number"] = team_games.groupby(["season", "team"]).cumcount() + 1


# ---- goalies ----
goalie_cols = ["playerId", "name", "season", "gameId", "playerTeam", "situation", "icetime", "xGoals", "goals"]
goalies = pd.concat([pd.read_csv(RAW / f, usecols=goalie_cols)
                     for f in ["Goalies_2008-2024.csv", "Goalies_2025.csv"]])
goalies = goalies[goalies["situation"] == "all"].drop(columns="situation")

goalies["team"] = nhl_team_codes(goalies["playerTeam"], goalies["season"])

# keep regular-season games only (the inner merge drops playoff games)
goalie_games = goalies.merge(team_games[["game_id", "team"]], left_on=["gameId", "team"],
                             right_on=["game_id", "team"], validate="many_to_one")
goalie_games = goalie_games[["season", "game_id", "team", "playerId", "name", "icetime", "xGoals", "goals"]]
goalie_games = goalie_games.rename(columns={"playerId": "goalie_id", "icetime": "ice_time",
                                            "xGoals": "xgoals_faced", "goals": "goals_allowed"})


# ---- relocated teams ----
# Atlanta moved to Winnipeg (2011) and Phoenix/Arizona to Utah (2024). The players moved with the team,
# so every season gets the current code. The code used at the time stays in team_then.
RELOCATED = {"ATL": "WPG", "PHX": "UTA", "ARI": "UTA"}
team_games["team_then"] = team_games["team"]
team_games["team"] = team_games["team"].replace(RELOCATED)
team_games["opponent"] = team_games["opponent"].replace(RELOCATED)
goalie_games["team"] = goalie_games["team"].replace(RELOCATED)
playoff_teams["team"] = playoff_teams["team"].replace(RELOCATED)


# ---- save ----
PROCESSED.mkdir(parents=True, exist_ok=True)
team_games.to_parquet(PROCESSED / "team_games.parquet", index=False)
goalie_games.to_parquet(PROCESSED / "goalie_games.parquet", index=False)
playoff_teams.to_parquet(PROCESSED / "playoff_teams.parquet", index=False)
print("team_games:", team_games.shape, "| goalie_games:", goalie_games.shape, "| playoff_teams:", playoff_teams.shape)
