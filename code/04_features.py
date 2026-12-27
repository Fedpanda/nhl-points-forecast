# Builds the tables for the models.
#   data/processed/features.parquet         one row per team and season after its own 10th, 20th, ... 70th game
#   data/processed/features_by_day.parquet  the same, but with all teams on the same day (for the playoffs in 07)
#
# We don't know yet which numbers tell us how good a team is, so we build many candidates here (16 stats,
# the main goalie and the opponents) and check in 05 which ones help.
#
# Every stat comes in two versions:
#   now_...     this season only, up to the cutoff
#   rating_...  all games the team has played so far, earlier seasons too, but old games slowly fade out
# The features only use games up to the cutoff, the target only the games after it.

import numpy as np
import pandas as pd

from helpers import CUTOFFS, PROCESSED, load_games, ratings, running_totals, stats

games = load_games()
now = stats(running_totals(games))
rating = ratings(games)

season = games.groupby(["season", "team"])
games["banked_points"] = season["points"].cumsum()
games["final_points"] = season["points"].transform("sum")
games["remaining_games"] = season["games"].transform("sum") - games["game_number"]

goalies = pd.read_parquet(PROCESSED / "goalie_games.parquet")
goalies = goalies.merge(games[["game_id", "team", "date"]], on=["game_id", "team"])
goalies = goalies.rename(columns={"date": "game_date"})


def build_features(last_games):
    """One row per team, season and cutoff n. last_games holds the last game of every team up to the cutoff,
    date is the day of the cutoff."""
    features = last_games[["season", "team", "team_then", "n", "date"]]
    features = features.join(now.add_prefix("now_")).join(rating.add_prefix("rating_"))

    # conference, for the rank in the final table
    east = ["BOS", "BUF", "CAR", "FLA", "MTL", "NJD", "NYI", "NYR", "OTT", "PHI", "PIT", "TBL", "TOR", "WSH"]
    # in 2013 Detroit and Columbus moved to the East and Winnipeg to the West
    new_in_east = features["season"].ge(2013) & features["team"].isin(["DET", "CBJ"])
    still_in_east = features["season"].lt(2013) & features["team"].eq("WPG")
    features["conference"] = np.where(features["team"].isin(east) | new_in_east | still_in_east, "East", "West")

    # ---- target: points per game over the rest of the season ----
    features = features.join(last_games[["banked_points", "final_points", "remaining_games"]])
    features["target_ppg_rest"] = (features["final_points"] - features["banked_points"]) / features["remaining_games"]

    # the current season isn't over yet, so it has no target
    current = features["season"] == games["season"].max()
    features.loc[current, ["final_points", "remaining_games", "target_ppg_rest"]] = np.nan

    # ---- goalie: the one who has played the most this season ----
    # goals he saved compared to an average goalie, in % of the goals an average goalie would let in,
    # times his share of the ice time (a hot goalie who rarely plays doesn't help much)
    team = ["season", "team", "n"]
    so_far = goalies.merge(features[team + ["date"]], on=["season", "team"])
    so_far = so_far[so_far["game_date"] <= so_far["date"]]
    g = so_far.groupby(team + ["goalie_id"])[["ice_time", "xgoals_faced", "goals_allowed"]].sum()
    g = g.reset_index().sort_values("ice_time")
    g["share"] = g["ice_time"] / g.groupby(team)["ice_time"].transform("sum")
    g["goalie"] = 100 * g["share"] * (g["xgoals_faced"] - g["goals_allowed"]) / g["xgoals_faced"]
    main = g.groupby(team).tail(1)   # sorted by ice time, so the last one played the most
    features = features.merge(main[team + ["goalie"]], on=team, how="left")

    # ---- opponents: how good are they, going by their goal difference rating on the day of the cutoff ----
    strength = games[["team", "date"]].assign(strength=rating["goal_diff"]).sort_values("date")
    schedule = games[["season", "team", "opponent", "date"]].rename(columns={"date": "game_date"})
    schedule = schedule.merge(features[team + ["date"]], on=["season", "team"])
    schedule = pd.merge_asof(schedule.sort_values("date"), strength.rename(columns={"team": "opponent"}),
                             on="date", by="opponent")
    played = schedule["game_date"] <= schedule["date"]
    for name, part in {"opponents_so_far": schedule[played], "opponents_left": schedule[~played]}.items():
        features = features.join(part.groupby(team)["strength"].mean().rename(name), on=team)

    return features.sort_values(team, ignore_index=True)


# ---- every team after its own 10th, 20th, ... game ----
own_cutoff = games[games["game_number"].isin(CUTOFFS)].assign(n=lambda g: g["game_number"])
features = build_features(own_cutoff)
features.to_parquet(PROCESSED / "features.parquet", index=False)
print("features:", features.shape)


# ---- all teams on the same day: the first day on which the teams have played n games on average ----
same_day = []
for _, g in games.groupby("season"):
    played = g.groupby("date").size().cumsum() / g["team"].nunique()   # games per team up to every day
    for n in CUTOFFS:
        if played.max() >= n:
            day = played[played >= n].index[0]
            last_game = g[g["date"] <= day].groupby("team").tail(1)
            same_day.append(last_game.assign(n=n, date=day))
by_day = build_features(pd.concat(same_day))

# who really made the playoffs
playoffs = pd.read_parquet(PROCESSED / "playoff_teams.parquet").assign(playoffs=1)
by_day = by_day.merge(playoffs, on=["season", "team"], how="left").fillna({"playoffs": 0})
by_day.loc[by_day["season"] == games["season"].max(), "playoffs"] = np.nan   # not decided yet
by_day.to_parquet(PROCESSED / "features_by_day.parquet", index=False)
print("features_by_day:", by_day.shape)
