# Builds the table for the models: one row per team and season after 10, 20, ... 70 games.
#   data/processed/features.parquet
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

at_cutoff = games["game_number"].isin(CUTOFFS)
features = games.loc[at_cutoff, ["season", "team", "team_then", "game_number", "date"]]
features = features.rename(columns={"game_number": "n"})
features = features.join(now.add_prefix("now_")).join(rating.add_prefix("rating_"))

# conference, for the rank in the final table
east = ["BOS", "BUF", "CAR", "FLA", "MTL", "NJD", "NYI", "NYR", "OTT", "PHI", "PIT", "TBL", "TOR", "WSH"]
# in 2013 Detroit and Columbus moved to the East and Winnipeg to the West
new_in_east = features["season"].ge(2013) & features["team"].isin(["DET", "CBJ"])
still_in_east = features["season"].lt(2013) & features["team"].eq("WPG")
features["conference"] = np.where(features["team"].isin(east) | new_in_east | still_in_east, "East", "West")


# ---- target: points per game over the rest of the season ----
season = games.groupby(["season", "team"])
features["banked_points"] = season["points"].cumsum()
features["final_points"] = season["points"].transform("sum")
features["remaining_games"] = season["games"].transform("sum") - features["n"]
features["target_ppg_rest"] = (features["final_points"] - features["banked_points"]) / features["remaining_games"]

# the current season isn't over yet, so it has no target
current = features["season"] == features["season"].max()
features.loc[current, ["final_points", "remaining_games", "target_ppg_rest"]] = np.nan


# ---- goalie: the one who has played the most this season ----
# goals he saved compared to an average goalie, in % of the goals an average goalie would let in,
# times his share of the ice time (a hot goalie who rarely plays doesn't help much)
goalies = pd.read_parquet(PROCESSED / "goalie_games.parquet")
goalies = goalies.merge(games[["game_id", "team", "game_number"]], on=["game_id", "team"])
main_goalies = []
for n in CUTOFFS:
    so_far = goalies[goalies["game_number"] <= n]
    g = so_far.groupby(["season", "team", "goalie_id"])[["ice_time", "xgoals_faced", "goals_allowed"]].sum()
    g = g.reset_index().sort_values("ice_time")
    g["share"] = g["ice_time"] / g.groupby(["season", "team"])["ice_time"].transform("sum")
    g["goalie"] = 100 * g["share"] * (g["xgoals_faced"] - g["goals_allowed"]) / g["xgoals_faced"]
    main = g.groupby(["season", "team"]).tail(1)   # sorted by ice time, so the last one played the most
    main_goalies.append(main[["season", "team", "goalie"]].assign(n=n))
features = features.merge(pd.concat(main_goalies), on=["season", "team", "n"], how="left")


# ---- opponents: how good are they, going by their goal difference rating on the day of the cutoff ----
strength = games[["team", "date"]].assign(strength=rating["goal_diff"]).sort_values("date")
schedule = games[["season", "team", "opponent", "game_number"]].merge(features[["season", "team", "n", "date"]],
                                                                      on=["season", "team"])
schedule = pd.merge_asof(schedule.sort_values("date"), strength.rename(columns={"team": "opponent"}),
                         on="date", by="opponent")
played = schedule["game_number"] <= schedule["n"]
for name, part in {"opponents_so_far": schedule[played], "opponents_left": schedule[~played]}.items():
    average = part.groupby(["season", "team", "n"])["strength"].mean().rename(name)
    features = features.join(average, on=["season", "team", "n"])


features = features.sort_values(["season", "team", "n"], ignore_index=True)
features.to_parquet(PROCESSED / "features.parquet", index=False)
print("features:", features.shape)
