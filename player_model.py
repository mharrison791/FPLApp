"""A small, transparent regression model for ranking FPL players.

Rather than calling out to an LLM, this fits one Ridge regression per
position (GKP/DEF/MID/FWD) on data already returned by the free FPL API:
underlying process stats (ICT components, expected-goal-involvement,
defensive contribution, team strength) regressed against each player's
points-per-game so far this season. The result is a data-driven "expected
points" figure that is less noisy than a single gameweek's raw score, plus
a same-shape coefficient breakdown used to explain each suggestion in
plain English.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "price",
    "selected_by_percent_f",
    "influence_per90",
    "creativity_per90",
    "threat_per90",
    "expected_goal_involvements_per_90",
    "expected_goals_conceded_per_90",
    "defensive_contribution_per_90",
    "clean_sheets_per_90",
    "team_strength",
]

FEATURE_LABELS = {
    "price": "price",
    "selected_by_percent_f": "ownership",
    "influence_per90": "influence per 90",
    "creativity_per90": "creativity per 90",
    "threat_per90": "threat per 90",
    "expected_goal_involvements_per_90": "expected goal involvement",
    "expected_goals_conceded_per_90": "expected goals conceded",
    "defensive_contribution_per_90": "defensive contribution",
    "clean_sheets_per_90": "clean sheet rate",
    "team_strength": "team strength",
}

MIN_TRAINING_MINUTES = 90
MIN_TRAINING_SAMPLE = 8


def _to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def prepare_features(elements: list[dict], teams: list[dict]) -> pd.DataFrame:
    """Build a per-player feature frame straight from bootstrap-static."""
    df = pd.DataFrame(elements)
    teams_df = pd.DataFrame(teams)

    df["minutes_f"] = _to_float(df["minutes"])
    df["points_per_game_f"] = _to_float(df["points_per_game"])
    df["selected_by_percent_f"] = _to_float(df["selected_by_percent"])
    df["price"] = _to_float(df["now_cost"]) / 10.0
    df["clean_sheets_per_90"] = _to_float(df["clean_sheets_per_90"])
    df["expected_goal_involvements_per_90"] = _to_float(df["expected_goal_involvements_per_90"])
    df["expected_goals_conceded_per_90"] = _to_float(df["expected_goals_conceded_per_90"])
    df["defensive_contribution_per_90"] = _to_float(df["defensive_contribution_per_90"])

    per90_divisor = (df["minutes_f"].clip(lower=1) / 90.0)
    df["influence_per90"] = _to_float(df["influence"]) / per90_divisor
    df["creativity_per90"] = _to_float(df["creativity"]) / per90_divisor
    df["threat_per90"] = _to_float(df["threat"]) / per90_divisor

    teams_df["team_strength"] = (
        _to_float(teams_df["strength_overall_home"]) + _to_float(teams_df["strength_overall_away"])
    ) / 2.0
    df = df.merge(
        teams_df[["id", "team_strength"]].rename(columns={"id": "team"}),
        on="team",
        how="left",
    )
    df["team_strength"] = df["team_strength"].fillna(df["team_strength"].median())

    df["position"] = df["element_type"].map({1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"})
    return df


class PlayerPointsModel:
    """One Ridge regression per position, predicting points-per-game."""

    def __init__(self) -> None:
        self.pipelines: dict[str, Pipeline] = {}
        self.fallback_medians: dict[str, float] = {}

    def fit(self, features_df: pd.DataFrame) -> None:
        trainable = features_df[features_df["minutes_f"] >= MIN_TRAINING_MINUTES]
        for position in ["GKP", "DEF", "MID", "FWD"]:
            subset = trainable[trainable["position"] == position]
            self.fallback_medians[position] = (
                float(subset["points_per_game_f"].median()) if len(subset) else 2.0
            )
            if len(subset) < MIN_TRAINING_SAMPLE:
                continue
            pipeline = Pipeline([
                ("scale", StandardScaler()),
                ("ridge", Ridge(alpha=5.0)),
            ])
            pipeline.fit(subset[FEATURE_COLS].to_numpy(), subset["points_per_game_f"].to_numpy())
            self.pipelines[position] = pipeline

    def predict(self, features_df: pd.DataFrame) -> pd.Series:
        # Per-90 features are unreliable extrapolations for anyone with only a handful of
        # minutes (a single involvement over 5 minutes implies an absurd 90-minute rate), so
        # only trust the fitted model for players with at least MIN_TRAINING_MINUTES - everyone
        # else gets the position's median points-per-game instead of a wild extrapolation.
        preds = pd.Series(index=features_df.index, dtype=float)
        enough_minutes = features_df["minutes_f"] >= MIN_TRAINING_MINUTES
        for position in ["GKP", "DEF", "MID", "FWD"]:
            mask = features_df["position"] == position
            if not mask.any():
                continue
            trust_mask = mask & enough_minutes
            fallback_mask = mask & ~enough_minutes
            if position in self.pipelines and trust_mask.any():
                preds.loc[trust_mask] = self.pipelines[position].predict(
                    features_df.loc[trust_mask, FEATURE_COLS].to_numpy()
                )
            elif trust_mask.any():
                preds.loc[trust_mask] = self.fallback_medians.get(position, 2.0)
            if fallback_mask.any():
                preds.loc[fallback_mask] = self.fallback_medians.get(position, 2.0)
        return preds.clip(lower=0)

    def explain(self, row: pd.Series) -> str:
        """A short, rules-based explanation of what's driving this player's prediction."""
        position = row["position"]
        pipeline = self.pipelines.get(position)
        if pipeline is None or row["minutes_f"] < MIN_TRAINING_MINUTES:
            return "Not enough minutes played this season yet - using the positional average."

        scaler: StandardScaler = pipeline.named_steps["scale"]
        ridge: Ridge = pipeline.named_steps["ridge"]
        x = row[FEATURE_COLS].to_numpy(dtype=float)
        z = (x - scaler.mean_) / scaler.scale_
        contributions = z * ridge.coef_
        top_idx = np.argsort(-np.abs(contributions))[:2]

        parts = []
        for i in top_idx:
            col = FEATURE_COLS[i]
            label = FEATURE_LABELS.get(col, col)
            strength = "strong" if contributions[i] > 0 else "weak"
            parts.append(f"{strength} {label}")
        return "Model driven by " + " and ".join(parts) + "."


def fixture_multiplier(avg_difficulty: float) -> float:
    """Difficulty is on FPL's 1 (easiest) - 5 (hardest) scale; 3 is neutral."""
    return max(0.5, 1 + (3.0 - avg_difficulty) * 0.08)


def availability_multiplier(status: str, chance_of_playing: float | None) -> float:
    if status in ("i", "s", "u"):  # injured, suspended, unavailable
        return 0.0
    # Pandas stores a missing chance_of_playing_next_round as NaN, not None, once the column
    # is coerced to float64 - treat both as "no doubt raised", i.e. fully available.
    if chance_of_playing is None or pd.isna(chance_of_playing):
        return 1.0
    return max(0.0, chance_of_playing / 100.0)
