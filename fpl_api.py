"""Thin client for the public Fantasy Premier League API.

No authentication is required for the endpoints used here - they all
serve public data about players, teams, gameweeks, and individual
manager (team) entries.
"""
from __future__ import annotations

import requests
import streamlit as st

BASE_URL = "https://fantasy.premierleague.com/api"
TIMEOUT = 10

POSITION_ORDER = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


class FPLApiError(Exception):
    """Raised when the FPL API returns an unexpected response."""


def _get(path: str) -> dict:
    url = f"{BASE_URL}/{path}"
    try:
        resp = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": "Mozilla/5.0"})
    except requests.RequestException as exc:
        raise FPLApiError(f"Could not reach the FPL API: {exc}") from exc

    if resp.status_code == 404:
        raise FPLApiError("Not found (404). Double-check the team ID.")
    if not resp.ok:
        raise FPLApiError(f"FPL API returned status {resp.status_code}.")

    try:
        return resp.json()
    except ValueError as exc:
        raise FPLApiError("FPL API returned an unreadable response.") from exc


@st.cache_data(ttl=3600, show_spinner=False)
def get_bootstrap_data() -> dict:
    """Static-ish reference data: all players, teams, and gameweeks."""
    return _get("bootstrap-static/")


@st.cache_data(ttl=1800, show_spinner=False)
def get_fixtures(event: int | None = None) -> list:
    path = "fixtures/"
    if event is not None:
        path += f"?event={event}"
    return _get(path)


@st.cache_data(ttl=300, show_spinner=False)
def get_entry(team_id: int) -> dict:
    """Manager/team summary info."""
    return _get(f"entry/{team_id}/")


@st.cache_data(ttl=300, show_spinner=False)
def get_entry_history(team_id: int) -> dict:
    """Per-gameweek history, past seasons, and chips used for a team."""
    return _get(f"entry/{team_id}/history/")


@st.cache_data(ttl=300, show_spinner=False)
def get_entry_picks(team_id: int, event: int) -> dict:
    """The 15-player squad selected by a team for a given gameweek."""
    return _get(f"entry/{team_id}/event/{event}/picks/")


@st.cache_data(ttl=300, show_spinner=False)
def get_entry_transfers(team_id: int) -> list:
    return _get(f"entry/{team_id}/transfers/")


@st.cache_data(ttl=1800, show_spinner=False)
def get_classic_league_standings(league_id: int) -> dict:
    """Standings for a classic league (314 is the global 'Overall' league)."""
    return _get(f"leagues-classic/{league_id}/standings/")


def current_or_last_event(events: list[dict]) -> dict:
    """Return the current gameweek, or the most recently finished one."""
    for event in events:
        if event.get("is_current"):
            return event
    finished = [e for e in events if e.get("finished")]
    if finished:
        return finished[-1]
    return events[0]
