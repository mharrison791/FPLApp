"""EPL Fantasy Team Analyzer

A Streamlit app that takes a Fantasy Premier League team (entry) ID and
shows trend and squad analysis for it: points/rank history, chip usage,
transfer hits, and the current squad with per-player detail.
"""
import re

import altair as alt
import pandas as pd
import streamlit as st

from fpl_api import (
    FPLApiError,
    POSITION_ORDER,
    current_or_last_event,
    get_bootstrap_data,
    get_classic_league_standings,
    get_entry,
    get_entry_history,
    get_entry_picks,
    get_entry_transfers,
    get_fixtures,
)
from player_model import (
    PlayerPointsModel,
    availability_multiplier,
    fixture_multiplier,
    prepare_features,
)

st.set_page_config(page_title="FPL Team Analyzer", page_icon="⚽", layout="wide")

OVERALL_LEAGUE_ID = 314
FIXTURE_LOOKAHEAD = 5


# --------------------------------------------------------------------------
# Data loading / shaping helpers
# --------------------------------------------------------------------------

@st.cache_data(ttl=1800, show_spinner=False)
def build_reference_frames():
    boot = get_bootstrap_data()
    teams = pd.DataFrame(boot["teams"])[["id", "name", "short_name"]].rename(
        columns={"id": "team_id", "name": "team_name", "short_name": "team_short"}
    )
    players = pd.DataFrame(boot["elements"])
    players["position"] = players["element_type"].map(POSITION_ORDER)
    players["price"] = players["now_cost"] / 10.0
    players = players.merge(teams, left_on="team", right_on="team_id", how="left")
    players = players[
        [
            "id",
            "code",
            "web_name",
            "first_name",
            "second_name",
            "position",
            "team_name",
            "team_short",
            "team",
            "price",
            "total_points",
            "event_points",
            "form",
            "selected_by_percent",
            "points_per_game",
            "status",
            "chance_of_playing_next_round",
        ]
    ]
    events = pd.DataFrame(boot["events"])
    return players, teams, events


def next_fixture_lookup(events_df: pd.DataFrame, teams_df: pd.DataFrame) -> dict:
    """team_id -> 'OPP (H)' style string for the next unfinished gameweek."""
    upcoming = events_df[~events_df["finished"]]
    if upcoming.empty:
        return {}
    target_event = int(upcoming.iloc[0]["id"])
    try:
        fixtures = get_fixtures(target_event)
    except FPLApiError:
        return {}

    short_names = teams_df.set_index("team_id")["team_short"].to_dict()
    lookup: dict[int, str] = {}
    for fx in fixtures:
        home, away = fx["team_h"], fx["team_a"]
        lookup[home] = f"{short_names.get(away, '?')} (H)"
        lookup[away] = f"{short_names.get(home, '?')} (A)"
    return lookup


def load_team(team_id: int):
    entry = get_entry(team_id)
    history = get_entry_history(team_id)
    return entry, history


@st.cache_data(ttl=1800, show_spinner=False)
def fixture_difficulty_by_team(lookahead: int = FIXTURE_LOOKAHEAD) -> dict:
    """team_short -> average fixture difficulty (1=easiest, 5=hardest) over the next few GWs."""
    try:
        all_fixtures = get_fixtures()
    except FPLApiError:
        return {}
    _, teams_df, _ = build_reference_frames()
    team_short = teams_df.set_index("team_id")["team_short"].to_dict()

    upcoming = [f for f in all_fixtures if not f["finished"] and f.get("event")]
    next_events = sorted({f["event"] for f in upcoming})[:lookahead]
    relevant = [f for f in upcoming if f["event"] in next_events]

    diffs: dict[int, list[int]] = {}
    for f in relevant:
        diffs.setdefault(f["team_h"], []).append(f["team_h_difficulty"])
        diffs.setdefault(f["team_a"], []).append(f["team_a_difficulty"])

    return {
        team_short[team]: round(sum(vals) / len(vals), 2)
        for team, vals in diffs.items()
        if team in team_short
    }


@st.cache_resource(ttl=1800)
def get_fitted_model():
    """Fit one Ridge regression per position on the latest bootstrap data. Cached as a resource
    (not plain data) since it holds sklearn Pipeline objects."""
    boot = get_bootstrap_data()
    features_df = prepare_features(boot["elements"], boot["teams"])
    model = PlayerPointsModel()
    model.fit(features_df)
    return model, features_df


def compute_player_projections(fixture_diff: dict) -> pd.DataFrame:
    """Every player's model-predicted points-per-game, adjusted for upcoming fixtures and availability."""
    model, features_df = get_fitted_model()
    df = features_df.copy()
    df["predicted_ppg"] = model.predict(df)

    _, teams_df, _ = build_reference_frames()
    df = df.merge(teams_df[["team_id", "team_short"]], left_on="team", right_on="team_id", how="left")

    df["fixture_difficulty"] = df["team_short"].map(fixture_diff).fillna(3.0)
    df["fixture_mult"] = df["fixture_difficulty"].apply(fixture_multiplier)
    df["avail_mult"] = df.apply(
        lambda r: availability_multiplier(r["status"], r["chance_of_playing_next_round"]), axis=1
    )
    df["projected_pts"] = df["predicted_ppg"] * df["fixture_mult"] * df["avail_mult"]
    return df


def build_candidate_pool(
    projections_df: pd.DataFrame,
    exclude_ids: set,
    position: str | None = None,
    max_price: float | None = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """Top N eligible players by fixture- and availability-adjusted projected points."""
    pool = projections_df[~projections_df["id"].isin(exclude_ids)].copy()
    pool = pool[pool["status"] != "u"]
    if position:
        pool = pool[pool["position"] == position]
    if max_price is not None:
        pool = pool[pool["price"] <= max_price]
    return pool.sort_values("projected_pts", ascending=False).head(top_n)


def _zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if not std or pd.isna(std):
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def top_targets_across_positions(
    projections_df: pd.DataFrame, exclude_ids: set, n: int = 10, guaranteed_per_position: int = 2
) -> pd.DataFrame:
    """Best transfer targets, ranked by how far each player's projection stands out from their own
    position's peers (so raw points don't just crown every forward over cheaper standout defenders).
    Guarantees a couple of picks per position so all four positions are represented, then fills the
    remaining slots with the single best z-scores left in the pool."""
    pool = projections_df[~projections_df["id"].isin(exclude_ids)].copy()
    pool = pool[pool["status"] != "u"]
    pool["position_z"] = pool.groupby("position")["projected_pts"].transform(_zscore)
    pool = pool.sort_values("position_z", ascending=False)

    guaranteed = pool.groupby("position", group_keys=False).head(guaranteed_per_position)
    remaining = pool.drop(guaranteed.index)
    fill_n = max(0, n - len(guaranteed))
    combined = pd.concat([guaranteed, remaining.head(fill_n)])
    return combined.sort_values("position_z", ascending=False).head(n)


def get_top_manager_insights(gameweek: int, players_df: pd.DataFrame, sample_size: int = 8) -> dict | None:
    """Compare the highest-scoring FPL managers this gameweek: their scores, captains, and template."""
    try:
        standings = get_classic_league_standings(OVERALL_LEAGUE_ID)
    except FPLApiError:
        return None

    results = standings.get("standings", {}).get("results", [])[:sample_size]
    if not results:
        return None

    scores = [r["event_total"] for r in results if r.get("event_total") is not None]
    id_to_name = players_df.set_index("id")["web_name"].to_dict()

    captain_counts: dict[str, int] = {}
    ownership_counts: dict[str, int] = {}
    picks_seen = 0
    for row in results:
        try:
            picks = get_entry_picks(row["entry"], gameweek)
        except FPLApiError:
            continue
        picks_seen += 1
        for p in picks.get("picks", []):
            name = id_to_name.get(p["element"], f"Player #{p['element']}")
            ownership_counts[name] = ownership_counts.get(name, 0) + 1
            if p.get("is_captain"):
                captain_counts[name] = captain_counts.get(name, 0) + 1

    if picks_seen == 0:
        return None

    return {
        "sample_size": picks_seen,
        "average_gw_points_of_top_managers": round(sum(scores) / len(scores), 1) if scores else None,
        "top_manager_gw_scores": scores,
        "most_captained_by_top_managers": sorted(captain_counts.items(), key=lambda x: -x[1])[:5],
        "most_owned_by_top_managers": sorted(ownership_counts.items(), key=lambda x: -x[1])[:8],
    }


def _compact_html(html: str) -> str:
    """Collapse a multi-line, indented HTML literal to a single line.

    st.markdown runs raw HTML through a CommonMark parser first: a blank line
    followed by 4+ spaces of indentation is parsed as an *indented code block*
    rather than continued raw HTML, which is exactly the shape Python's
    triple-quoted, source-indented f-strings produce. Stripping every newline
    (plus the indentation that follows it) removes any chance of that.
    """
    return re.sub(r"\n\s*", "", html.strip())


TEAM_PALETTE = [
    "#c0392b", "#2980b9", "#27ae60", "#8e44ad", "#d35400", "#16a085",
    "#2c3e50", "#f39c12", "#7f8c8d", "#e74c3c", "#2ecc71", "#3498db",
    "#9b59b6", "#1abc9c", "#e67e22",
]

PLAYER_PHOTO_URL = "https://resources.premierleague.com/premierleague/photos/players/110x140/p{code}.png"

# Static SVG pitch markings (touchline, halfway line, center circle, penalty/six-yard boxes,
# corner arcs) drawn in a fixed viewBox and stretched to fill the pitch container.
PITCH_MARKINGS_SVG = """
<svg viewBox="0 0 300 400" preserveAspectRatio="none"
  style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;">
  <g fill="none" stroke="#ffffff" stroke-opacity="0.32" stroke-width="2">
    <rect x="10" y="10" width="280" height="380" rx="4" />
    <line x1="10" y1="200" x2="290" y2="200" />
    <circle cx="150" cy="200" r="42" />
    <rect x="70" y="10" width="160" height="62" />
    <rect x="112" y="10" width="76" height="26" />
    <path d="M 116 72 A 42 42 0 0 0 184 72" />
    <rect x="70" y="328" width="160" height="62" />
    <rect x="112" y="364" width="76" height="26" />
    <path d="M 116 328 A 42 42 0 0 1 184 328" />
    <path d="M 10 10 A 14 14 0 0 1 24 24" />
    <path d="M 290 10 A 14 14 0 0 0 276 24" />
    <path d="M 10 390 A 14 14 0 0 0 24 376" />
    <path d="M 290 390 A 14 14 0 0 1 276 376" />
  </g>
  <circle cx="150" cy="200" r="2.5" fill="#ffffff" fill-opacity="0.32" />
</svg>
"""

_FORMATION_STYLE_INJECTED_ONCE = """
<style>
@keyframes fplFadeIn { from { opacity:0; transform:translateY(6px); } to { opacity:1; transform:none; } }
.fpl-card { animation: fplFadeIn .35s ease both; transition: transform .15s ease, box-shadow .15s ease; }
.fpl-card:hover { transform: translateY(-4px) scale(1.035); z-index: 2; }
.fpl-card-pitch:hover { box-shadow: 0 10px 24px rgba(0,0,0,0.5); }
.fpl-card-bench:hover { box-shadow: 0 8px 18px rgba(0,0,0,0.22); }
</style>
"""


def team_color(short: str) -> str:
    return TEAM_PALETTE[hash(short) % len(TEAM_PALETTE)]


def points_color(pts, variant: str) -> str:
    try:
        pts = int(pts)
    except (TypeError, ValueError):
        return "#cbd5e1" if variant == "pitch" else "#555555"
    if pts >= 8:
        return "#fbbf24" if variant == "pitch" else "#b8860b"
    if pts >= 4:
        return "#4ade80" if variant == "pitch" else "#1e7e34"
    if pts <= 0:
        return "#94a3b8" if variant == "pitch" else "#888888"
    return "#e2e8f0" if variant == "pitch" else "#1b1b1b"


def player_photo_html(row: pd.Series, size: int) -> str:
    color = team_color(row["team_short"])
    photo_url = PLAYER_PHOTO_URL.format(code=row["code"])
    return f"""
    <div style="position:relative;width:{size}px;height:{size}px;border-radius:50%;
      background:{color};border:2px solid {color};box-shadow:0 3px 8px rgba(0,0,0,0.45);
      overflow:hidden;flex-shrink:0;">
      <img src="{photo_url}" loading="lazy" onerror="this.style.opacity='0'"
        style="width:100%;height:100%;object-fit:cover;object-position:top center;" />
      <div style="position:absolute;bottom:-1px;right:-1px;background:#0f172a;color:#fff;
        font-size:8px;font-weight:800;letter-spacing:.02em;padding:1px 3px;border-radius:5px 0 4px 0;
        line-height:1.4;">{row['team_short']}</div>
    </div>
    """


def player_card_html(row: pd.Series, variant: str = "pitch") -> str:
    badge = ""
    if row["role"] == "C":
        badge = (
            '<div style="position:absolute;top:-7px;right:-7px;width:19px;height:19px;'
            'border-radius:50%;background:#fbbf24;color:#1b1b1b;font-size:10px;font-weight:800;'
            'display:flex;align-items:center;justify-content:center;border:2px solid #78350f;'
            'box-shadow:0 1px 4px rgba(0,0,0,0.5);">C</div>'
        )
    elif row["role"] == "VC":
        badge = (
            '<div style="position:absolute;top:-7px;right:-7px;width:19px;height:19px;'
            'border-radius:50%;background:#e2e8f0;color:#1b1b1b;font-size:10px;font-weight:800;'
            'display:flex;align-items:center;justify-content:center;border:2px solid #64748b;'
            'box-shadow:0 1px 4px rgba(0,0,0,0.5);">V</div>'
        )

    multiplier = row["multiplier"]
    display_pts = row["event_points"] * multiplier if multiplier > 0 else row["event_points"]
    multiplier_tag = f" &times;{multiplier}" if multiplier > 1 else ""

    if variant == "pitch":
        card_bg = "background:rgba(15,23,42,0.42);backdrop-filter:blur(7px);-webkit-backdrop-filter:blur(7px);"
        border = "border:1px solid rgba(255,255,255,0.28);"
        name_color = "#ffffff"
        meta_color = "rgba(255,255,255,0.75)"
        shadow = "box-shadow:0 6px 16px rgba(0,0,0,0.4);"
        photo_size = 52
    else:
        card_bg = "background:#ffffff;"
        border = "border:1px solid rgba(0,0,0,0.08);"
        name_color = "#111111"
        meta_color = "#666666"
        shadow = "box-shadow:0 2px 6px rgba(0,0,0,0.15);"
        photo_size = 40

    return f"""
    <div class="fpl-card fpl-card-{variant}" style="position:relative;display:inline-flex;
      flex-direction:column;align-items:center;{card_bg}{border}{shadow}
      border-radius:14px;padding:8px 10px;min-width:92px;margin:5px;">
      {badge}
      {player_photo_html(row, photo_size)}
      <div style="font-weight:700;font-size:12.5px;white-space:nowrap;max-width:110px;
        overflow:hidden;text-overflow:ellipsis;color:{name_color};margin-top:5px;">{row['web_name']}</div>
      <div style="font-size:17px;font-weight:800;color:{points_color(display_pts, variant)};line-height:1.3;">{display_pts}<span
        style="font-size:10px;font-weight:600;"> pts{multiplier_tag}</span></div>
      <div style="font-size:10px;color:{meta_color};">{row['total_points']} tot &middot; {row['selected_by_percent']}% owned</div>
    </div>
    """


def render_formation(starting_df: pd.DataFrame, bench_df: pd.DataFrame) -> str:
    rows_html = ""
    for pos in ["FWD", "MID", "DEF", "GKP"]:
        group = starting_df[starting_df["position"] == pos]
        if group.empty:
            continue
        cards = "".join(player_card_html(r, "pitch") for _, r in group.iterrows())
        rows_html += (
            '<div style="position:relative;display:flex;justify-content:space-evenly;'
            f'flex-wrap:wrap;margin:14px 0;">{cards}</div>'
        )

    pitch_html = f"""
    {_FORMATION_STYLE_INJECTED_ONCE}
    <div style="position:relative;overflow:hidden;border-radius:16px;
      background:
        radial-gradient(ellipse at 50% -10%, rgba(255,255,255,0.10), transparent 55%),
        repeating-linear-gradient(115deg, #1f7a35 0px, #1f7a35 38px, #1b6e30 38px, #1b6e30 76px);
      box-shadow:inset 0 0 70px rgba(0,0,0,0.4), 0 8px 20px rgba(0,0,0,0.25);
      border:1px solid #163f1f;padding:20px 10px;">
      {PITCH_MARKINGS_SVG}
      <div style="position:relative;">{rows_html}</div>
    </div>
    """

    bench_cards = "".join(player_card_html(r, "bench") for _, r in bench_df.iterrows())
    bench_html = f"""
    <div style="margin-top:16px;">
      <div style="font-size:13px;font-weight:700;color:#666;margin-bottom:6px;
        text-transform:uppercase;letter-spacing:.04em;">Bench</div>
      <div style="display:flex;justify-content:flex-start;flex-wrap:wrap;background:#f4f5f7;
        border-radius:14px;padding:12px;border:1px solid rgba(0,0,0,0.06);">{bench_cards}</div>
    </div>
    """
    return _compact_html(pitch_html + bench_html)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

title_col, input_col, button_col = st.columns([3, 2, 1], vertical_alignment="bottom")
with title_col:
    st.title("⚽ EPL Fantasy Team Analyzer")
with input_col:
    team_id_input = st.text_input(
        "FPL Team ID", placeholder="e.g. 1234567", label_visibility="collapsed"
    )
with button_col:
    load_clicked = st.button("Load Team", type="primary", use_container_width=True)

st.caption(
    "Enter your Fantasy Premier League team ID above. Find it in the URL when viewing your "
    "team on the official FPL site: fantasy.premierleague.com/entry/**YOUR_ID**/event/1"
)

if "team_id" not in st.session_state:
    st.session_state.team_id = None

if load_clicked:
    cleaned = team_id_input.strip()
    if not cleaned.isdigit():
        st.error("Team ID should be a number.")
    else:
        st.session_state.team_id = int(cleaned)

if not st.session_state.team_id:
    st.info("Enter a team ID above and click **Load Team** to get started.")
    st.stop()

team_id = st.session_state.team_id

try:
    with st.spinner("Fetching your team..."):
        entry, history = load_team(team_id)
        players_df, teams_df, events_df = build_reference_frames()
except FPLApiError as exc:
    st.error(str(exc))
    st.stop()

manager_name = f"{entry['player_first_name']} {entry['player_last_name']}"
team_name = entry["name"]

st.subheader(f"{team_name}")
st.caption(f"Managed by {manager_name} · Team ID {team_id}")

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Overall Points", f"{entry['summary_overall_points']:,}")
col2.metric("Overall Rank", f"{entry['summary_overall_rank']:,}")
col3.metric("Gameweek Points", entry["summary_event_points"])
col4.metric("Team Value", f"£{entry['last_deadline_value'] / 10:.1f}m")
col5.metric("Bank", f"£{entry['last_deadline_bank'] / 10:.1f}m")

tab_overview, tab_squad, tab_chips, tab_plan = st.tabs(
    ["📈 Trends", "🧑‍🤝‍🧑 Current Squad", "🃏 Chips & Transfers", "🧠 Plan Next Gameweek"]
)

# --------------------------------------------------------------------------
# Trends tab
# --------------------------------------------------------------------------
with tab_overview:
    current_history = pd.DataFrame(history.get("current", []))

    if current_history.empty:
        st.info("No gameweek history yet this season.")
    else:
        avg_by_event = events_df.set_index("id")["average_entry_score"].to_dict()
        current_history["average_score"] = current_history["event"].map(avg_by_event)

        st.markdown("**Points per gameweek vs. the league average**")
        points_long = current_history.melt(
            id_vars="event",
            value_vars=["points", "average_score"],
            var_name="series",
            value_name="score",
        )
        points_long["series"] = points_long["series"].map(
            {"points": "Your points", "average_score": "Average manager"}
        )
        points_chart = (
            alt.Chart(points_long)
            .mark_line(point=True)
            .encode(
                x=alt.X("event:O", title="Gameweek"),
                y=alt.Y("score:Q", title="Points"),
                color=alt.Color("series:N", title=""),
                tooltip=["event", "series", "score"],
            )
            .properties(height=300)
        )
        st.altair_chart(points_chart, use_container_width=True)

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("**Overall rank over time** (lower is better)")
            rank_chart = (
                alt.Chart(current_history)
                .mark_line(point=True, color="#e45756")
                .encode(
                    x=alt.X("event:O", title="Gameweek"),
                    y=alt.Y("overall_rank:Q", title="Overall Rank", scale=alt.Scale(reverse=True)),
                    tooltip=["event", "overall_rank"],
                )
                .properties(height=280)
            )
            st.altair_chart(rank_chart, use_container_width=True)

        with chart_col2:
            st.markdown("**Team value over time**")
            current_history["value_m"] = current_history["value"] / 10.0
            value_chart = (
                alt.Chart(current_history)
                .mark_line(point=True, color="#54a24b")
                .encode(
                    x=alt.X("event:O", title="Gameweek"),
                    y=alt.Y("value_m:Q", title="Team Value (£m)"),
                    tooltip=["event", "value_m"],
                )
                .properties(height=280)
            )
            st.altair_chart(value_chart, use_container_width=True)

        st.markdown("**Points left on the bench**")
        bench_chart = (
            alt.Chart(current_history)
            .mark_bar(color="#f2a900")
            .encode(
                x=alt.X("event:O", title="Gameweek"),
                y=alt.Y("points_on_bench:Q", title="Bench Points"),
                tooltip=["event", "points_on_bench"],
            )
            .properties(height=220)
        )
        st.altair_chart(bench_chart, use_container_width=True)
        st.caption(f"Total points wasted on the bench this season: **{current_history['points_on_bench'].sum()}**")

# --------------------------------------------------------------------------
# Squad tab
# --------------------------------------------------------------------------
with tab_squad:
    boot_events = get_bootstrap_data()["events"]
    latest_event = current_or_last_event(boot_events)
    finished_events = [e for e in boot_events if e.get("data_checked") or e.get("finished") or e["id"] == latest_event["id"]]
    event_ids = sorted({e["id"] for e in finished_events} | {latest_event["id"]})

    selected_gw = st.selectbox(
        "Gameweek",
        options=event_ids,
        index=event_ids.index(latest_event["id"]),
        format_func=lambda gw: f"Gameweek {gw}" + (" (current)" if gw == latest_event["id"] else ""),
    )

    try:
        picks_data = get_entry_picks(team_id, selected_gw)
    except FPLApiError as exc:
        st.error(str(exc))
        st.stop()

    picks_df = pd.DataFrame(picks_data["picks"]).rename(columns={"position": "pick_slot"})
    squad = picks_df.merge(players_df, left_on="element", right_on="id", how="left")
    squad = squad.sort_values("pick_slot")

    fixture_lookup = next_fixture_lookup(events_df, teams_df)
    squad["next_fixture"] = squad["team"].map(fixture_lookup).fillna("-")

    def role(row):
        if row["is_captain"]:
            return "C"
        if row["is_vice_captain"]:
            return "VC"
        return ""

    squad["role"] = squad.apply(role, axis=1)

    gw_meta = picks_data.get("entry_history", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("GW Points", gw_meta.get("points", "-"))
    m2.metric("Bench Points", gw_meta.get("points_on_bench", "-"))
    m3.metric("Transfers Made", gw_meta.get("event_transfers", "-"))
    m4.metric("Transfer Cost", f"-{gw_meta.get('event_transfers_cost', 0)}")
    if picks_data.get("active_chip"):
        st.info(f"Chip active this gameweek: **{picks_data['active_chip']}**")

    display_cols = {
        "position": "Pos",
        "web_name": "Player",
        "team_short": "Team",
        "role": "C/VC",
        "price": "Price (£m)",
        "event_points": "GW Pts",
        "total_points": "Total Pts",
        "form": "Form",
        "selected_by_percent": "Owned %",
        "next_fixture": "Next Fixture",
    }

    starting = squad[squad["multiplier"] > 0].copy()
    bench = squad[squad["multiplier"] == 0].copy()

    pos_order = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}
    for frame in (starting, bench):
        frame["_pos_sort"] = frame["position"].map(pos_order)
        frame.sort_values("_pos_sort", inplace=True)

    st.markdown("**Formation**")
    st.markdown(render_formation(starting, bench), unsafe_allow_html=True)

    st.markdown("**Starting XI**")
    st.dataframe(
        starting[list(display_cols.keys())].rename(columns=display_cols),
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("**Bench**")
    st.dataframe(
        bench[list(display_cols.keys())].rename(columns=display_cols),
        hide_index=True,
        use_container_width=True,
    )

# --------------------------------------------------------------------------
# Chips & Transfers tab
# --------------------------------------------------------------------------
with tab_chips:
    chips = history.get("chips", [])
    st.markdown("**Chips used this season**")
    if chips:
        chips_df = pd.DataFrame(chips)[["name", "event"]].rename(
            columns={"name": "Chip", "event": "Gameweek"}
        )
        st.dataframe(chips_df, hide_index=True, use_container_width=True)
    else:
        st.caption("No chips played yet.")

    st.markdown("**Transfer hits taken**")
    if not current_history.empty:
        hits = current_history[current_history["event_transfers_cost"] > 0][
            ["event", "event_transfers", "event_transfers_cost"]
        ].rename(
            columns={
                "event": "Gameweek",
                "event_transfers": "Transfers Made",
                "event_transfers_cost": "Points Cost",
            }
        )
        if hits.empty:
            st.caption("No points hits taken this season.")
        else:
            st.dataframe(hits, hide_index=True, use_container_width=True)
            st.caption(f"Total points given up to hits: **{hits['Points Cost'].sum()}**")

    try:
        transfers = get_entry_transfers(team_id)
    except FPLApiError:
        transfers = []

    if transfers:
        st.markdown("**Transfer log**")
        id_to_name = players_df.set_index("id")["web_name"].to_dict()
        tdf = pd.DataFrame(transfers)
        tdf["Player In"] = tdf["element_in"].map(id_to_name)
        tdf["Player Out"] = tdf["element_out"].map(id_to_name)
        tdf = tdf.rename(columns={"event": "Gameweek"})[
            ["Gameweek", "Player In", "Player Out"]
        ].sort_values("Gameweek", ascending=False)
        st.dataframe(tdf, hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------
# Plan Next Gameweek tab
# --------------------------------------------------------------------------
with tab_plan:
    st.caption(
        "Rules-based review of your last gameweek and transfer suggestions - no API key needed. "
        "A Ridge regression per position is fitted on free FPL stats (ICT index, expected goal "
        "involvement, defensive contribution, team strength) to project each player's points."
    )

    refresh_clicked = st.button("Refresh Analysis", type="primary", key="refresh_plan_btn")

    if refresh_clicked or "plan_projections" not in st.session_state:
        try:
            with st.spinner("Fitting model and gathering stats..."):
                fixture_diff = fixture_difficulty_by_team()
                projections = compute_player_projections(fixture_diff)

                plan_picks_data = get_entry_picks(team_id, latest_event["id"])
                plan_picks_df = pd.DataFrame(plan_picks_data["picks"]).rename(columns={"position": "pick_slot"})
                plan_squad = plan_picks_df.merge(players_df, left_on="element", right_on="id", how="left")
                plan_gw_meta = plan_picks_data.get("entry_history", {})

                top_manager_summary = get_top_manager_insights(latest_event["id"], players_df)

            st.session_state.plan_projections = projections
            st.session_state.plan_squad = plan_squad
            st.session_state.plan_gw_meta = plan_gw_meta
            st.session_state.plan_top_managers = top_manager_summary
        except FPLApiError as exc:
            st.error(str(exc))

    projections = st.session_state.get("plan_projections")
    if projections is None:
        st.info("Click **Refresh Analysis** to generate your gameweek plan.")
    else:
        plan_squad = st.session_state.plan_squad
        plan_gw_meta = st.session_state.plan_gw_meta
        top_manager_summary = st.session_state.plan_top_managers
        exclude_ids = set(plan_squad["id"].tolist())
        model, _ = get_fitted_model()

        # --- Gameweek review ---
        st.subheader("Gameweek Review")
        gw_points = plan_gw_meta.get("points")
        avg_score = events_df.set_index("id")["average_entry_score"].to_dict().get(latest_event["id"])
        if gw_points is not None and avg_score is not None:
            diff = gw_points - avg_score
            comp = "above" if diff >= 0 else "below"
            st.write(
                f"You scored **{gw_points} points** in Gameweek {latest_event['id']}, "
                f"{abs(diff):.0f} points {comp} the average manager ({avg_score})."
            )
        elif gw_points is not None:
            st.write(f"You scored **{gw_points} points** in Gameweek {latest_event['id']}.")

        if top_manager_summary and top_manager_summary.get("average_gw_points_of_top_managers") is not None:
            avg_top = top_manager_summary["average_gw_points_of_top_managers"]
            top_captains = top_manager_summary["most_captained_by_top_managers"][:3]
            captain_str = ", ".join(
                f"{name} ({count}/{top_manager_summary['sample_size']})" for name, count in top_captains
            ) or "no clear consensus"
            if gw_points is not None:
                gap = gw_points - avg_top
                gap_str = f"{abs(gap):.0f} points {'ahead of' if gap >= 0 else 'behind'}"
            else:
                gap_str = "on par with"
            st.write(
                f"The top {top_manager_summary['sample_size']} managers **in the entire game** (out of "
                f"12m+ entries) averaged **{avg_top} points** this gameweek - you were {gap_str} them. "
                f"Their most popular captain choice: **{captain_str}**."
            )
            if latest_event["id"] <= 3:
                st.caption(
                    "This early in the season, the very top of the global standings is dominated by "
                    "extreme one-off outliers (chip abuse, freak hauls) rather than sustainably skilled "
                    "managers - treat this comparison as colour, not a realistic bar."
                )
        else:
            st.caption("Top-manager comparison isn't available right now.")

        st.markdown("**Your squad vs. the model's expectation**")
        squad_check = plan_squad.merge(
            projections[["id", "predicted_ppg", "fixture_difficulty"]], on="id", how="left"
        )
        squad_check["residual"] = squad_check["event_points"] - squad_check["predicted_ppg"]
        display_check = (
            squad_check[squad_check["multiplier"] > 0][
                ["web_name", "team_short", "position", "event_points", "predicted_ppg", "fixture_difficulty", "residual"]
            ]
            .sort_values("residual")
            .round(1)
        )
        st.dataframe(
            display_check.rename(columns={
                "web_name": "Player", "team_short": "Team", "position": "Pos",
                "event_points": "Actual GW Pts", "predicted_ppg": "Model Expected Pts/GW",
                "fixture_difficulty": "Upcoming Fixture Diff.", "residual": "Over/Under-performance",
            }),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "A negative value means the player scored below what their underlying stats (ICT, expected "
            "goal involvement, defensive contribution) suggest - worth watching as a transfer-out "
            "candidate if the pattern repeats over more gameweeks."
        )

        # --- Transfer targets ---
        st.divider()
        st.subheader("🎯 10 Players to Target")
        targets = top_targets_across_positions(projections, exclude_ids, n=10).copy()
        targets["reason"] = targets.apply(model.explain, axis=1)
        targets = targets.round({"price": 1, "predicted_ppg": 1, "fixture_difficulty": 1, "projected_pts": 1})
        st.dataframe(
            targets[[
                "web_name", "team_short", "position", "price", "predicted_ppg",
                "fixture_difficulty", "projected_pts", "reason",
            ]].rename(columns={
                "web_name": "Player", "team_short": "Team", "position": "Pos", "price": "Price (£m)",
                "predicted_ppg": "Model Pts/GW", "fixture_difficulty": "Fixture Diff. (next 5)",
                "projected_pts": "Fixture-Adjusted Pts", "reason": "Why",
            }),
            hide_index=True,
            use_container_width=True,
        )

        # --- Find a replacement ---
        st.divider()
        st.subheader("🔄 Find a Replacement")
        squad_options = plan_squad.sort_values("pick_slot")["web_name"].tolist()
        selected_out = st.selectbox("Player to replace", squad_options, key="replace_player_select")

        out_row = plan_squad[plan_squad["web_name"] == selected_out].iloc[0]
        out_proj = projections[projections["id"] == out_row["id"]]
        budget = out_row["price"] + entry["last_deadline_bank"] / 10
        if not out_proj.empty:
            st.caption(
                f"{selected_out}: model expects **{out_proj['predicted_ppg'].iloc[0]:.1f} pts/GW** "
                f"(actual last GW: {out_row['event_points']}). Budget for a replacement: **£{budget:.1f}m**."
            )

        replacements = build_candidate_pool(
            projections, exclude_ids=exclude_ids, position=out_row["position"], max_price=budget, top_n=10
        ).copy()
        if replacements.empty:
            st.warning("No affordable replacement candidates found in that position within your budget.")
        else:
            replacements["reason"] = replacements.apply(model.explain, axis=1)
            replacements = replacements.round({"price": 1, "predicted_ppg": 1, "fixture_difficulty": 1, "projected_pts": 1})
            st.dataframe(
                replacements[[
                    "web_name", "team_short", "position", "price", "predicted_ppg",
                    "fixture_difficulty", "projected_pts", "reason",
                ]].rename(columns={
                    "web_name": "Player", "team_short": "Team", "position": "Pos", "price": "Price (£m)",
                    "predicted_ppg": "Model Pts/GW", "fixture_difficulty": "Fixture Diff. (next 5)",
                    "projected_pts": "Fixture-Adjusted Pts", "reason": "Why",
                }),
                hide_index=True,
                use_container_width=True,
            )

        # --- Transfer vs Hold verdict ---
        st.divider()
        st.subheader("⚖️ Transfer vs. Hold")
        starting = plan_squad[plan_squad["multiplier"] > 0].merge(
            projections[["id", "projected_pts"]], on="id", how="left"
        )
        weakest = starting.sort_values("projected_pts").iloc[0]
        best_available = (
            projections[(~projections["id"].isin(exclude_ids)) & (projections["status"] != "u")]
            .sort_values("projected_pts", ascending=False)
            .iloc[0]
        )
        gap = best_available["projected_pts"] - weakest["projected_pts"]

        pros = [
            f"{best_available['web_name']} is projected for {best_available['projected_pts']:.1f} pts next GW "
            f"vs your weakest starter {weakest['web_name']}'s {weakest['projected_pts']:.1f} - "
            f"a gap of {gap:.1f} pts.",
        ]
        cons = [
            "A transfer costs 4 points if you don't have a free transfer banked.",
            f"£{entry['last_deadline_bank'] / 10:.1f}m banked plus {weakest['web_name']}'s sale price "
            "may not stretch to every upgrade shown above.",
        ]

        if gap >= 2.5:
            recommendation = "Consider making a transfer"
            st.success(
                f"**{recommendation}** - the projected points gap ({gap:.1f} pts/GW) is large enough to "
                "likely be worth using a free transfer."
            )
        elif gap >= 1.0:
            recommendation = "Marginal - only transfer if you have a free transfer banked"
            st.info(f"**{recommendation}** - the projected gap ({gap:.1f} pts/GW) is modest.")
        else:
            recommendation = "Hold your transfers"
            st.info(
                f"**{recommendation}** - no available player is projected to meaningfully outscore "
                f"{weakest['web_name']} this week."
            )

        pros_col, cons_col = st.columns(2)
        with pros_col:
            st.markdown("**Pros of transferring**")
            for pro in pros:
                st.markdown(f"- {pro}")
        with cons_col:
            st.markdown("**Cons of transferring**")
            for con in cons:
                st.markdown(f"- {con}")
