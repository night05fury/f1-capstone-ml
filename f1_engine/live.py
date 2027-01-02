"""Live F1 weekend schedule, OpenF1 practice pace, and race-reaction engine.

Pure Python stdlib + pandas/numpy + ``f1_engine`` (zero Streamlit imports,
zero extra third-party HTTP dependencies). All network calls degrade
gracefully to ``None`` or empty structures when offline or rate-limited.
"""

from __future__ import annotations

import json
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from datetime import date, datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from f1_engine.config import MODEL_FEATURES
from f1_engine.data import F1DataBundle
from f1_engine.features import (
    DEFAULT_DRIVER_CHAMPIONSHIP_POS,
    DEFAULT_DRIVER_FORM,
    QUAL_GAP_MAX,
    QUAL_GAP_MIN,
    PreRaceFeatureStore,
    build_inference_features,
)
from f1_engine.simulation import (
    clip_probability_pct,
    expected_position,
    official_points_for_position,
    strategy_adjustment_vectorized,
)

# =========================================
# API ENDPOINTS & CONSTANTS
# =========================================

JOLPICA_BASE_URL: str = "https://api.jolpi.ca/ergast/f1"
OPENF1_BASE_URL: str = "https://api.openf1.org/v1"
HTTP_USER_AGENT: str = "f1-capstone-ml/1.0"

MIN_VALID_LAP_S: float = 40.0
MAX_VALID_LAP_S: float = 200.0
DEFAULT_TEAM_COLOUR: str = "#888888"

PRACTICE_PACE_COLUMNS: list[str] = [
    "driver_number",
    "driver_name",
    "code",
    "team_name",
    "team_colour",
    "best_lap_s",
    "median_lap_s",
    "lap_count",
    "gap_to_fastest_pct",
    "long_run_gap_pct",
    "blended_gap_pct",
    "practice_rank",
]

PREDICTION_COLUMNS: list[str] = [
    "Projected_Pos",
    "Driver",
    "Code",
    "Team",
    "Team_Colour",
    "Practice_Rank",
    "Best_Lap_s",
    "Gap_Pct",
    "Blended_Gap_Pct",
    "Podium_Chance_Pct",
    "Win_Chance_Pct",
    "Predicted_Finish",
    "Expected_Points",
    "Key_Factor",
]

REACTION_SUMMARY_COLUMNS: list[str] = [
    "Driver",
    "Code",
    "Team",
    "Latest_Podium_Pct",
    "Baseline_Podium_Pct",
    "Total_Shift_Pct",
    "Last_Step_Shift_Pct",
    "Projected_Pos",
    "Pos_Shift",
    "Reaction",
]

REACTION_HISTORY_COLUMNS: list[str] = [
    "Stage",
    "Stage_Order",
    "Driver",
    "Code",
    "Team",
    "Podium_Chance_Pct",
    "Predicted_Finish",
    "Projected_Pos",
]

# Authentic team colors for offline/fallback grids
_FALLBACK_TEAM_COLOURS: dict[str, str] = {
    "red bull": "#3671C6",
    "ferrari": "#E8002D",
    "mercedes": "#27F4D2",
    "mclaren": "#FF8000",
    "aston martin": "#229971",
    "alpine": "#0093CC",
    "williams": "#64C4FF",
    "rb f1 team": "#6692FF",
    "racing bulls": "#6692FF",
    "haas": "#B6BABD",
    "sauber": "#52E252",
    "kick sauber": "#52E252",
    "audi": "#C0C0C0",
    "cadillac": "#D4AF37",
}

# Constructor aliases mapping live API names -> Ergast historical names
_CONSTRUCTOR_ALIASES: dict[str, str] = {
    "red bull racing": "red bull",
    "oracle red bull racing": "red bull",
    "scuderia ferrari": "ferrari",
    "mercedes-amg petronas": "mercedes",
    "mclaren f1 team": "mclaren",
    "aston martin aramco": "aston martin",
    "alpine": "alpine f1 team",
    "bwt alpine": "alpine f1 team",
    "haas": "haas f1 team",
    "moneygram haas f1 team": "haas f1 team",
    "williams racing": "williams",
    "racing bulls": "rb f1 team",
    "visa cash app rb": "rb f1 team",
    "rb": "rb f1 team",
    "kick sauber": "sauber",
    "stake f1 team kick sauber": "sauber",
    "audi": "sauber",
}

# Plain-English fan-friendly scenario presets
SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "Standard Dry": {
        "weather": "Dry",
        "tyre": "Balanced",
        "pit": 5,
        "form": 50,
        "risk": 15,
        "aggro": 50,
        "pressure": 50,
        "description": "Clean dry race with balanced tyre management and normal strategy.",
    },
    "Wet Chaos": {
        "weather": "Wet",
        "tyre": "Conservative",
        "pit": 6,
        "form": 55,
        "risk": 25,
        "aggro": 40,
        "pressure": 60,
        "description": "Rain-hit race where midfield runners gain upset potential and mistakes spike.",
    },
    "Aggressive Push": {
        "weather": "Dry",
        "tyre": "Aggressive",
        "pit": 8,
        "form": 65,
        "risk": 20,
        "aggro": 80,
        "pressure": 45,
        "description": "Undercut-heavy flat-out pace with sharp pit stops and bold overtakes.",
    },
    "Tyre Whisperer": {
        "weather": "Dry",
        "tyre": "Conservative",
        "pit": 6,
        "form": 60,
        "risk": 10,
        "aggro": 35,
        "pressure": 40,
        "description": "One-stop endurance strategy protecting tyres and avoiding mechanical stress.",
    },
    "Reliability Gamble": {
        "weather": "Mixed",
        "tyre": "Aggressive",
        "pit": 5,
        "form": 50,
        "risk": 45,
        "aggro": 75,
        "pressure": 70,
        "description": "Changeable skies and high mechanical strain — high reward, high DNF danger.",
    },
}


# =========================================
# GRACEFUL HTTP HELPER
# =========================================


def _fetch_json(url: str, timeout: float = 8.0) -> Any | None:
    """Fetch JSON from ``url`` with a clean User-Agent, returning ``None`` on any error."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": HTTP_USER_AGENT,
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        OSError,
        json.JSONDecodeError,
        ValueError,
    ):
        return None


# =========================================
# NAME NORMALIZATION & MATCHING HELPERS
# =========================================


def _normalize_text(value: str) -> str:
    """Return ASCII-folded, lowercased, whitespace-normalized string."""
    folded = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    return " ".join(folded.lower().strip().split())


def _format_driver_name(full_name: str | None, first_name: str | None, last_name: str | None, number: int) -> str:
    """Format an OpenF1 driver name into clean Title Case."""
    if first_name and last_name:
        return f"{str(first_name).strip()} {str(last_name).strip()}".title()
    if full_name and str(full_name).strip():
        return str(full_name).strip().title()
    return f"Driver #{number}"


def _format_team_colour(raw_colour: Any, team_name: str = "") -> str:
    """Normalize a hex team colour to ``#RRGGBB``."""
    if raw_colour is not None:
        text = str(raw_colour).strip().lstrip("#")
        if len(text) == 6 and all(ch in "0123456789abcdefABCDEF" for ch in text):
            return f"#{text.upper()}"

    norm_team = _normalize_text(team_name)
    for key, hex_code in _FALLBACK_TEAM_COLOURS.items():
        if key in norm_team:
            return hex_code
    return DEFAULT_TEAM_COLOUR


def _match_driver_id(driver_name: str, bundle: F1DataBundle) -> int:
    """Match a live driver name to ``bundle.driver_name_to_id`` (``-1`` if rookie/unknown)."""
    norm_target = _normalize_text(driver_name)
    if not norm_target:
        return -1

    norm_map = {_normalize_text(name): did for name, did in bundle.driver_name_to_id.items()}
    if norm_target in norm_map:
        return norm_map[norm_target]

    # Surname fallback (unique surname match preferred; otherwise first match)
    tokens = norm_target.split()
    if tokens:
        surname = tokens[-1]
        if len(surname) >= 3:
            surname_matches = [
                did for norm_name, did in norm_map.items() if norm_name.split()[-1] == surname
            ]
            if len(surname_matches) == 1:
                return surname_matches[0]
            if len(surname_matches) > 1 and len(tokens) > 1:
                first_initial = tokens[0][0]
                for norm_name, did in norm_map.items():
                    if norm_name.split()[-1] == surname and norm_name.startswith(first_initial):
                        return did

    # Substring fallback
    for norm_name, did in norm_map.items():
        if norm_target in norm_name or norm_name in norm_target:
            return did
    return -1


def _match_constructor_id(team_name: str, bundle: F1DataBundle) -> int:
    """Match a live team name to ``bundle.constructor_name_to_id`` (``-1`` if new/unknown)."""
    norm_target = _normalize_text(team_name)
    if not norm_target:
        return -1

    norm_map = {_normalize_text(name): cid for name, cid in bundle.constructor_name_to_id.items()}
    if norm_target in norm_map:
        return norm_map[norm_target]

    # Explicit alias map
    alias = _CONSTRUCTOR_ALIASES.get(norm_target)
    if alias and alias in norm_map:
        return norm_map[alias]

    # Substring match (prefer longer/more specific match)
    candidates = [
        (len(norm_name), cid)
        for norm_name, cid in norm_map.items()
        if norm_name in norm_target or norm_target in norm_name
    ]
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]
    return -1


def _match_circuit_id(circuit_name: str, bundle: F1DataBundle) -> int:
    """Match a live circuit/location name to ``bundle.circuit_name_to_id`` (``-1`` if unknown)."""
    norm_target = _normalize_text(circuit_name)
    if not norm_target:
        return -1

    norm_map = {_normalize_text(name): cid for name, cid in bundle.circuit_name_to_id.items()}
    if norm_target in norm_map:
        return norm_map[norm_target]

    # Substring match against circuit names
    for norm_name, cid in norm_map.items():
        if norm_target in norm_name or norm_name in norm_target:
            return cid

    # Match against circuits.csv location / country / circuitRef
    circuits_df = bundle.circuits
    if not circuits_df.empty:
        for col in ("location", "circuitRef", "country"):
            if col not in circuits_df.columns:
                continue
            for _, row in circuits_df.iterrows():
                val = _normalize_text(str(row[col]))
                if val and (val == norm_target or val in norm_target or norm_target in val):
                    return int(row["circuitId"])
    return -1


def _lookup_live_standing(
    name: str,
    standings: dict[str, int] | None,
    is_constructor: bool = False,
) -> int | None:
    """Resolve a live championship position from a lowercased name -> pos mapping."""
    if not standings:
        return None
    norm_target = _normalize_text(name)
    if not norm_target:
        return None

    norm_standings = {_normalize_text(k): int(v) for k, v in standings.items()}
    if norm_target in norm_standings:
        return norm_standings[norm_target]

    if is_constructor:
        alias = _CONSTRUCTOR_ALIASES.get(norm_target)
        if alias and alias in norm_standings:
            return norm_standings[alias]
        for k, pos in norm_standings.items():
            if k in norm_target or norm_target in k:
                return pos
    else:
        tokens = norm_target.split()
        if tokens and len(tokens[-1]) >= 3:
            surname = tokens[-1]
            matches = [pos for k, pos in norm_standings.items() if k.split()[-1] == surname]
            if len(matches) == 1:
                return matches[0]
    return None


# =========================================
# JOLPICA-F1 SCHEDULE & STANDINGS
# =========================================


def fetch_season_calendar(
    year: int | None = None,
    timeout: float = 8.0,
) -> tuple[int, list[dict[str, Any]]]:
    """Fetch the F1 race calendar from Jolpica-F1 with automatic off-season fallback.

    Defaults ``year`` to the current UTC year. If no races are published for
    ``year`` (e.g., January off-season), automatically tries ``year - 1`` and
    ``year - 2``.
    """
    today_utc: date = datetime.now(timezone.utc).date()
    target_year = int(year) if year is not None else today_utc.year

    for candidate_year in (target_year, target_year - 1, target_year - 2):
        url = f"{JOLPICA_BASE_URL}/{candidate_year}.json"
        payload = _fetch_json(url, timeout=timeout)
        if not isinstance(payload, dict):
            continue

        raw_races = (
            payload.get("MRData", {})
            .get("RaceTable", {})
            .get("Races", [])
        )
        if not raw_races:
            continue

        races: list[dict[str, Any]] = []
        for item in raw_races:
            circuit = item.get("Circuit", {}) or {}
            location = circuit.get("Location", {}) or {}
            date_str = str(item.get("date", "")).strip()
            is_upcoming = False
            if date_str:
                try:
                    race_date = date.fromisoformat(date_str[:10])
                    is_upcoming = race_date >= today_utc
                except ValueError:
                    is_upcoming = False

            races.append(
                {
                    "season": int(item.get("season", candidate_year)),
                    "round": int(item.get("round", len(races) + 1)),
                    "race_name": str(item.get("raceName", "")),
                    "circuit_name": str(circuit.get("circuitName", "")),
                    "circuit_id": str(circuit.get("circuitId", "")),
                    "locality": str(location.get("locality", "")),
                    "country": str(location.get("country", "")),
                    "date": date_str,
                    "is_upcoming": is_upcoming,
                }
            )

        races.sort(key=lambda r: r["round"])
        return candidate_year, races

    return target_year, []


def get_next_or_latest_race(races: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the first upcoming race, or the final race of the season if off-season."""
    if not races:
        return None
    for race in races:
        if race.get("is_upcoming"):
            return race
    return races[-1]


def fetch_live_standings(
    year: int | None = None,
    timeout: float = 8.0,
) -> tuple[dict[str, int], dict[str, int]]:
    """Fetch driver and constructor championship standings from Jolpica-F1.

    Returns ``(driver_name_to_pos, constructor_name_to_pos)`` with lowercased
    names mapped to integer championship positions. Falls back to ``year - 1``
    and ``year - 2`` when the current season has no standings yet.
    """
    target_year = int(year) if year is not None else datetime.now(timezone.utc).year

    driver_standings: dict[str, int] = {}
    constructor_standings: dict[str, int] = {}

    for candidate_year in (target_year, target_year - 1, target_year - 2):
        d_payload = _fetch_json(
            f"{JOLPICA_BASE_URL}/{candidate_year}/driverStandings.json",
            timeout=timeout,
        )
        c_payload = _fetch_json(
            f"{JOLPICA_BASE_URL}/{candidate_year}/constructorStandings.json",
            timeout=timeout,
        )

        d_lists = (
            d_payload.get("MRData", {})
            .get("StandingsTable", {})
            .get("StandingsLists", [])
            if isinstance(d_payload, dict)
            else []
        )
        c_lists = (
            c_payload.get("MRData", {})
            .get("StandingsTable", {})
            .get("StandingsLists", [])
            if isinstance(c_payload, dict)
            else []
        )

        if d_lists:
            for entry in d_lists[0].get("DriverStandings", []):
                drv = entry.get("Driver", {}) or {}
                full_name = f"{drv.get('givenName', '')} {drv.get('familyName', '')}".strip().lower()
                try:
                    pos = int(entry.get("position", 0))
                except (TypeError, ValueError):
                    pos = 0
                if full_name and pos > 0:
                    driver_standings[full_name] = pos

        if c_lists:
            for entry in c_lists[0].get("ConstructorStandings", []):
                ctor = entry.get("Constructor", {}) or {}
                ctor_name = str(ctor.get("name", "")).strip().lower()
                try:
                    pos = int(entry.get("position", 0))
                except (TypeError, ValueError):
                    pos = 0
                if ctor_name and pos > 0:
                    constructor_standings[ctor_name] = pos

        if driver_standings or constructor_standings:
            return driver_standings, constructor_standings

    return driver_standings, constructor_standings


# =========================================
# OPENF1 PRACTICE & WEEKEND SESSIONS
# =========================================


def fetch_openf1_meetings(
    year: int | None = None,
    timeout: float = 8.0,
) -> tuple[int, list[dict[str, Any]]]:
    """Fetch Grand Prix meetings from OpenF1, filtering out Pre-Season Testing.

    Automatically falls back from ``year`` to ``year - 1`` and ``year - 2`` if
    no meetings are returned (or, when ``year`` is ``None``, if no meeting in
    the current year has started yet so real practice telemetry is available).
    Returns ``(resolved_year, meetings)`` with started/completed meetings
    sorted newest-first (so ``meetings[0]`` is the latest GP with telemetry),
    followed by upcoming meetings chronologically.
    """
    now_utc = datetime.now(timezone.utc)
    auto_year = year is None
    target_year = int(year) if year is not None else now_utc.year

    for candidate_year in (target_year, target_year - 1, target_year - 2):
        url = f"{OPENF1_BASE_URL}/meetings?year={candidate_year}"
        payload = _fetch_json(url, timeout=timeout)
        if not isinstance(payload, list) or not payload:
            continue

        gp_meetings: list[dict[str, Any]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            name = str(item.get("meeting_name", "")).strip()
            if "testing" in name.lower() or "pre-season" in name.lower():
                continue
            if item.get("is_cancelled") is True:
                continue

            date_start_str = str(item.get("date_start", ""))
            is_upcoming = False
            if date_start_str:
                try:
                    dt = datetime.fromisoformat(date_start_str.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    is_upcoming = dt > now_utc
                except ValueError:
                    is_upcoming = False

            gp_meetings.append(
                {
                    "meeting_key": int(item["meeting_key"]),
                    "meeting_name": name,
                    "meeting_official_name": str(item.get("meeting_official_name", name)),
                    "circuit_short_name": str(item.get("circuit_short_name", "")),
                    "country_name": str(item.get("country_name", "")),
                    "location": str(item.get("location", "")),
                    "date_start": date_start_str,
                    "date_end": str(item.get("date_end", "")),
                    "year": int(item.get("year", candidate_year)),
                    "is_upcoming": is_upcoming,
                }
            )

        if not gp_meetings:
            continue

        # In auto-year mode, skip a future-only calendar (e.g. Jan off-season)
        if auto_year and all(m["is_upcoming"] for m in gp_meetings):
            continue

        # Assign chronological round numbers
        gp_meetings.sort(key=lambda m: m["date_start"])
        for idx, m in enumerate(gp_meetings, start=1):
            m["round"] = idx

        # Started/completed meetings newest-first, then upcoming meetings chronologically
        started = [m for m in gp_meetings if not m["is_upcoming"]]
        upcoming = [m for m in gp_meetings if m["is_upcoming"]]
        started.reverse()
        return candidate_year, started + upcoming

    return target_year, []


def fetch_meeting_sessions(
    meeting_key: int | str = "latest",
    timeout: float = 8.0,
) -> list[dict[str, Any]]:
    """Fetch sessions for an OpenF1 meeting sorted chronologically by ``date_start``."""
    encoded_key = urllib.parse.quote(str(meeting_key), safe="")
    url = f"{OPENF1_BASE_URL}/sessions?meeting_key={encoded_key}"
    payload = _fetch_json(url, timeout=timeout)
    if not isinstance(payload, list) or not payload:
        return []

    sessions: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict) or item.get("is_cancelled") is True:
            continue
        if "session_key" not in item:
            continue
        sessions.append(
            {
                "session_key": int(item["session_key"]),
                "session_name": str(item.get("session_name", "")),
                "session_type": str(item.get("session_type", "")),
                "date_start": str(item.get("date_start", "")),
                "meeting_key": int(item.get("meeting_key", 0)),
                "circuit_short_name": str(item.get("circuit_short_name", "")),
                "country_name": str(item.get("country_name", "")),
                "location": str(item.get("location", "")),
                "year": int(item.get("year", 0)),
            }
        )

    sessions.sort(key=lambda s: s["date_start"])
    return sessions


def fetch_session_practice_pace(
    session_key: int,
    timeout: float = 8.0,
) -> pd.DataFrame:
    """Fetch per-driver lap pace metrics for an OpenF1 session.

    Filters timed laps (``40.0 < lap_duration < 200.0`` and ``not is_pit_out_lap``)
    and computes best lap, median lap, lap count, single-lap gap, long-run gap,
    blended pace gap (65% single-lap + 35% long-run), and practice rank.
    Returns an empty DataFrame with :data:`PRACTICE_PACE_COLUMNS` if no valid
    laps exist yet.
    """
    drivers_payload = _fetch_json(
        f"{OPENF1_BASE_URL}/drivers?session_key={int(session_key)}",
        timeout=timeout,
    )
    laps_payload = _fetch_json(
        f"{OPENF1_BASE_URL}/laps?session_key={int(session_key)}",
        timeout=timeout,
    )

    if not isinstance(laps_payload, list) or not laps_payload:
        return pd.DataFrame(columns=PRACTICE_PACE_COLUMNS)

    driver_meta: dict[int, dict[str, Any]] = {}
    if isinstance(drivers_payload, list):
        for drv in drivers_payload:
            if not isinstance(drv, dict) or drv.get("driver_number") is None:
                continue
            num = int(drv["driver_number"])
            driver_meta[num] = drv

    valid_laps: dict[int, list[float]] = {}
    for lap in laps_payload:
        if not isinstance(lap, dict):
            continue
        if lap.get("is_pit_out_lap") is True:
            continue
        num = lap.get("driver_number")
        dur = lap.get("lap_duration")
        if num is None or dur is None:
            continue
        try:
            dur_val = float(dur)
            num_int = int(num)
        except (TypeError, ValueError):
            continue
        if np.isfinite(dur_val) and MIN_VALID_LAP_S < dur_val < MAX_VALID_LAP_S:
            valid_laps.setdefault(num_int, []).append(dur_val)

    if not valid_laps:
        return pd.DataFrame(columns=PRACTICE_PACE_COLUMNS)

    rows: list[dict[str, Any]] = []
    for num, lap_list in valid_laps.items():
        arr = np.asarray(lap_list, dtype=float)
        meta = driver_meta.get(num, {})
        team_name = str(meta.get("team_name") or "Unknown Team").strip()
        driver_name = _format_driver_name(
            meta.get("full_name"),
            meta.get("first_name"),
            meta.get("last_name"),
            num,
        )
        raw_code = str(meta.get("name_acronym") or "").strip().upper()
        if not raw_code:
            surname = driver_name.split()[-1]
            raw_code = surname[:3].upper()

        rows.append(
            {
                "driver_number": num,
                "driver_name": driver_name,
                "code": raw_code,
                "team_name": team_name,
                "team_colour": _format_team_colour(meta.get("team_colour"), team_name),
                "best_lap_s": float(np.min(arr)),
                "median_lap_s": float(np.median(arr)),
                "lap_count": int(len(arr)),
            }
        )

    df = pd.DataFrame(rows)
    min_best = float(df["best_lap_s"].min())
    min_median = float(df["median_lap_s"].min())

    df["gap_to_fastest_pct"] = (
        ((df["best_lap_s"] - min_best) / min_best) * 100.0
    ).clip(QUAL_GAP_MIN, QUAL_GAP_MAX)
    df["long_run_gap_pct"] = (
        ((df["median_lap_s"] - min_median) / min_median) * 100.0
    ).clip(QUAL_GAP_MIN, QUAL_GAP_MAX)
    df["blended_gap_pct"] = (
        0.65 * df["gap_to_fastest_pct"] + 0.35 * df["long_run_gap_pct"]
    ).clip(QUAL_GAP_MIN, QUAL_GAP_MAX)

    df = df.sort_values(["best_lap_s", "median_lap_s"], ascending=[True, True]).reset_index(
        drop=True
    )
    df["practice_rank"] = np.arange(1, len(df) + 1, dtype=int)

    for col in ("best_lap_s", "median_lap_s", "gap_to_fastest_pct", "long_run_gap_pct", "blended_gap_pct"):
        df[col] = df[col].round(3)

    return df[PRACTICE_PACE_COLUMNS]


# =========================================
# OFFLINE / PRE-FP FALLBACK GRID
# =========================================


def build_fallback_weekend_grid(
    bundle: F1DataBundle,
    feature_store: PreRaceFeatureStore,
    circuit_name: str,
) -> pd.DataFrame:
    """Build a realistic 20-driver pre-weekend baseline grid from the latest dataset season.

    Used when offline or before FP1 laps are recorded so the user can always
    explore predictions and custom practice pace adjustments.
    """
    if bundle.results.empty or bundle.races.empty:
        return pd.DataFrame(columns=PRACTICE_PACE_COLUMNS)

    merged = bundle.results[["raceId", "driverId", "constructorId"]].merge(
        bundle.races[["raceId", "year", "round"]],
        on="raceId",
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame(columns=PRACTICE_PACE_COLUMNS)

    latest_year = int(merged["year"].max())
    latest_season = merged[merged["year"] == latest_year].sort_values(
        ["round", "raceId"], ascending=[True, True]
    )

    # Take the 20 most recently active drivers and their latest constructor
    latest_entries = (
        latest_season.groupby("driverId", as_index=False)
        .last()
        .sort_values(["round", "raceId"], ascending=[False, False])
        .head(20)
    )

    # Lookup driver codes & numbers from bundle.drivers
    driver_codes: dict[int, str] = {}
    driver_numbers: dict[int, int] = {}
    if not bundle.drivers.empty:
        for _, row in bundle.drivers.iterrows():
            did = int(row["driverId"])
            code = str(row.get("code", "")).strip()
            if code and code != "\\N":
                driver_codes[did] = code.upper()
            num_raw = pd.to_numeric(row.get("number", np.nan), errors="coerce")
            if pd.notna(num_raw):
                driver_numbers[did] = int(num_raw)

    circuit_id = _match_circuit_id(circuit_name, bundle)
    rows: list[dict[str, Any]] = []
    for idx, entry in enumerate(latest_entries.itertuples(index=False), start=1):
        did = int(entry.driverId)
        cid = int(entry.constructorId)
        driver_name = bundle.driver_id_to_name.get(did, f"Driver {did}")
        team_name = bundle.constructor_id_to_name.get(cid, f"Team {cid}")
        d_stats = feature_store.driver_stats.get(did, {})

        champ_pos = float(d_stats.get("driver_championship_pos", DEFAULT_DRIVER_CHAMPIONSHIP_POS))
        rolling_form = float(d_stats.get("driver_rolling_form", DEFAULT_DRIVER_FORM))
        circ_rate = float(feature_store.driver_circuit_podium_rate.get((did, circuit_id), 0.10))

        code = driver_codes.get(did, driver_name.split()[-1][:3].upper())
        driver_number = driver_numbers.get(did, idx)

        rows.append(
            {
                "driver_number": driver_number,
                "driver_name": driver_name,
                "code": code,
                "team_name": team_name,
                "team_colour": _format_team_colour(None, team_name),
                "_champ_pos": champ_pos,
                "_rolling_form": rolling_form,
                "_circ_rate": circ_rate,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(
        ["_champ_pos", "_rolling_form", "_circ_rate"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    ranks = np.arange(1, len(df) + 1, dtype=int)
    gaps = np.array(
        [
            float(
                feature_store.grid_median_qual_gap.get(
                    int(r), np.clip((r - 1) * 0.14, QUAL_GAP_MIN, QUAL_GAP_MAX)
                )
            )
            for r in ranks
        ],
        dtype=float,
    )
    # Ensure pole slot is 0.0% gap and gaps are non-decreasing
    gaps = np.maximum.accumulate(np.clip(gaps - gaps[0], QUAL_GAP_MIN, QUAL_GAP_MAX))
    base_lap_s = 90.0

    df["practice_rank"] = ranks
    df["gap_to_fastest_pct"] = np.round(gaps, 3)
    df["long_run_gap_pct"] = np.round(gaps, 3)
    df["blended_gap_pct"] = np.round(gaps, 3)
    df["best_lap_s"] = np.round(base_lap_s * (1.0 + gaps / 100.0), 3)
    df["median_lap_s"] = np.round((base_lap_s + 1.2) * (1.0 + gaps / 100.0), 3)
    df["lap_count"] = 0

    return df[PRACTICE_PACE_COLUMNS]


# =========================================
# PRACTICE-TO-RACE PREDICTION ENGINE
# =========================================


def _build_key_factor(
    practice_rank: int,
    blended_gap_pct: float,
    features: dict[str, float],
    weather: str,
) -> str:
    """Return a concise, plain-English explanation of the driver's main signal."""
    if practice_rank == 1:
        return f"P1 pace (+{blended_gap_pct:.2f}% gap)"
    if practice_rank <= 3 and blended_gap_pct <= 0.35:
        return f"Front-row pace (+{blended_gap_pct:.2f}% gap)"
    if weather in ("Wet", "Mixed") and practice_rank >= 10:
        return "Wet-weather midfield upside"
    if features["driver_circuit_podium_rate"] >= 0.40:
        return "Strong track history"
    if practice_rank <= 5 and features["constructor_rolling_points"] >= 10.0:
        return "Fast team + top-5 pace"
    if features["driver_rolling_form"] >= 75.0:
        return "Hot recent race form"
    if features["constructor_reliability_risk"] >= 25.0:
        return "High team DNF risk"
    if practice_rank <= 10:
        return f"Top-10 pace (+{blended_gap_pct:.2f}% gap)"
    if blended_gap_pct >= 1.8:
        return f"Pace deficit (+{blended_gap_pct:.2f}% gap)"
    return f"Midfield pack (+{blended_gap_pct:.2f}% gap)"


def predict_weekend_grid(
    model: Any | None,
    position_model: Any | None,
    feature_cols: Sequence[str],
    feature_store: PreRaceFeatureStore,
    bundle: F1DataBundle,
    circuit_name: str,
    session_pace_df: pd.DataFrame,
    weather: str = "Dry",
    tyre: str = "Balanced",
    live_driver_standings: dict[str, int] | None = None,
    live_constructor_standings: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Predict race podium odds, win odds, and projected finishing order from practice pace.

    Maps live drivers, teams, and circuit into the historical feature store,
    substitutes ``grid = practice_rank`` and ``qualifying_gap_pct = blended_gap_pct``
    (plus optional live championship standings), and evaluates the calibrated ML
    models with weather/tyre strategy adjustments.
    """
    if session_pace_df is None or session_pace_df.empty:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)

    pace_df = session_pace_df.reset_index(drop=True).copy()
    circuit_id = _match_circuit_id(circuit_name, bundle)
    cols = list(feature_cols) if feature_cols else list(MODEL_FEATURES)

    feature_rows: list[dict[str, float]] = []
    meta_rows: list[dict[str, Any]] = []

    for idx, row in pace_df.iterrows():
        driver_name = str(row.get("driver_name", f"Driver {idx + 1}"))
        code = str(row.get("code", driver_name.split()[-1][:3].upper()))
        team_name = str(row.get("team_name", "Unknown Team"))
        team_colour = _format_team_colour(row.get("team_colour"), team_name)

        practice_rank = int(
            np.clip(int(pd.to_numeric(row.get("practice_rank", idx + 1), errors="coerce") or (idx + 1)), 1, 20)
        )
        best_lap_s = float(pd.to_numeric(row.get("best_lap_s", np.nan), errors="coerce"))
        gap_pct = float(pd.to_numeric(row.get("gap_to_fastest_pct", 0.0), errors="coerce") or 0.0)
        blended_raw = pd.to_numeric(row.get("blended_gap_pct", np.nan), errors="coerce")
        blended_gap_pct = float(
            np.clip(gap_pct if pd.isna(blended_raw) else float(blended_raw), QUAL_GAP_MIN, QUAL_GAP_MAX)
        )

        driver_id = _match_driver_id(driver_name, bundle)
        constructor_id = _match_constructor_id(team_name, bundle)

        feat = build_inference_features(
            store=feature_store,
            driver_id=driver_id,
            constructor_id=constructor_id,
            circuit_id=circuit_id,
            grid=practice_rank,
        )
        feat["grid"] = float(practice_rank)
        feat["qualifying_gap_pct"] = blended_gap_pct

        live_d_pos = _lookup_live_standing(driver_name, live_driver_standings, is_constructor=False)
        if live_d_pos is not None:
            feat["driver_championship_pos"] = float(np.clip(live_d_pos, 1, 22))

        live_c_pos = _lookup_live_standing(team_name, live_constructor_standings, is_constructor=True)
        if live_c_pos is not None:
            feat["constructor_championship_pos"] = float(np.clip(live_c_pos, 1, 12))

        feature_rows.append(feat)
        meta_rows.append(
            {
                "Driver": driver_name,
                "Code": code,
                "Team": team_name,
                "Team_Colour": team_colour,
                "Practice_Rank": practice_rank,
                "Best_Lap_s": round(best_lap_s, 3) if np.isfinite(best_lap_s) else np.nan,
                "Gap_Pct": round(gap_pct, 3),
                "Blended_Gap_Pct": round(blended_gap_pct, 3),
                "Key_Factor": _build_key_factor(practice_rank, blended_gap_pct, feat, weather),
            }
        )

    X = pd.DataFrame(feature_rows).reindex(columns=cols, fill_value=0.0)
    grids = np.asarray([m["Practice_Rank"] for m in meta_rows], dtype=int)

    if model is not None:
        base_probs = np.clip(model.predict_proba(X)[:, 1] * 100.0, 0.0, 100.0).astype(float)
    else:
        base_probs = np.clip(92.0 - (grids - 1) * 4.5, 1.0, 95.0).astype(float)

    # Apply pure weather + tyre (+ wet/mixed chaos) strategy delta
    strat_deltas, _ = strategy_adjustment_vectorized(
        grids=grids,
        weather=weather,
        tyre=tyre,
        pit=5,
        form=50,
        risk=0,
        aggro=50,
        pressure=0,
    )
    podium_probs = np.array(
        [clip_probability_pct(p) for p in (base_probs + strat_deltas)],
        dtype=float,
    )

    if position_model is not None:
        pred_finish = np.clip(np.asarray(position_model.predict(X), dtype=float), 1.0, 20.0)
    else:
        pred_finish = np.asarray([float(expected_position(p)) for p in podium_probs], dtype=float)

    # Smooth win probability derived from podium odds + predicted finish (sums to 100%)
    win_weights = (np.maximum(podium_probs, 0.1) ** 2.0) / (0.6 + 0.4 * pred_finish)
    weight_sum = float(win_weights.sum())
    if weight_sum > 0.0:
        win_probs = (win_weights / weight_sum) * 100.0
    else:
        win_probs = np.full(len(meta_rows), 100.0 / max(len(meta_rows), 1), dtype=float)

    out = pd.DataFrame(meta_rows)
    out["Podium_Chance_Pct"] = np.round(podium_probs, 1)
    out["Win_Chance_Pct"] = np.round(win_probs, 1)
    out["Predicted_Finish"] = np.round(pred_finish, 1)

    out = out.sort_values(
        ["Podium_Chance_Pct", "Predicted_Finish", "Practice_Rank"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    out["Projected_Pos"] = np.arange(1, len(out) + 1, dtype=int)
    out["Expected_Points"] = [
        float(official_points_for_position(int(pos))) for pos in out["Projected_Pos"]
    ]

    return out[PREDICTION_COLUMNS]


# =========================================
# SESSION-TO-SESSION REACTION ENGINE
# =========================================


def _classify_reaction(total_shift_pct: float, pos_shift: int) -> str:
    """Classify a driver's weekend momentum into a plain-English reaction badge."""
    if total_shift_pct >= 5.0:
        return "🔥 Surging"
    if total_shift_pct <= -5.0:
        return "❄️ Dropping"
    if total_shift_pct >= 1.5:
        return "📈 Rising"
    if total_shift_pct <= -1.5:
        return "📉 Slipping"
    if pos_shift >= 2:
        return "📈 Rising"
    if pos_shift <= -2:
        return "📉 Slipping"
    return "➖ Steady"


def compute_session_reactions(
    stage_predictions: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Track how predicted podium odds and positions shift across weekend sessions.

    Args:
        stage_predictions: Ordered mapping of ``{stage_name: prediction_df}``
            (e.g. ``{"Pre-Weekend": df0, "Practice 1": df1, "Practice 2": df2}``).

    Returns:
        ``(summary_df, history_long_df)`` where ``summary_df`` compares the
        latest stage against both baseline and the immediately preceding stage,
        and ``history_long_df`` is a tidy long-format DataFrame ready for
        Altair momentum line charts.
    """
    valid_stages: list[tuple[str, pd.DataFrame]] = [
        (name, df)
        for name, df in stage_predictions.items()
        if df is not None and not df.empty
    ]
    if not valid_stages:
        return (
            pd.DataFrame(columns=REACTION_SUMMARY_COLUMNS),
            pd.DataFrame(columns=REACTION_HISTORY_COLUMNS),
        )

    history_frames: list[pd.DataFrame] = []
    for order, (stage_name, df) in enumerate(valid_stages, start=1):
        sub = df[["Driver", "Code", "Team", "Podium_Chance_Pct", "Predicted_Finish", "Projected_Pos"]].copy()
        sub["Stage"] = str(stage_name)
        sub["Stage_Order"] = int(order)
        history_frames.append(sub[REACTION_HISTORY_COLUMNS])

    history_long_df = pd.concat(history_frames, ignore_index=True)

    baseline_df = valid_stages[0][1]
    prev_df = valid_stages[-2][1] if len(valid_stages) >= 2 else baseline_df
    latest_df = valid_stages[-1][1]

    base_lookup = baseline_df.set_index("Driver")[["Podium_Chance_Pct", "Projected_Pos"]].to_dict("index")
    prev_lookup = prev_df.set_index("Driver")[["Podium_Chance_Pct", "Projected_Pos"]].to_dict("index")

    summary_rows: list[dict[str, Any]] = []
    for _, row in latest_df.iterrows():
        driver = str(row["Driver"])
        latest_pod = float(row["Podium_Chance_Pct"])
        latest_pos = int(row["Projected_Pos"])

        base_entry = base_lookup.get(driver)
        prev_entry = prev_lookup.get(driver)

        base_pod = float(base_entry["Podium_Chance_Pct"]) if base_entry else latest_pod
        base_pos = int(base_entry["Projected_Pos"]) if base_entry else latest_pos
        prev_pod = float(prev_entry["Podium_Chance_Pct"]) if prev_entry else base_pod

        total_shift = round(latest_pod - base_pod, 1)
        last_step_shift = round(latest_pod - prev_pod, 1)
        pos_shift = int(base_pos - latest_pos)  # Positive = moved UP

        summary_rows.append(
            {
                "Driver": driver,
                "Code": str(row["Code"]),
                "Team": str(row["Team"]),
                "Latest_Podium_Pct": round(latest_pod, 1),
                "Baseline_Podium_Pct": round(base_pod, 1),
                "Total_Shift_Pct": total_shift,
                "Last_Step_Shift_Pct": last_step_shift,
                "Projected_Pos": latest_pos,
                "Pos_Shift": pos_shift,
                "Reaction": _classify_reaction(total_shift, pos_shift),
            }
        )

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["Projected_Pos", "Total_Shift_Pct"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return summary_df[REACTION_SUMMARY_COLUMNS], history_long_df
