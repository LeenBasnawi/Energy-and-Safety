"""
incident_store.py
=================
SQLite persistence for the Incident History feature.

Storage contract
----------------
- Database: data/incidents/incidents.db  (relative to repo root)
- One table: incidents
- _ensure_db() is called at the start of save(), load_all(), and load_one().
  It is NOT called at module import time — importing this module has no
  filesystem side effects.

Safety invariant
----------------
autonomous_action_allowed is always stored as 0.  load_all() inspects the
stored integer value and raises IncidentStoreError for any non-zero row rather
than silently coercing it to False.  This surfaces data-integrity violations
instead of hiding them.

Exception strategy
------------------
- sqlite3.Error is caught and re-raised as IncidentStoreError.
- json.JSONDecodeError / TypeError on list deserialization is caught and
  re-raised as IncidentStoreError (stored-data integrity failure).
- Unexpected programming errors (TypeError, AttributeError, etc.) propagate
  uncaught and are NOT wrapped as IncidentStoreError.
"""
from __future__ import annotations

import json
import sqlite3
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from pydantic import ValidationError

from api.models.incident import IncidentRecord
from api.models.request import AnalyseRequest
from api.models.response import AnalyseResponse

# ---------------------------------------------------------------------------
# Database path — resolved relative to the repository root so it is portable
# regardless of the working directory used when uvicorn is started.
# ---------------------------------------------------------------------------
_DB_PATH: Path = (
    Path(__file__).resolve().parents[2] / "data" / "incidents" / "incidents.db"
)

# ---------------------------------------------------------------------------
# DDL
# ---------------------------------------------------------------------------
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS incidents (
    incident_id               TEXT    PRIMARY KEY,
    timestamp                 TEXT    NOT NULL,
    well_id                   TEXT,
    recent_alarm              TEXT,
    maintenance_context       TEXT,
    operator_note             TEXT,
    model_prediction          TEXT    NOT NULL,
    risk_probability          REAL    NOT NULL,
    risk_level                TEXT    NOT NULL,
    incident_status           TEXT    NOT NULL,
    summary                   TEXT    NOT NULL,
    evidence                  TEXT    NOT NULL,
    recommended_actions       TEXT    NOT NULL,
    human_review_required     INTEGER NOT NULL,
    autonomous_action_allowed INTEGER NOT NULL,
    model_version             TEXT    NOT NULL,
    sample_count              INTEGER NOT NULL,
    sample_min                REAL    NOT NULL,
    sample_max                REAL    NOT NULL,
    sample_mean               REAL    NOT NULL,
    sample_std                REAL    NOT NULL,
    review_acknowledged       INTEGER NOT NULL DEFAULT 0,
    reviewed_by               TEXT,
    reviewed_at               TEXT
)
"""

# Columns added after the initial schema — applied via ALTER TABLE when missing.
# Each tuple: (column_name, full column definition for ALTER TABLE ADD COLUMN).
_MIGRATION_COLUMNS: list[tuple[str, str]] = [
    ("review_acknowledged", "review_acknowledged INTEGER NOT NULL DEFAULT 0"),
    ("reviewed_by",         "reviewed_by TEXT"),
    ("reviewed_at",         "reviewed_at TEXT"),
]


# ---------------------------------------------------------------------------
# Dedicated exception
# ---------------------------------------------------------------------------

class IncidentStoreError(Exception):
    """
    Raised for expected SQLite errors and stored-data integrity failures.

    Not raised for unexpected programming errors — those propagate uncaught
    so they are not mislabeled as routine database failures.
    """


class IncidentNotFoundError(IncidentStoreError):
    """
    Raised by load_one() / acknowledge_one() when no row matches incident_id.

    Narrow subclass of IncidentStoreError so callers can map it to HTTP 404
    without catching the broader HTTP 500 category.
    """

    def __init__(self, incident_id: str) -> None:
        super().__init__(f"Incident not found: {incident_id!r}")
        self.incident_id = incident_id


class IncidentAlreadyReviewedError(IncidentStoreError):
    """
    Raised by acknowledge_one() when the incident has already been reviewed.

    Narrow subclass of IncidentStoreError so callers can map it to HTTP 409
    without catching the broader HTTP 500 category.
    """

    def __init__(self, incident_id: str) -> None:
        super().__init__(
            f"Incident already reviewed: {incident_id!r}"
        )
        self.incident_id = incident_id


class IncidentReviewNotRequiredError(IncidentStoreError):
    """
    Raised by acknowledge_one() when human_review_required is False.

    Acknowledgement is only meaningful for incidents that required human
    review (MEDIUM/HIGH risk).  This exception prevents LOW/NORMAL incidents
    from being acknowledged, even via direct API calls.

    Narrow subclass of IncidentStoreError so callers can map it to HTTP 409
    without catching the broader HTTP 500 category.
    """

    def __init__(self, incident_id: str) -> None:
        super().__init__(
            f"Incident does not require human review: {incident_id!r}"
        )
        self.incident_id = incident_id


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_db() -> None:
    """
    Create the incidents directory and table if they do not exist, then apply
    any pending column migrations.

    Called at the start of save(), load_all(), load_one(), and acknowledge_one().
    Never called at module import time — importing this module has no
    filesystem side effects.

    Migration strategy
    ------------------
    1. CREATE TABLE IF NOT EXISTS (idempotent).
    2. Read current columns via PRAGMA table_info(incidents).
    3. ADD COLUMN only for columns listed in _MIGRATION_COLUMNS that are absent.
       This avoids relying on exception message text and is safe across repeated
       server restarts.
    """
    try:
        _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise IncidentStoreError(
            "Failed to create the incident database directory."
        ) from exc

    try:
        with sqlite3.connect(_DB_PATH) as conn:
            # Step 1 — create table if it does not exist yet
            conn.execute(_CREATE_TABLE_SQL)

            # Step 2 — read existing columns
            cursor = conn.execute("PRAGMA table_info(incidents)")
            existing_columns = {row[1] for row in cursor.fetchall()}

            # Step 3 — add any missing migration columns
            for col_name, col_def in _MIGRATION_COLUMNS:
                if col_name not in existing_columns:
                    conn.execute(f"ALTER TABLE incidents ADD COLUMN {col_def}")

            conn.commit()
    except sqlite3.Error as exc:
        raise IncidentStoreError(
            "Failed to initialise the incident database."
        ) from exc


def _row_to_record(row: sqlite3.Row) -> IncidentRecord:
    """
    Convert one sqlite3.Row to a validated IncidentRecord.

    Raises
    ------
    IncidentStoreError
        If autonomous_action_allowed != 0 or list fields cannot be decoded.
    """
    # --- Safety invariant check: autonomous_action_allowed ----------------
    stored_aaa = row["autonomous_action_allowed"]
    if stored_aaa != 0:
        raise IncidentStoreError(
            f"Data integrity violation: stored autonomous_action_allowed = "
            f"{stored_aaa!r} (expected 0) in incident {row['incident_id']!r}."
        )

    # --- Validate human_review_required must be exactly 0 or 1 -----------
    stored_hrr = row["human_review_required"]
    if stored_hrr not in (0, 1):
        raise IncidentStoreError(
            f"Data integrity violation: stored human_review_required = "
            f"{stored_hrr!r} (expected 0 or 1) in incident {row['incident_id']!r}."
        )
    human_review_required: bool = stored_hrr == 1

    # --- Validate review_acknowledged must be exactly 0 or 1 -------------
    stored_ra = row["review_acknowledged"]
    if stored_ra not in (0, 1):
        raise IncidentStoreError(
            f"Data integrity violation: stored review_acknowledged = "
            f"{stored_ra!r} (expected 0 or 1) in incident {row['incident_id']!r}."
        )
    review_acknowledged: bool = stored_ra == 1

    # --- Deserialize JSON list fields -------------------------------------
    try:
        evidence: List[str] = json.loads(row["evidence"])
        if not isinstance(evidence, list):
            raise TypeError("evidence is not a list")
    except (json.JSONDecodeError, TypeError) as exc:
        raise IncidentStoreError(
            f"Stored evidence field is not valid JSON list in incident "
            f"{row['incident_id']!r}."
        ) from exc

    try:
        recommended_actions: List[str] = json.loads(row["recommended_actions"])
        if not isinstance(recommended_actions, list):
            raise TypeError("recommended_actions is not a list")
    except (json.JSONDecodeError, TypeError) as exc:
        raise IncidentStoreError(
            f"Stored recommended_actions field is not valid JSON list in "
            f"incident {row['incident_id']!r}."
        ) from exc

    # --- Construct and validate via Pydantic (Literal[False] enforced) ----
    # Wrap ValidationError as IncidentStoreError — a stored row that fails
    # Pydantic validation is a data-integrity violation, not a programming error.
    try:
        return IncidentRecord(
            incident_id=row["incident_id"],
            timestamp=row["timestamp"],
            well_id=row["well_id"],
            recent_alarm=row["recent_alarm"],
            maintenance_context=row["maintenance_context"],
            operator_note=row["operator_note"],
            model_prediction=row["model_prediction"],
            risk_probability=row["risk_probability"],
            risk_level=row["risk_level"],
            incident_status=row["incident_status"],
            summary=row["summary"],
            evidence=evidence,
            recommended_actions=recommended_actions,
            human_review_required=human_review_required,
            autonomous_action_allowed=False,   # validated above — stored value is 0
            model_version=row["model_version"],
            sample_count=row["sample_count"],
            sample_min=row["sample_min"],
            sample_max=row["sample_max"],
            sample_mean=row["sample_mean"],
            sample_std=row["sample_std"],
            review_acknowledged=review_acknowledged,
            reviewed_by=row["reviewed_by"],
            reviewed_at=row["reviewed_at"],
        )
    except ValidationError as exc:
        raise IncidentStoreError(
            f"Stored incident record failed schema validation in incident "
            f"{row['incident_id']!r}."
        ) from exc


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def save(request: AnalyseRequest, response: AnalyseResponse) -> IncidentRecord:
    """
    Persist a successful incident analysis to the SQLite database.

    Called synchronously inside POST /api/analyse after AnalyseResponse is
    constructed.  HTTP 200 is returned only after this function completes
    successfully.

    Parameters
    ----------
    request:  Validated AnalyseRequest from the POST body.
    response: Validated AnalyseResponse from analyse().

    Returns
    -------
    IncidentRecord  The persisted record.

    Raises
    ------
    IncidentStoreError  On any sqlite3.Error.
    """
    _ensure_db()

    incident_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    samples = request.p_tpt_samples
    sample_count = len(samples)
    sample_min = min(samples)
    sample_max = max(samples)
    sample_mean = statistics.mean(samples)
    # Population std — 0.0 for a constant signal (single-element safe too)
    sample_std = statistics.pstdev(samples)

    evidence_json = json.dumps(response.evidence)
    recommended_actions_json = json.dumps(response.recommended_actions)

    insert_sql = """
        INSERT INTO incidents (
            incident_id, timestamp,
            well_id, recent_alarm, maintenance_context, operator_note,
            model_prediction, risk_probability, risk_level, incident_status,
            summary, evidence, recommended_actions,
            human_review_required, autonomous_action_allowed, model_version,
            sample_count, sample_min, sample_max, sample_mean, sample_std,
            review_acknowledged, reviewed_by, reviewed_at
        ) VALUES (
            ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?, ?,
            ?, ?, ?
        )
    """
    params = (
        incident_id, timestamp,
        request.well_id, request.recent_alarm,
        request.maintenance_context, request.operator_note,
        response.model_prediction, response.risk_probability,
        response.risk_level, response.incident_status,
        response.summary, evidence_json, recommended_actions_json,
        int(response.human_review_required),
        int(response.autonomous_action_allowed),  # always 0 — Literal[False]
        response.model_version,
        sample_count, sample_min, sample_max, sample_mean, sample_std,
        0, None, None,  # review_acknowledged=false, reviewed_by=null, reviewed_at=null
    )

    try:
        with sqlite3.connect(_DB_PATH) as conn:
            conn.execute(insert_sql, params)
            conn.commit()
    except sqlite3.Error as exc:
        raise IncidentStoreError(
            "Failed to write incident record to the database."
        ) from exc

    return IncidentRecord(
        incident_id=incident_id,
        timestamp=timestamp,
        well_id=request.well_id,
        recent_alarm=request.recent_alarm,
        maintenance_context=request.maintenance_context,
        operator_note=request.operator_note,
        model_prediction=response.model_prediction,
        risk_probability=response.risk_probability,
        risk_level=response.risk_level,
        incident_status=response.incident_status,
        summary=response.summary,
        evidence=response.evidence,
        recommended_actions=response.recommended_actions,
        human_review_required=response.human_review_required,
        autonomous_action_allowed=False,
        model_version=response.model_version,
        sample_count=sample_count,
        sample_min=sample_min,
        sample_max=sample_max,
        sample_mean=sample_mean,
        sample_std=sample_std,
        review_acknowledged=False,
        reviewed_by=None,
        reviewed_at=None,
    )


def load_one(incident_id: str) -> IncidentRecord:
    """
    Return the IncidentRecord for a single incident by its incident_id.

    Parameters
    ----------
    incident_id : str
        The UUID string identifying the incident.

    Returns
    -------
    IncidentRecord  The validated record.

    Raises
    ------
    IncidentNotFoundError
        When no row with the given incident_id exists.
    IncidentStoreError
        On sqlite3.Error or stored-data integrity violation.
    """
    _ensure_db()

    try:
        with sqlite3.connect(_DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM incidents WHERE incident_id = ?",
                (incident_id,),
            )
            row = cursor.fetchone()
    except sqlite3.Error as exc:
        raise IncidentStoreError(
            "Failed to read incident record from the database."
        ) from exc

    if row is None:
        raise IncidentNotFoundError(incident_id)

    # _row_to_record raises IncidentStoreError for integrity violations.
    return _row_to_record(row)


def acknowledge_one(incident_id: str, reviewed_by: str) -> IncidentRecord:
    """
    Atomically record that an authorised human has reviewed an incident.

    The UPDATE is gated on three conditions:
      - incident_id matches
      - human_review_required = 1  (enforcement at the store layer)
      - review_acknowledged = 0    (prevent silent overwrite)

    If the UPDATE affects zero rows, disambiguates among three causes:
      1. Incident does not exist        → IncidentNotFoundError
      2. human_review_required is False → IncidentReviewNotRequiredError
      3. Already acknowledged           → IncidentAlreadyReviewedError

    Parameters
    ----------
    incident_id : str
        The incident to acknowledge.
    reviewed_by : str
        Trimmed non-empty name of the reviewing operator (trimming is the
        caller's responsibility — the router's Pydantic validator handles it).

    Returns
    -------
    IncidentRecord  The updated record (re-read from DB after UPDATE).

    Raises
    ------
    IncidentNotFoundError
        When no row with the given incident_id exists.
    IncidentReviewNotRequiredError
        When the incident has human_review_required = False.
    IncidentAlreadyReviewedError
        When the incident has already been acknowledged.
    IncidentStoreError
        On sqlite3.Error or stored-data integrity violation.

    Safety note
    -----------
    Only review_acknowledged, reviewed_by, reviewed_at are modified.
    Risk fields, model prediction, autonomous_action_allowed, and all other
    incident data are never touched by this function.
    """
    _ensure_db()

    reviewed_at = datetime.now(timezone.utc).isoformat()

    update_sql = """
        UPDATE incidents
           SET review_acknowledged = 1,
               reviewed_by         = ?,
               reviewed_at         = ?
         WHERE incident_id         = ?
           AND human_review_required = 1
           AND review_acknowledged  = 0
    """

    try:
        with sqlite3.connect(_DB_PATH) as conn:
            cursor = conn.execute(update_sql, (reviewed_by, reviewed_at, incident_id))
            affected = cursor.rowcount
            conn.commit()
    except sqlite3.Error as exc:
        raise IncidentStoreError(
            "Failed to write review acknowledgement to the database."
        ) from exc

    if affected == 1:
        # Successful acknowledgement — return the refreshed record.
        return load_one(incident_id)

    # Zero rows updated — disambiguate among three possible causes.
    # load_one() raises IncidentNotFoundError if the row is absent.
    try:
        existing = load_one(incident_id)
    except IncidentNotFoundError:
        raise  # propagate 404 case unchanged

    # Row exists. Determine which gate condition blocked the UPDATE.
    if not existing.human_review_required:
        raise IncidentReviewNotRequiredError(incident_id)

    # human_review_required is True and review_acknowledged != 0 — already reviewed.
    raise IncidentAlreadyReviewedError(incident_id)


def load_all() -> list[IncidentRecord]:
    """
    Return all incident records ordered newest-first.

    Returns
    -------
    list[IncidentRecord]  Empty list when no incidents have been saved.

    Raises
    ------
    IncidentStoreError
        On sqlite3.Error, autonomous_action_allowed integrity violation,
        or malformed stored JSON list fields.
    """
    _ensure_db()

    try:
        with sqlite3.connect(_DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM incidents ORDER BY timestamp DESC"
            )
            rows = cursor.fetchall()
    except sqlite3.Error as exc:
        raise IncidentStoreError(
            "Failed to read incident records from the database."
        ) from exc

    # _row_to_record raises IncidentStoreError for integrity violations;
    # those propagate directly to the caller.
    return [_row_to_record(row) for row in rows]
