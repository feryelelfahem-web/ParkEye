import csv
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from interface.plate_utils import similar_plates

DB_PATH = Path(__file__).resolve().parent.parent / "parking.db"

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
DISPLAY_FORMAT = "%d/%m/%Y %H:%M:%S"

DEFAULT_SETTINGS = {
    "capacity": "20",
    "hourly_rate": "2.0",
    "free_minutes": "15",
    "require_vehicle": "1",
    "votes_needed": "1",   # 1 = pointage instantané dès la première lecture valide
    "sound_enabled": "1",
    "camera_index": "0",
    "auto_ticket": "1",
}


@contextmanager
def connect(db_path=None):
    """Open a connection, commit on success and always close it."""

    target = DB_PATH if db_path is None else db_path
    connection = sqlite3.connect(target)
    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def init_db(db_path=None):
    """Create tables and default settings if they do not exist yet."""

    with connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS passages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate TEXT NOT NULL,
                entry_time TEXT NOT NULL,
                exit_time TEXT,
                duration_seconds INTEGER,
                fee_tnd REAL DEFAULT 0.0,
                image_path TEXT
            )
            """
        )

        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(passages)").fetchall()
        }
        if "fee_tnd" not in columns:
            connection.execute(
                "ALTER TABLE passages ADD COLUMN fee_tnd REAL DEFAULT 0.0"
            )
        if "image_path" not in columns:
            connection.execute(
                "ALTER TABLE passages ADD COLUMN image_path TEXT"
            )

        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_passages_plate ON passages(plate)"
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS known_vehicles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate TEXT NOT NULL UNIQUE,
                owner_name TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'VIP / Abonné',
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )

        for key, value in DEFAULT_SETTINGS.items():
            connection.execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                (key, value),
            )


def get_settings(db_path=None):
    """Return typed application settings from SQLite."""

    with connect(db_path) as connection:
        rows = connection.execute("SELECT key, value FROM settings").fetchall()

    raw = {**DEFAULT_SETTINGS, **{row["key"]: row["value"] for row in rows}}
    return {
        "capacity": max(1, int(raw["capacity"])),
        "hourly_rate": max(0.0, float(raw["hourly_rate"])),
        "free_minutes": max(0, int(raw["free_minutes"])),
        "require_vehicle": raw["require_vehicle"] == "1",
        "votes_needed": max(1, int(raw["votes_needed"])),
        "sound_enabled": raw["sound_enabled"] == "1",
        "camera_index": max(0, int(raw["camera_index"])),
        "auto_ticket": raw["auto_ticket"] == "1",
    }


def save_settings(updates, db_path=None):
    """Persist settings dictionary in SQLite."""

    with connect(db_path) as connection:
        for key, value in updates.items():
            stored = ("1" if value else "0") if isinstance(value, bool) else str(value)
            connection.execute(
                "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
                (key, stored),
            )


# ==========================================
# KNOWN VEHICLES (VIP / EMPLOYÉS / LISTE NOIRE)
# ==========================================

def get_known_vehicle(plate, db_path=None):
    """Look up a vehicle in the VIP / Blacklist registry."""

    with connect(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM known_vehicles WHERE plate = ?", (plate,)
        ).fetchone()
        return dict(row) if row is not None else None


def list_known_vehicles(db_path=None):
    """Return all registered VIP / Blacklist vehicles."""

    with connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM known_vehicles ORDER BY id DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def upsert_known_vehicle(plate, owner_name, category="VIP / Abonné", notes="", db_path=None):
    """Add or update a vehicle in the access-control list."""

    now_str = datetime.now().strftime(TIME_FORMAT)
    with connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO known_vehicles (plate, owner_name, category, notes, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(plate) DO UPDATE SET
                owner_name = excluded.owner_name,
                category = excluded.category,
                notes = excluded.notes
            """,
            (plate, owner_name.strip(), category, notes.strip(), now_str),
        )


def delete_known_vehicle(vehicle_id, db_path=None):
    """Remove a vehicle from the access-control list."""

    with connect(db_path) as connection:
        connection.execute("DELETE FROM known_vehicles WHERE id = ?", (vehicle_id,))


# ==========================================
# PASSAGES & POINTAGE
# ==========================================

def compute_fee(duration_seconds, hourly_rate=2.0, free_minutes=15, is_vip=False):
    """
    Compute parking fee in TND.
    VIPs pay 0.0 TND; stays <= free_minutes are free; otherwise billed per 30-min block.
    """

    if is_vip or duration_seconds is None or duration_seconds <= free_minutes * 60:
        return 0.0

    billable_seconds = duration_seconds - free_minutes * 60
    half_hours = math.ceil(billable_seconds / 1800.0)
    return round(half_hours * (hourly_rate / 2.0), 3)


def find_open_passage(connection, plate):
    """Return the latest passage of this plate that has no exit yet."""

    return connection.execute(
        "SELECT * FROM passages "
        "WHERE plate = ? AND exit_time IS NULL "
        "ORDER BY id DESC LIMIT 1",
        (plate,),
    ).fetchone()


def find_similar_open_passage(connection, plate):
    """
    Used at exit when the exact plate was not found.
    Matches a unique open vehicle differing by at most 1 digit.
    """

    rows = connection.execute(
        "SELECT * FROM passages WHERE exit_time IS NULL ORDER BY id DESC"
    ).fetchall()

    candidates = [row for row in rows if similar_plates(plate, row["plate"])]
    if len(candidates) == 1:
        return candidates[0]
    return None


def register_entry(plate, now=None, db_path=None, capacity=None, image_path=None):
    """
    Register the entry of a vehicle.

    Returns (status, passage):
      "entry"          -> a new entry was saved
      "already_inside" -> the vehicle is already in the parking
      "full"           -> the parking is full (only if capacity is given)
      "blocked"        -> vehicle is on Liste Noire
    """

    now = now or datetime.now()

    with connect(db_path) as connection:
        known = connection.execute(
            "SELECT * FROM known_vehicles WHERE plate = ?", (plate,)
        ).fetchone()
        if known is not None and known["category"] == "Liste Noire":
            return "blocked", dict(known)

        open_passage = find_open_passage(connection, plate)
        if open_passage is not None:
            return "already_inside", dict(open_passage)

        if capacity is not None:
            inside = connection.execute(
                "SELECT COUNT(*) AS total FROM passages WHERE exit_time IS NULL"
            ).fetchone()["total"]
            if inside >= capacity:
                return "full", None

        cursor = connection.execute(
            "INSERT INTO passages (plate, entry_time, image_path) VALUES (?, ?, ?)",
            (plate, now.strftime(TIME_FORMAT), image_path),
        )
        passage = connection.execute(
            "SELECT * FROM passages WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
        return "entry", dict(passage)


def register_exit(
    plate, now=None, db_path=None, hourly_rate=2.0, free_minutes=15, image_path=None
):
    """
    Register the exit of a vehicle, compute duration and fee.

    Returns (status, passage):
      "exit"     -> exit saved, duration_seconds & fee_tnd filled
      "no_entry" -> no open entry exists for this plate
    """

    now = now or datetime.now()

    with connect(db_path) as connection:
        open_passage = find_open_passage(connection, plate)
        if open_passage is None:
            open_passage = find_similar_open_passage(connection, plate)
        if open_passage is None:
            return "no_entry", None

        matched_plate = open_passage["plate"]
        known = connection.execute(
            "SELECT * FROM known_vehicles WHERE plate = ?", (matched_plate,)
        ).fetchone()
        is_vip = known is not None and known["category"] in ("VIP / Abonné", "Employé")

        entry_time = datetime.strptime(open_passage["entry_time"], TIME_FORMAT)
        duration = max(0, int((now - entry_time).total_seconds()))
        fee = compute_fee(
            duration,
            hourly_rate=hourly_rate,
            free_minutes=free_minutes,
            is_vip=is_vip,
        )

        kept_image = open_passage["image_path"] or image_path
        connection.execute(
            "UPDATE passages SET exit_time = ?, duration_seconds = ?, fee_tnd = ?, image_path = ? "
            "WHERE id = ?",
            (now.strftime(TIME_FORMAT), duration, fee, kept_image, open_passage["id"]),
        )
        passage = connection.execute(
            "SELECT * FROM passages WHERE id = ?", (open_passage["id"],)
        ).fetchone()
        return "exit", dict(passage)


def delete_passage(passage_id, db_path=None):
    """Delete a passage record by ID."""

    with connect(db_path) as connection:
        connection.execute("DELETE FROM passages WHERE id = ?", (passage_id,))


def count_inside(db_path=None):
    """Number of vehicles currently inside the parking."""

    with connect(db_path) as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS total FROM passages WHERE exit_time IS NULL"
        ).fetchone()
        return row["total"]


def count_passages(db_path=None):
    """Total number of recorded passages."""

    with connect(db_path) as connection:
        row = connection.execute("SELECT COUNT(*) AS total FROM passages").fetchone()
        return row["total"]


def get_summary_stats(db_path=None, target_date=None):
    """Return dashboard & report statistics."""

    day_prefix = (target_date or datetime.now().strftime("%Y-%m-%d")) + "%"

    with connect(db_path) as connection:
        inside = connection.execute(
            "SELECT COUNT(*) AS total FROM passages WHERE exit_time IS NULL"
        ).fetchone()["total"]

        total_passages = connection.execute(
            "SELECT COUNT(*) AS total FROM passages"
        ).fetchone()["total"]

        entries_today = connection.execute(
            "SELECT COUNT(*) AS total FROM passages WHERE entry_time LIKE ?",
            (day_prefix,),
        ).fetchone()["total"]

        exits_today = connection.execute(
            "SELECT COUNT(*) AS total FROM passages WHERE exit_time LIKE ?",
            (day_prefix,),
        ).fetchone()["total"]

        revenue_row = connection.execute(
            "SELECT COALESCE(SUM(fee_tnd), 0.0) AS rev, "
            "COALESCE(AVG(duration_seconds), 0.0) AS avg_dur "
            "FROM passages WHERE exit_time IS NOT NULL"
        ).fetchone()

        revenue_today = connection.execute(
            "SELECT COALESCE(SUM(fee_tnd), 0.0) AS rev "
            "FROM passages WHERE exit_time LIKE ?",
            (day_prefix,),
        ).fetchone()["rev"]

    return {
        "inside": inside,
        "total_passages": total_passages,
        "entries_today": entries_today,
        "exits_today": exits_today,
        "total_revenue": float(revenue_row["rev"]),
        "revenue_today": float(revenue_today),
        "avg_duration_seconds": int(revenue_row["avg_dur"]),
    }


def get_hourly_entries(db_path=None, target_date=None):
    """Return a dict {hour_int: count} for entries on target_date."""

    day_prefix = (target_date or datetime.now().strftime("%Y-%m-%d")) + "%"
    counts = {h: 0 for h in range(24)}
    with connect(db_path) as connection:
        rows = connection.execute(
            "SELECT substr(entry_time, 12, 2) AS hr, COUNT(*) AS cnt "
            "FROM passages WHERE entry_time LIKE ? GROUP BY hr",
            (day_prefix,),
        ).fetchall()
    for row in rows:
        try:
            counts[int(row["hr"])] = row["cnt"]
        except (TypeError, ValueError):
            pass
    return counts


def get_daily_revenue(days=7, db_path=None):
    """Return [(date_iso, revenue_tnd, exits_count)] for the last `days` days (oldest first)."""

    today = datetime.now().date()
    wanted = [today - timedelta(days=i) for i in range(days - 1, -1, -1)]

    with connect(db_path) as connection:
        rows = connection.execute(
            "SELECT substr(exit_time, 1, 10) AS day, "
            "COALESCE(SUM(fee_tnd), 0.0) AS rev, COUNT(*) AS cnt "
            "FROM passages WHERE exit_time IS NOT NULL AND substr(exit_time, 1, 10) >= ? "
            "GROUP BY day",
            (wanted[0].isoformat(),),
        ).fetchall()

    data = {row["day"]: (float(row["rev"]), row["cnt"]) for row in rows}
    return [(d.isoformat(),) + data.get(d.isoformat(), (0.0, 0)) for d in wanted]


def get_top_plates(limit=5, db_path=None):
    """Most frequent plates: [{'plate', 'visits', 'total_seconds'}]."""

    with connect(db_path) as connection:
        rows = connection.execute(
            "SELECT plate, COUNT(*) AS visits, COALESCE(SUM(duration_seconds), 0) AS total_seconds "
            "FROM passages GROUP BY plate ORDER BY visits DESC, total_seconds DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]


def list_passages(
    limit=200, search=None, status_filter="Tous", date_filter=None, db_path=None
):
    """
    List passages (newest first) with optional plate search, status filter,
    and date prefix.
    """

    clauses = []
    params = []

    if search and search.strip():
        clauses.append("plate LIKE ?")
        params.append(f"%{search.strip()}%")

    if status_filter == "En cours":
        clauses.append("exit_time IS NULL")
    elif status_filter == "Terminé":
        clauses.append("exit_time IS NOT NULL")

    if date_filter == "Aujourd'hui":
        clauses.append("entry_time LIKE ?")
        params.append(datetime.now().strftime("%Y-%m-%d") + "%")
    elif date_filter and date_filter != "Toutes":
        clauses.append("entry_time LIKE ?")
        params.append(f"{date_filter}%")

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)

    with connect(db_path) as connection:
        rows = connection.execute(
            f"SELECT * FROM passages {where_sql} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
        return [dict(row) for row in rows]


def export_passages_csv(filepath, db_path=None):
    """Export all passages to a UTF-8 CSV file (Excel-friendly with BOM)."""

    rows = list_passages(limit=10000, db_path=db_path)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(
            ["ID", "Date", "Plaque", "Entrée", "Sortie", "Durée", "Tarif (TND)", "Statut"]
        )
        for row in rows:
            inside = row["exit_time"] is None
            writer.writerow(
                [
                    row["id"],
                    display_date(row["entry_time"]),
                    row["plate"],
                    display_clock(row["entry_time"]),
                    "-" if inside else display_clock(row["exit_time"]),
                    "En cours" if inside else format_duration(row["duration_seconds"]),
                    f"{row.get('fee_tnd') or 0.0:.2f}",
                    "En cours" if inside else "Terminé",
                ]
            )
    return path


def build_ticket_text(passage, known_vehicle=None):
    """Build a clean printable parking ticket string."""

    inside = passage["exit_time"] is None
    status_line = "En cours (Stationnement actif)" if inside else "Terminé"
    dur_line = "En cours" if inside else format_duration(passage["duration_seconds"])
    fee_line = "—" if inside else f"{passage.get('fee_tnd') or 0.0:.2f} TND"
    category = known_vehicle["category"] if known_vehicle else "Visiteur"
    owner = known_vehicle["owner_name"] if known_vehicle else "Client standard"

    return (
        "========================================\n"
        "        PARKEYE - SMART PARKING         \n"
        "         TICKET DE STATIONNEMENT        \n"
        "========================================\n"
        f"N° Passage : #{passage['id']}\n"
        f"Plaque     : {passage['plate']}\n"
        f"Statut     : {status_line}\n"
        f"Catégorie  : {category} ({owner})\n"
        "----------------------------------------\n"
        f"Entrée     : {display_time(passage['entry_time'])}\n"
        f"Sortie     : {'—' if inside else display_time(passage['exit_time'])}\n"
        f"Durée      : {dur_line}\n"
        f"Montant    : {fee_line}\n"
        "========================================\n"
        "   Merci pour votre visite - ParkEye    \n"
    )


def format_duration(seconds):
    """Format a number of seconds as HH:MM:SS."""

    if seconds is None:
        return "-"

    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_duration_human(seconds):
    """Format seconds nicely like '2h 15min' or '45s'."""

    if seconds is None:
        return "—"

    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}min"
    if minutes > 0:
        return f"{minutes}min {secs:02d}s"
    return f"{secs}s"


def display_time(value):
    """Convert stored datetime to 'dd/mm/YYYY HH:MM:SS'."""

    if not value:
        return "-"
    return datetime.strptime(value, TIME_FORMAT).strftime(DISPLAY_FORMAT)


def display_date(value):
    """Convert stored datetime to 'dd/mm/YYYY'."""

    if not value:
        return "-"
    return datetime.strptime(value, TIME_FORMAT).strftime("%d/%m/%Y")


def display_clock(value):
    """Convert stored datetime to 'HH:MM:SS'."""

    if not value:
        return "—"
    return datetime.strptime(value, TIME_FORMAT).strftime("%H:%M:%S")
