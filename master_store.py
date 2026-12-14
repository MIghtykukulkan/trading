"""Persistent SQLite records for live paper sessions and their trades."""
import csv
import io
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATABASE_PATH = DATA_DIR / "master.sqlite3"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_store() -> None:
    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS paper_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                progress REAL NOT NULL DEFAULT 0,
                detail TEXT NOT NULL DEFAULT '',
                session_date TEXT NOT NULL,
                symbols_json TEXT NOT NULL DEFAULT '[]',
                last_heartbeat_at TEXT,
                last_data_at TEXT,
                consecutive_errors INTEGER NOT NULL DEFAULT 0,
                total_errors INTEGER NOT NULL DEFAULT 0,
                last_feed_error TEXT
            );
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL REFERENCES paper_runs(id),
                session_date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                strategy TEXT NOT NULL,
                entry_time TEXT NOT NULL,
                entry_price REAL NOT NULL,
                quantity INTEGER NOT NULL,
                stop_price REAL NOT NULL,
                target_price REAL NOT NULL,
                exit_time TEXT,
                exit_price REAL,
                realized_pnl REAL,
                status TEXT NOT NULL,
                exit_reason TEXT,
                UNIQUE(session_date, symbol, strategy)
            );
            CREATE TABLE IF NOT EXISTS symbol_state (
                run_id INTEGER NOT NULL REFERENCES paper_runs(id),
                symbol TEXT NOT NULL,
                opening_high REAL,
                opening_low REAL,
                PRIMARY KEY (run_id, symbol)
            );
            CREATE TABLE IF NOT EXISTS research_items (
                url TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                published_at TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS model_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS learning_notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS strategy_proposals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                title TEXT NOT NULL,
                rationale TEXT NOT NULL,
                evidence TEXT NOT NULL,
                parameters_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending'
            );
            CREATE TABLE IF NOT EXISTS session_lease (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                run_id INTEGER NOT NULL REFERENCES paper_runs(id),
                owner_id TEXT NOT NULL,
                heartbeat_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS memory_outbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_key TEXT NOT NULL UNIQUE,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS position_marks (
                trade_id INTEGER PRIMARY KEY REFERENCES paper_trades(id),
                marked_at TEXT NOT NULL,
                price REAL NOT NULL,
                unrealized_pnl REAL NOT NULL,
                risk_to_stop REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS equity_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL REFERENCES paper_runs(id),
                measured_at TEXT NOT NULL,
                equity REAL NOT NULL,
                realized_pnl REAL NOT NULL,
                unrealized_pnl REAL NOT NULL,
                open_risk REAL NOT NULL,
                open_positions INTEGER NOT NULL,
                unmarked_positions INTEGER NOT NULL
            );
            """
        )
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(paper_runs)")
        }
        migrations = {
            "last_heartbeat_at": "TEXT",
            "last_data_at": "TEXT",
            "consecutive_errors": "INTEGER NOT NULL DEFAULT 0",
            "total_errors": "INTEGER NOT NULL DEFAULT 0",
            "last_feed_error": "TEXT",
        }
        for name, definition in migrations.items():
            if name not in columns:
                connection.execute(
                    f"ALTER TABLE paper_runs ADD COLUMN {name} {definition}"
                )


def record_model_usage(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> None:
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative.")
    if not provider.strip() or not model.strip():
        raise ValueError("Provider and model names are required.")
    with _connect() as connection:
        _ensure_model_usage_table(connection)
        connection.execute(
            """
            INSERT INTO model_usage (
                provider, model, input_tokens, output_tokens, total_tokens, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                provider,
                model,
                input_tokens,
                output_tokens,
                input_tokens + output_tokens,
                _now(),
            ),
        )


def model_usage_report() -> list[dict[str, Any]]:
    with _connect() as connection:
        _ensure_model_usage_table(connection)
        rows = connection.execute(
            """
            SELECT provider, model, COUNT(*) AS requests,
                   SUM(input_tokens) AS input_tokens,
                   SUM(output_tokens) AS output_tokens,
                   SUM(total_tokens) AS total_tokens
            FROM model_usage
            GROUP BY provider, model
            ORDER BY total_tokens DESC, provider, model
            """
        ).fetchall()
    return [dict(row) for row in rows]


def _ensure_model_usage_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS model_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            total_tokens INTEGER NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )


def create_run(
    session_date: str,
    symbols: list[str],
    owner_id: str | None = None,
    lease_seconds: int = 120,
) -> int:
    if lease_seconds < 1:
        raise ValueError("lease_seconds must be positive.")
    initialize_store()
    owner_id = owner_id or uuid.uuid4().hex
    now = datetime.now(timezone.utc)
    now_text = now.isoformat()
    expires_at = (now + timedelta(seconds=lease_seconds)).isoformat()
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        lease = connection.execute(
            "SELECT run_id, owner_id, expires_at FROM session_lease "
            "WHERE singleton_id = 1"
        ).fetchone()
        if lease is not None:
            if lease["expires_at"] > now_text:
                raise RuntimeError(
                    f"Paper session run {lease['run_id']} is already owned by "
                    "another active session."
                )
            connection.execute(
                """
                UPDATE paper_runs
                SET status = 'interrupted', finished_at = ?, detail = ?
                WHERE id = ? AND status = 'running'
                """,
                (now_text, "Session lease expired before recovery.", lease["run_id"]),
            )
            connection.execute(
                "DELETE FROM session_lease WHERE singleton_id = 1"
            )
        cursor = connection.execute(
            """INSERT INTO paper_runs (
                started_at, status, detail, session_date, symbols_json,
                last_heartbeat_at
            ) VALUES (?, 'running', 'Preparing live paper session', ?, ?, ?)""",
            (now_text, session_date, json.dumps(symbols), now_text),
        )
        run_id = int(cursor.lastrowid)
        connection.execute(
            """
            INSERT INTO session_lease (
                singleton_id, run_id, owner_id, heartbeat_at, expires_at
            ) VALUES (1, ?, ?, ?, ?)
            """,
            (run_id, owner_id, now_text, expires_at),
        )
        return run_id


def update_run(
    run_id: int,
    *,
    status: str | None = None,
    progress: float | None = None,
    detail: str | None = None,
    finished: bool = False,
) -> None:
    fields: list[str] = []
    values: list[Any] = []
    if status is not None:
        fields.append("status = ?")
        values.append(status)
    if progress is not None:
        fields.append("progress = ?")
        values.append(max(0.0, min(100.0, progress)))
    if detail is not None:
        fields.append("detail = ?")
        values.append(detail)
    if finished:
        fields.append("finished_at = ?")
        values.append(_now())
    fields.append("last_heartbeat_at = ?")
    values.append(_now())
    if not fields:
        return
    values.append(run_id)
    with _connect() as connection:
        connection.execute(
            f"UPDATE paper_runs SET {', '.join(fields)} WHERE id = ?",
            values,
        )
        if finished:
            connection.execute(
                "DELETE FROM session_lease WHERE run_id = ?",
                (run_id,),
            )
        else:
            now = datetime.now(timezone.utc)
            connection.execute(
                """
                UPDATE session_lease
                SET heartbeat_at = ?, expires_at = ?
                WHERE run_id = ?
                """,
                (
                    now.isoformat(),
                    (now + timedelta(seconds=120)).isoformat(),
                    run_id,
                ),
            )


def heartbeat_session_lease(
    run_id: int,
    owner_id: str,
    lease_seconds: int = 120,
) -> bool:
    if lease_seconds < 1:
        raise ValueError("lease_seconds must be positive.")
    now = datetime.now(timezone.utc)
    now_text = now.isoformat()
    expires_at = (now + timedelta(seconds=lease_seconds)).isoformat()
    with _connect() as connection:
        cursor = connection.execute(
            """
            UPDATE session_lease
            SET heartbeat_at = ?, expires_at = ?
            WHERE singleton_id = 1 AND run_id = ? AND owner_id = ?
            """,
            (now_text, expires_at, run_id, owner_id),
        )
        if cursor.rowcount != 1:
            return False
        connection.execute(
            "UPDATE paper_runs SET last_heartbeat_at = ? WHERE id = ?",
            (now_text, run_id),
        )
    return True


def record_feed_result(
    run_id: int,
    *,
    has_data: bool = False,
    data_at: str | None = None,
    error: str | None = None,
) -> None:
    with _connect() as connection:
        if error is not None:
            connection.execute(
                """
                UPDATE paper_runs
                SET last_heartbeat_at = ?, consecutive_errors = consecutive_errors + 1,
                    total_errors = total_errors + 1, last_feed_error = ?
                WHERE id = ?
                """,
                (_now(), error[:1000], run_id),
            )
            return

        connection.execute(
            """
            UPDATE paper_runs
            SET last_heartbeat_at = ?,
                last_data_at = CASE
                    WHEN ? AND ? IS NOT NULL THEN ?
                    ELSE last_data_at
                END,
                consecutive_errors = 0,
                last_feed_error = NULL
            WHERE id = ?
            """,
            (_now(), int(has_data), data_at, data_at, run_id),
        )


def interrupt_stale_runs(max_age_minutes: int = 3) -> int:
    if max_age_minutes < 1:
        raise ValueError("max_age_minutes must be positive.")
    cutoff = (
        datetime.now(timezone.utc)
        - timedelta(minutes=max_age_minutes)
    ).isoformat()
    with _connect() as connection:
        now = datetime.now(timezone.utc)
        now_text = now.isoformat()
        expired = connection.execute(
            """
            SELECT run_id FROM session_lease
            WHERE expires_at <= ?
            """,
            (now_text,),
        ).fetchall()
        count = 0
        for lease in expired:
            cursor = connection.execute(
                """
                UPDATE paper_runs
                SET status = 'interrupted', finished_at = ?, detail = ?,
                    last_heartbeat_at = ?
                WHERE id = ? AND status = 'running'
                """,
                (
                    now_text,
                    "Marked interrupted after the session lease expired.",
                    now_text,
                    lease["run_id"],
                ),
            )
            count += cursor.rowcount
            connection.execute(
                "DELETE FROM session_lease WHERE run_id = ?",
                (lease["run_id"],),
            )
        orphaned = connection.execute(
            """
            SELECT id FROM paper_runs
            WHERE status = 'running'
              AND COALESCE(last_heartbeat_at, started_at) < ?
              AND NOT EXISTS (
                  SELECT 1 FROM session_lease
                  WHERE session_lease.run_id = paper_runs.id
              )
            """,
            (cutoff,),
        ).fetchall()
        for run in orphaned:
            cursor = connection.execute(
                """
                UPDATE paper_runs
                SET status = 'interrupted', finished_at = ?, detail = ?,
                    last_heartbeat_at = ?
                WHERE id = ? AND status = 'running'
                """,
                (
                    now_text,
                    "Marked interrupted after the legacy heartbeat expired.",
                    now_text,
                    run["id"],
                ),
            )
            count += cursor.rowcount
        return count


def set_run_symbols(run_id: int, symbols: list[str]) -> None:
    with _connect() as connection:
        connection.execute(
            "UPDATE paper_runs SET symbols_json = ? WHERE id = ?",
            (json.dumps(symbols), run_id),
        )


def latest_run() -> dict[str, Any] | None:
    initialize_store()
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM paper_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["symbols"] = json.loads(result.pop("symbols_json"))
    return result


def get_run(run_id: int) -> dict[str, Any] | None:
    initialize_store()
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM paper_runs WHERE id = ?",
            (run_id,),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["symbols"] = json.loads(result.pop("symbols_json"))
    return result


def list_runs(limit: int = 20) -> list[dict[str, Any]]:
    initialize_store()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT * FROM paper_runs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    results = []
    for row in rows:
        result = dict(row)
        result["symbols"] = json.loads(result.pop("symbols_json"))
        results.append(result)
    return results


def get_symbol_state(run_id: int, symbol: str) -> dict[str, Any]:
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM symbol_state WHERE run_id = ? AND symbol = ?",
            (run_id, symbol),
        ).fetchone()
    return dict(row) if row else {"run_id": run_id, "symbol": symbol}


def save_symbol_state(
    run_id: int,
    symbol: str,
    opening_high: float | None,
    opening_low: float | None,
) -> None:
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO symbol_state (run_id, symbol, opening_high, opening_low)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(run_id, symbol) DO UPDATE SET
                opening_high = excluded.opening_high,
                opening_low = excluded.opening_low
            """,
            (run_id, symbol, opening_high, opening_low),
        )


def add_trade(
    *,
    run_id: int,
    session_date: str,
    symbol: str,
    strategy: str,
    entry_time: str,
    entry_price: float,
    quantity: int,
    stop_price: float,
    target_price: float,
) -> bool:
    with _connect() as connection:
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO paper_trades (
                run_id, session_date, symbol, strategy, entry_time,
                entry_price, quantity, stop_price, target_price, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open')
            """,
            (
                run_id,
                session_date,
                symbol,
                strategy,
                entry_time,
                entry_price,
                quantity,
                stop_price,
                target_price,
            ),
        )
        return cursor.rowcount == 1


def open_trades(run_id: int | None = None) -> list[dict[str, Any]]:
    initialize_store()
    query = """
        SELECT paper_trades.*,
               position_marks.marked_at,
               position_marks.price AS mark_price,
               position_marks.unrealized_pnl,
               position_marks.risk_to_stop
        FROM paper_trades
        LEFT JOIN position_marks ON position_marks.trade_id = paper_trades.id
        WHERE paper_trades.status = 'open'
    """
    values: tuple[Any, ...] = ()
    if run_id is not None:
        query += " AND paper_trades.run_id = ?"
        values = (run_id,)
    query += " ORDER BY paper_trades.entry_time"
    with _connect() as connection:
        rows = connection.execute(query, values).fetchall()
    return [dict(row) for row in rows]


def save_position_mark(
    trade_id: int,
    marked_at: str,
    price: float,
    unrealized_pnl: float,
    risk_to_stop: float,
) -> None:
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO position_marks (
                trade_id, marked_at, price, unrealized_pnl, risk_to_stop
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(trade_id) DO UPDATE SET
                marked_at = excluded.marked_at,
                price = excluded.price,
                unrealized_pnl = excluded.unrealized_pnl,
                risk_to_stop = excluded.risk_to_stop
            """,
            (trade_id, marked_at, price, unrealized_pnl, risk_to_stop),
        )


def record_equity_snapshot(
    run_id: int,
    measured_at: str,
    equity: float,
    realized_pnl: float,
    unrealized_pnl: float,
    open_risk: float,
    open_positions: int,
    unmarked_positions: int,
) -> None:
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO equity_snapshots (
                run_id, measured_at, equity, realized_pnl, unrealized_pnl,
                open_risk, open_positions, unmarked_positions
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                measured_at,
                equity,
                realized_pnl,
                unrealized_pnl,
                open_risk,
                open_positions,
                unmarked_positions,
            ),
        )


def get_trade(
    run_id: int,
    session_date: str,
    symbol: str,
    strategy: str,
) -> dict[str, Any] | None:
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT * FROM paper_trades
            WHERE run_id = ? AND session_date = ? AND symbol = ? AND strategy = ?
            """,
            (run_id, session_date, symbol, strategy),
        ).fetchone()
    return dict(row) if row else None


def close_trade(
    trade_id: int,
    exit_time: str,
    exit_price: float,
    reason: str,
    cost_rate: float = 0.001,
) -> bool:
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        trade = connection.execute(
            "SELECT * FROM paper_trades WHERE id = ? AND status = 'open'",
            (trade_id,),
        ).fetchone()
        if trade is None:
            return False
        realized_pnl = (
            (exit_price - float(trade["entry_price"])) * int(trade["quantity"])
            - (exit_price + float(trade["entry_price"]))
            * int(trade["quantity"])
            * cost_rate
        )
        cursor = connection.execute(
            """
            UPDATE paper_trades
            SET exit_time = ?, exit_price = ?, realized_pnl = ?,
                status = 'closed', exit_reason = ?
            WHERE id = ? AND status = 'open'
            """,
            (
                exit_time,
                exit_price,
                realized_pnl,
                reason,
                trade_id,
            ),
        )
        if cursor.rowcount != 1:
            return False
        closed_trade = dict(trade)
        closed_trade.update(
            {
                "exit_time": exit_time,
                "exit_price": exit_price,
                "realized_pnl": realized_pnl,
                "status": "closed",
                "exit_reason": reason,
            }
        )
        now = _now()
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_outbox (
                event_key, event_type, payload_json, status, created_at, updated_at
            ) VALUES (?, 'closed_trade', ?, 'pending', ?, ?)
            """,
            (
                f"closed_trade:{trade_id}",
                json.dumps(closed_trade),
                now,
                now,
            ),
        )
        connection.execute(
            "DELETE FROM position_marks WHERE trade_id = ?",
            (trade_id,),
        )
    return True


def trade_report() -> dict[str, Any]:
    initialize_store()
    with _connect() as connection:
        totals = connection.execute(
            """
            SELECT COUNT(*) AS trade_count,
                   SUM(CASE WHEN status = 'closed' THEN 1 ELSE 0 END) AS closed_count,
                   SUM(CASE WHEN status = 'closed' AND realized_pnl > 0 THEN 1 ELSE 0 END) AS wins,
                   SUM(CASE WHEN status = 'closed' AND realized_pnl <= 0 THEN 1 ELSE 0 END) AS losses,
                   COALESCE(SUM(realized_pnl), 0) AS realized_pnl
            FROM paper_trades
            """
        ).fetchone()
        trades = connection.execute(
            "SELECT * FROM paper_trades ORDER BY id DESC LIMIT 100"
        ).fetchall()
    result = dict(totals)
    result["open_positions"] = open_trades()
    result["trades"] = [dict(row) for row in trades]
    return result


def analytics_report(initial_capital: float = 100_000.0) -> dict[str, Any]:
    initialize_store()
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM paper_trades
            WHERE status = 'closed'
            ORDER BY exit_time, id
            """
        ).fetchall()
        snapshots = connection.execute(
            "SELECT * FROM equity_snapshots ORDER BY measured_at, id"
        ).fetchall()
    trades = [dict(row) for row in rows]
    equity_history = [dict(row) for row in snapshots]

    def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
        profits = [float(item["realized_pnl"] or 0) for item in items]
        wins = sum(value > 0 for value in profits)
        losses = sum(value <= 0 for value in profits)
        return {
            "trade_count": len(items),
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round(wins / len(items) * 100, 2) if items else 0.0,
            "realized_pnl": round(sum(profits), 2),
            "average_pnl": round(sum(profits) / len(items), 2) if items else 0.0,
        }

    grouped: dict[str, list[dict[str, Any]]] = {}
    for trade in trades:
        grouped.setdefault(str(trade["strategy"]), []).append(trade)
    by_strategy = {
        key: summarize(items)
        for key, items in sorted(grouped.items())
    }

    grouped_by_symbol: dict[str, list[dict[str, Any]]] = {}
    for trade in trades:
        grouped_by_symbol.setdefault(str(trade["symbol"]), []).append(trade)
    by_symbol = {
        key: summarize(items)
        for key, items in sorted(grouped_by_symbol.items())
    }

    equity = initial_capital
    peak = initial_capital
    max_drawdown = 0.0
    for trade in trades:
        equity += float(trade["realized_pnl"] or 0)
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak - equity)
    mtm_peak = initial_capital
    max_mtm_drawdown = 0.0
    for snapshot in equity_history:
        if snapshot["unmarked_positions"]:
            continue
        snapshot_equity = float(snapshot["equity"])
        mtm_peak = max(mtm_peak, snapshot_equity)
        max_mtm_drawdown = max(max_mtm_drawdown, mtm_peak - snapshot_equity)
    positive = sum(
        float(trade["realized_pnl"] or 0)
        for trade in trades
        if float(trade["realized_pnl"] or 0) > 0
    )
    negative = abs(
        sum(
            float(trade["realized_pnl"] or 0)
            for trade in trades
            if float(trade["realized_pnl"] or 0) < 0
        )
    )
    latest_snapshot = equity_history[-1] if equity_history else None
    open_positions = open_trades()
    realized_pnl = float(
        sum(float(trade["realized_pnl"] or 0) for trade in trades)
    )
    return {
        **summarize(trades),
        "initial_capital": initial_capital,
        "ending_equity": round(
            initial_capital
            + sum(float(trade["realized_pnl"] or 0) for trade in trades),
            2,
        ),
        "max_drawdown": round(max_drawdown, 2),
        "max_drawdown_pct": round(max_drawdown / initial_capital * 100, 2)
        if initial_capital > 0
        else 0.0,
        "max_drawdown_realized": round(max_drawdown, 2),
        "max_drawdown_mark_to_market": round(max_mtm_drawdown, 2),
        "current_equity": (
            round(float(latest_snapshot["equity"]), 2)
            if latest_snapshot is not None
            and not latest_snapshot["unmarked_positions"]
            else None
        ),
        "current_realized_pnl": round(realized_pnl, 2),
        "current_unrealized_pnl": (
            round(float(latest_snapshot["unrealized_pnl"]), 2)
            if latest_snapshot is not None
            and not latest_snapshot["unmarked_positions"]
            else None
        ),
        "current_open_risk": (
            round(float(latest_snapshot["open_risk"]), 2)
            if latest_snapshot is not None
            and not latest_snapshot["unmarked_positions"]
            else None
        ),
        "current_open_positions": (
            int(latest_snapshot["open_positions"])
            if latest_snapshot is not None
            else len(open_positions)
        ),
        "unmarked_positions": (
            int(latest_snapshot["unmarked_positions"])
            if latest_snapshot is not None
            else len(open_positions)
        ),
        "equity_snapshot_at": (
            latest_snapshot["measured_at"] if latest_snapshot is not None else None
        ),
        "profit_factor": round(positive / negative, 2) if negative else None,
        "by_strategy": by_strategy,
        "by_symbol": by_symbol,
        "trades": trades,
    }


def export_trades_csv() -> str:
    report = analytics_report()
    fields = [
        "id",
        "session_date",
        "symbol",
        "strategy",
        "entry_time",
        "entry_price",
        "quantity",
        "stop_price",
        "target_price",
        "exit_time",
        "exit_price",
        "realized_pnl",
        "status",
        "exit_reason",
    ]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(report["trades"])
    return output.getvalue()


def save_daily_learning(
    run_id: int,
    session_date: str,
    content: str,
) -> None:
    now = _now()
    metadata = {"run_id": run_id, "session_date": session_date}
    payload = {
        "content": content,
        "metadata": {
            "run_id": str(run_id),
            "session_date": session_date,
        },
    }
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            INSERT INTO learning_notes (created_at, category, content, metadata_json)
            VALUES (?, 'daily_paper_session', ?, ?)
            """,
            (now, content, json.dumps(metadata)),
        )
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_outbox (
                event_key, event_type, payload_json, status, created_at, updated_at
            ) VALUES (?, 'daily_learning', ?, 'pending', ?, ?)
            """,
            (f"daily_learning:{run_id}", json.dumps(payload), now, now),
        )


def claim_memory_outbox(limit: int = 20, stale_after_minutes: int = 5) -> list[dict[str, Any]]:
    if limit < 1:
        raise ValueError("limit must be positive.")
    if stale_after_minutes < 1:
        raise ValueError("stale_after_minutes must be positive.")
    now = datetime.now(timezone.utc)
    now_text = now.isoformat()
    stale_before = (now - timedelta(minutes=stale_after_minutes)).isoformat()
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            """
            UPDATE memory_outbox
            SET status = 'pending', updated_at = ?
            WHERE status = 'processing' AND updated_at < ?
            """,
            (now_text, stale_before),
        )
        rows = connection.execute(
            """
            SELECT * FROM memory_outbox
            WHERE status = 'pending'
            ORDER BY id
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        for row in rows:
            connection.execute(
                """
                UPDATE memory_outbox
                SET status = 'processing', attempts = attempts + 1, updated_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (now_text, row["id"]),
            )
        results = []
        for row in rows:
            event = dict(row)
            event["status"] = "processing"
            event["attempts"] += 1
            event["payload"] = json.loads(event.pop("payload_json"))
            results.append(event)
    return results


def enqueue_memory_event(
    event_key: str,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    now = _now()
    with _connect() as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO memory_outbox (
                event_key, event_type, payload_json, status, created_at, updated_at
            ) VALUES (?, ?, ?, 'pending', ?, ?)
            """,
            (event_key, event_type, json.dumps(payload), now, now),
        )


def complete_memory_event(event_id: int) -> None:
    with _connect() as connection:
        connection.execute(
            """
            UPDATE memory_outbox
            SET status = 'done', last_error = NULL, updated_at = ?
            WHERE id = ? AND status = 'processing'
            """,
            (_now(), event_id),
        )


def retry_memory_event(event_id: int, error: str) -> None:
    with _connect() as connection:
        connection.execute(
            """
            UPDATE memory_outbox
            SET status = 'pending', last_error = ?, updated_at = ?
            WHERE id = ? AND status = 'processing'
            """,
            (error[:1000], _now(), event_id),
        )


def list_learning_notes(limit: int = 20) -> list[dict[str, Any]]:
    initialize_store()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT * FROM learning_notes ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        item["metadata"] = json.loads(item.pop("metadata_json"))
        results.append(item)
    return results


def save_research_item(
    url: str,
    kind: str,
    title: str,
    summary: str,
    published_at: str | None,
) -> None:
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO research_items (url, kind, title, summary, published_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET
                kind = excluded.kind,
                title = excluded.title,
                summary = excluded.summary,
                published_at = excluded.published_at
            """,
            (url, kind, title, summary, published_at, _now()),
        )


def list_research_items(limit: int = 30) -> list[dict[str, Any]]:
    initialize_store()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT * FROM research_items ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def create_proposal(
    title: str,
    rationale: str,
    evidence: str,
    parameters: dict[str, Any],
) -> int:
    with _connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO strategy_proposals (
                created_at, title, rationale, evidence, parameters_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (_now(), title, rationale, evidence, json.dumps(parameters)),
        )
        return int(cursor.lastrowid)


def list_proposals() -> list[dict[str, Any]]:
    initialize_store()
    with _connect() as connection:
        rows = connection.execute(
            "SELECT * FROM strategy_proposals ORDER BY id DESC"
        ).fetchall()
    proposals = []
    for row in rows:
        proposal = dict(row)
        proposal["parameters"] = json.loads(proposal.pop("parameters_json"))
        proposals.append(proposal)
    return proposals


def decide_proposal(proposal_id: int, decision: str) -> None:
    if decision not in {"approved", "rejected"}:
        raise ValueError("Proposal decision must be 'approved' or 'rejected'.")
    with _connect() as connection:
        cursor = connection.execute(
            "UPDATE strategy_proposals SET status = ? WHERE id = ? AND status = 'pending'",
            (decision, proposal_id),
        )
        if cursor.rowcount != 1:
            raise ValueError(f"Pending proposal {proposal_id} was not found.")


def approved_strategy_settings() -> dict[str, float]:
    initialize_store()
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT parameters_json FROM strategy_proposals
            WHERE status = 'approved'
            ORDER BY id DESC
            """
        ).fetchall()
    bounds = {
        "target_r_multiple": (1.0, 3.0, 2.0),
        "min_relative_volume": (1.0, 3.0, 1.5),
        "min_absolute_move_pct": (1.0, 5.0, 2.0),
        "vwap_max_extension_pct": (0.1, 1.5, 1.0),
    }
    settings = {key: values[2] for key, values in bounds.items()}
    resolved: set[str] = set()
    for row in rows:
        try:
            parameters = json.loads(row["parameters_json"])
        except (TypeError, ValueError):
            continue
        for key, value in parameters.items():
            if key not in bounds or key in resolved:
                continue
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue
            lower, upper, _ = bounds[key]
            if lower <= numeric_value <= upper:
                settings[key] = numeric_value
                resolved.add(key)
    return settings
