import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database" / "fraudshield.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        DB_PATH,
        timeout=10
    )

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    with closing(get_connection()) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                transaction_type TEXT NOT NULL,
                amount REAL NOT NULL,
                fraud_score REAL NOT NULL,
                predicted_class TEXT NOT NULL,
                risk_score INTEGER NOT NULL,
                decision TEXT NOT NULL,
                assessment_json TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_transactions_decision
            ON transactions(decision)
        """)

        connection.commit()


def save_transaction(assessment):
    initialize_database()

    if hasattr(assessment, "to_dict"):
        assessment = assessment.to_dict()

    transaction = assessment["transaction"]
    prediction = assessment["prediction"]

    created_at = datetime.now(timezone.utc).isoformat()

    payload = json.dumps(
        assessment,
        allow_nan=False
    )

    with closing(get_connection()) as connection:

        cursor = connection.execute("""
            INSERT INTO transactions (
                transaction_id,
                created_at,
                transaction_type,
                amount,
                fraud_score,
                predicted_class,
                risk_score,
                decision,
                assessment_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(transaction_id) DO NOTHING
        """, (
            assessment["transaction_id"],
            created_at,
            transaction["type"],
            transaction["amount"],
            prediction["fraud_score"],
            prediction["predicted_class"],
            assessment["risk_score"],
            assessment["decision"],
            payload
        ))

        inserted = cursor.rowcount == 1

        connection.commit()

    return inserted


def get_transaction(transaction_id):
    initialize_database()

    with closing(get_connection()) as connection:

        row = connection.execute("""
            SELECT *
            FROM transactions
            WHERE transaction_id = ?
        """, (transaction_id,)).fetchone()

    if row is None:
        return None

    result = dict(row)

    result["assessment"] = json.loads(
        result.pop("assessment_json")
    )

    return result


def get_recent_transactions(limit=100):
    initialize_database()

    limit = max(1, min(int(limit), 1000))

    with closing(get_connection()) as connection:

        rows = connection.execute("""
            SELECT
                transaction_id,
                created_at,
                transaction_type,
                amount,
                fraud_score,
                predicted_class,
                risk_score,
                decision
            FROM transactions
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


def get_dashboard_statistics():
    initialize_database()

    with closing(get_connection()) as connection:

        row = connection.execute("""
            SELECT
                COUNT(*) AS total_transactions,

                COALESCE(SUM(
                    CASE WHEN decision = 'ALLOW'
                    THEN 1 ELSE 0 END
                ), 0) AS allowed_transactions,

                COALESCE(SUM(
                    CASE WHEN decision = 'REVIEW'
                    THEN 1 ELSE 0 END
                ), 0) AS review_transactions,

                COALESCE(SUM(
                    CASE WHEN decision = 'BLOCK'
                    THEN 1 ELSE 0 END
                ), 0) AS blocked_transactions,

                COALESCE(SUM(
                    CASE WHEN predicted_class = 'FRAUD'
                    THEN 1 ELSE 0 END
                ), 0) AS model_flagged_transactions,

                COALESCE(SUM(amount), 0)
                    AS total_transaction_amount,

                COALESCE(AVG(risk_score), 0)
                    AS average_risk_score

            FROM transactions
        """).fetchone()

    result = dict(row)

    result["average_risk_score"] = round(
        result["average_risk_score"], 2
    )

    result["simulated_data"] = True
    result["production_ready"] = False

    return result


def main():
    initialize_database()

    print("=" * 65)
    print("FRAUDSHIELD AI 2.0 - SQLITE DATABASE")
    print("=" * 65)

    print("Database location:", DB_PATH)
    print("Database exists:", DB_PATH.exists())

    print("\nDashboard statistics:")

    print(json.dumps(
        get_dashboard_statistics(),
        indent=4
    ))

    print("\nSUCCESS: DATABASE INITIALIZED!")


if __name__ == "__main__":
    main()