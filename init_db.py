import re
import sqlite3
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "datasets"
DB_PATH = BASE_DIR / "mental_health.db"


# Identify SQL table definitions
CREATE_PATTERN = re.compile(
    r"^CREATE TABLE\s+(?:IF NOT EXISTS\s+)?"
    r"`?(\w+)`?\s*\((.*?)^\s*\)",
    re.MULTILINE | re.DOTALL | re.IGNORECASE
)

# Identify SQL INSERT statements
INSERT_PATTERN = re.compile(
    r"^INSERT\s+(?:IGNORE\s+)?INTO\s+"
    r"`?(\w+)`?\s*"
    r"(?:\(([^)]*)\))?\s*VALUES\s*",
    re.MULTILINE | re.IGNORECASE
)

# Match individual MySQL values
VALUE_PATTERN = re.compile(
    r"\s*('(?:\\[\s\S]|''|[^'\\])*'"
    r'|"(?:\\[\s\S]|""|[^"\\])*"'
    r"|[^,\s();]+)"
)


def decode_value(value):
    if value.upper() == "NULL":
        return None

    if value.startswith(("'", '"')):
        quote = value[0]
        text = value[1:-1]

        escapes = {
            "n": "\n",
            "r": "\r",
            "t": "\t",
            "b": "\b",
            "0": "\0",
            "Z": "\x1a"
        }

        pattern = r"\\([\s\S])|" + re.escape(quote * 2)

        def replace(match):
            if match.group(1) is None:
                return quote

            char = match.group(1)
            return escapes.get(char, char)

        return re.sub(pattern, replace, text)

    return value


def parse_rows(sql, position):
    while True:
        while position < len(sql) and sql[position].isspace():
            position += 1

        if position >= len(sql) or sql[position] != "(":
            raise ValueError("Expected SQL row")

        position += 1
        row = []

        while True:
            match = VALUE_PATTERN.match(sql, position)

            if not match:
                raise ValueError("Could not parse SQL value")

            row.append(decode_value(match.group(1)))
            position = match.end()

            while sql[position].isspace():
                position += 1

            if sql[position] == ",":
                position += 1
                continue

            if sql[position] == ")":
                position += 1
                break

            raise ValueError("Unexpected SQL separator")

        yield row

        while position < len(sql) and sql[position].isspace():
            position += 1

        if position < len(sql) and sql[position] == ",":
            position += 1
        else:
            break


def first_available(record, *keys):
    for key in keys:
        value = record.get(key)

        if value and str(value).strip():
            return str(value).strip()

    return ""


def extract_apps(file_path):
    sql = file_path.read_text(encoding="utf-8")
    schemas = {}

    for match in CREATE_PATTERN.finditer(sql):
        table = match.group(1).lower()

        columns = re.findall(
            r"^\s*`([^`]+)`\s+",
            match.group(2),
            re.MULTILINE
        )

        schemas[table] = [
            column.lower() for column in columns
        ]

    records = []

    for match in INSERT_PATTERN.finditer(sql):
        table = match.group(1).lower()

        # Import application information, not user reviews
        if "app_info" not in table or table.endswith("_reviews"):
            continue

        if match.group(2):
            columns = [
                col.strip().strip("`").lower()
                for col in match.group(2).split(",")
            ]
        else:
            columns = schemas.get(table, [])

        if not columns:
            raise ValueError(
                f"Missing column definitions for {table}"
            )

        for row in parse_rows(sql, match.end()):
            if len(row) != len(columns):
                raise ValueError(
                    f"Column mismatch in {table}"
                )

            record = dict(zip(columns, row))

            name = first_available(
                record, "app_name", "title", "name"
            )

            description = first_available(
                record, "app_description",
                "description", "gpt_description",
                "gpt_review_summary"
            )

            conditions = first_available(
                record, "conditions",
                "targeted_disorder", "conditions_gpt"
            )

            features = first_available(
                record, "treatment",
                "treatment_gpt", "app_pros"
            )

            price = first_available(
                record, "app_price", "app_costs",
                "price", "cost"
            )

            if name and description:
                records.append((
                    name,
                    description,
                    conditions,
                    features,
                    price,
                    file_path.name,
                    table
                ))

    return records


def initialize_database():
    files = sorted(DATA_DIR.glob("*.sql"))

    if not files:
        raise FileNotFoundError(
            f"No SQL files found in {DATA_DIR}"
        )

    all_records = []

    print("Starting database initialization\n")

    for file_path in files:
        print(f"Processing: {file_path.name}")

        records = extract_apps(file_path)
        all_records.extend(records)

        print(f"  App records extracted: {len(records)}")

    # Remove identical records
    all_records = list(dict.fromkeys(all_records))

    if not all_records:
        raise RuntimeError("No application records extracted.")

    # Build separately before replacing the database
    with tempfile.TemporaryDirectory(dir=BASE_DIR) as temp_dir:
        temp_db = Path(temp_dir) / "mental_health.db"
        conn = sqlite3.connect(temp_db)

        try:
            conn.execute("""
                CREATE TABLE app_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    app_name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    conditions TEXT,
                    features TEXT,
                    price TEXT,
                    source_file TEXT,
                    source_table TEXT
                )
            """)

            conn.executemany("""
                INSERT INTO app_records (
                    app_name,
                    description,
                    conditions,
                    features,
                    price,
                    source_file,
                    source_table
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, all_records)

            conn.commit()

            unique_names = conn.execute("""
                SELECT COUNT(DISTINCT LOWER(TRIM(app_name)))
                FROM app_records
            """).fetchone()[0]

        finally:
            conn.close()

        temp_db.replace(DB_PATH)

    print("\n--- DATABASE SUMMARY ---")
    print(f"SQL files processed: {len(files)}")
    print(f"Application records: {len(all_records)}")
    print(f"Distinct application names: {unique_names}")
    print(f"Database created: {DB_PATH}")


if __name__ == "__main__":
    initialize_database()