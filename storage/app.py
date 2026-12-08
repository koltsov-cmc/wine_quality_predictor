import json
import math
import sqlite3
from pathlib import Path
import sys

from flask import Flask, abort, jsonify, request
from werkzeug.exceptions import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import load_config, project_dir

config = load_config("storage")
app = Flask(__name__)
app.json.ensure_ascii = False

database_file = project_dir / config["database"]
database_file.parent.mkdir(parents=True, exist_ok=True)
with sqlite3.connect(database_file) as database:
    database.execute("CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY, kind TEXT, source_id INTEGER, data TEXT, UNIQUE(kind, source_id))")


def get_kind():
    kind = request.args.get("kind", "raw")
    if kind not in ["raw", "processed"]:
        abort(400, "kind должен быть raw или processed.")
    return kind


def validate_wine(record):
    wine = {field: float(record[field]) for field in config["features"] + ["quality"]}
    if any(not math.isfinite(value) or value < 0 for value in wine.values()):
        abort(400, "Значения должны быть конечными неотрицательными числами.")
    if wine["quality"] > 10 or not wine["quality"].is_integer():
        abort(400, "quality должен быть целым числом от 0 до 10.")
    return wine


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/records")
def read_records():
    kind = get_kind()
    with sqlite3.connect(database_file) as database:
        rows = database.execute("SELECT id, source_id, data FROM records WHERE kind = ? ORDER BY source_id", (kind,)).fetchall()
    return jsonify(records=[dict(json.loads(data), id=record_id, source_id=source_id) for record_id, source_id, data in rows])


@app.post("/records")
@app.put("/records")
def create_records():
    kind = get_kind()
    records = request.get_json()["records"]
    if not isinstance(records, list) or (not records and request.method == "POST"):
        abort(400, "Передайте список records, непустой для POST.")
    with sqlite3.connect(database_file) as database:
        if request.method == "PUT":
            database.execute("DELETE FROM records WHERE kind = ?", (kind,))
            if kind == "raw":
                database.execute("DELETE FROM records WHERE kind = 'processed'")
        for record in records:
            wine = validate_wine(record)
            source_id = int(record["source_id"])
            if source_id < 1 or float(record["source_id"]) != source_id:
                abort(400, "source_id должен быть целым положительным числом.")
            database.execute("INSERT INTO records (kind, source_id, data) VALUES (?, ?, ?) ON CONFLICT(kind, source_id) DO UPDATE SET data = excluded.data", (kind, source_id, json.dumps(wine)))
    return jsonify(saved=len(records)), 201


@app.get("/records/<int:record_id>")
def read_record(record_id):
    with sqlite3.connect(database_file) as database:
        row = database.execute("SELECT kind, source_id, data FROM records WHERE id = ?", (record_id,)).fetchone()
    if row is None:
        abort(404, "Запись не найдена.")
    return jsonify(dict(json.loads(row[2]), id=record_id, kind=row[0], source_id=row[1]))


@app.put("/records/<int:record_id>")
def update_record(record_id):
    wine = validate_wine(request.get_json())
    with sqlite3.connect(database_file) as database:
        cursor = database.execute("UPDATE records SET data = ? WHERE id = ?", (json.dumps(wine), record_id))
        if cursor.rowcount == 0:
            abort(404, "Запись не найдена.")
    return jsonify(updated=record_id)


@app.delete("/records/<int:record_id>")
def delete_record(record_id):
    with sqlite3.connect(database_file) as database:
        cursor = database.execute("DELETE FROM records WHERE id = ?", (record_id,))
        if cursor.rowcount == 0:
            abort(404, "Запись не найдена.")
    return jsonify(deleted=record_id)


@app.delete("/records")
def delete_records():
    kind = get_kind()
    with sqlite3.connect(database_file) as database:
        cursor = database.execute("DELETE FROM records WHERE kind = ?", (kind,))
    return jsonify(deleted=cursor.rowcount)


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@app.errorhandler(ValueError)
@app.errorhandler(TypeError)
@app.errorhandler(KeyError)
@app.errorhandler(OverflowError)
def input_error(error):
    return jsonify(error="Проверьте поля запроса и числовые значения."), 400


@app.errorhandler(sqlite3.Error)
def database_error(error):
    app.logger.exception("Ошибка SQLite")
    return jsonify(error="Ошибка базы данных. Подробности в журнале сервиса."), 500


if __name__ == "__main__":
    app.run(host=config["host"], port=config["port"], load_dotenv=False)
