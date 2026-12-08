import csv
import logging
from pathlib import Path
import sys
from flask import Flask, abort, jsonify, request
from werkzeug.exceptions import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import load_config, project_dir

config = load_config("collector")
app = Flask(__name__)
app.json.ensure_ascii = False

log_file = project_dir / config["log_file"]
log_file.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=log_file, level=logging.INFO, format="%(asctime)s %(message)s")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/batch")
def batch():
    try:
        offset = int(request.args.get("offset", 0))
        limit = int(request.args.get("limit", config["batch_size"]))
    except ValueError:          
        abort(400, "offset и limit должны быть целыми числами.")
    
    if offset < 0 or limit < 1: 
        abort(400, "Начальная строка должна быть неотрицательной, размер порции — положительным.")
    
    with (project_dir / config["dataset"]).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter=";"))
    records = []
    
    for index in range(offset, min(offset + limit, len(rows))):
        wine = {key: float(value) for key, value in rows[index].items()}
        wine["source_id"] = index + 1
        records.append(wine)
    logging.info("offset=%s limit=%s returned=%s", offset, limit, len(records))
    return jsonify(records=records, total=len(rows), next_offset=offset + len(records))


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@app.errorhandler(OSError)
def file_error(error):
    app.logger.exception("Ошибка чтения датасета")
    return jsonify(error="Не удалось прочитать датасет. Проверьте путь в config.json."), 500


if __name__ == "__main__":
    app.run(host=config["host"], port=config["port"], load_dotenv=False)
