import json
import os
from pathlib import Path

import requests
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

project_dir = Path(__file__).resolve().parent.parent
config = json.loads((project_dir / "visualization/config.json").read_text(encoding="utf-8"))
app = Flask(__name__)
app.json.ensure_ascii = False
master_url = os.getenv("MASTER_URL", config["master_url"])


def call_master(method, path, data=None):
    response = requests.request(method, master_url + path, json=data, timeout=config["timeout"])
    response.raise_for_status()
    return response.json()


def error_message(error):
    message = "Сервис недоступен. Проверьте запуск системы."
    if error.response is not None:
        try:
            message = error.response.json().get("error", message)
        except (ValueError, AttributeError):
            pass
    return message


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.route("/", methods=["GET", "POST"])
def index():
    message = error = prediction = None
    offset = request.form.get("offset", "0")
    limit = request.form.get("limit", str(config["batch_size"]))
    values = {field: details["value"] for field, details in config["features"].items()}
    try:
        if request.method == "POST":
            action = request.form["action"]
            if action == "collect":
                result = call_master("POST", "/collect", {"offset": int(offset), "limit": int(limit)})
                offset = str(result["next_offset"])
                message = f"Сохранено строк: {result['saved']}. Следующая начальная строка: {offset}."
            elif action == "model":
                call_master("POST", "/model")
                message = "Модель создана. Теперь её можно обучить."
            elif action == "train":
                call_master("POST", "/train")
                message = "Модель обучена. Результаты показаны ниже."
            elif action == "predict":
                values = {field: request.form.get(field, "") for field in config["features"]}
                prediction = call_master("POST", "/predict", values)["quality"]
            elif action != "data":
                raise ValueError(action)
    except requests.RequestException as exception:
        error = error_message(exception)
    except (ValueError, KeyError):
        error = "Проверьте введённые значения."
    results = {}
    for path in ["status", "data", "summary"]:
        try:
            results[path] = call_master("GET", "/" + path)
        except requests.RequestException as exception:
            results[path] = {}
            error = error or error_message(exception)
    return render_template("index.html", config=config, values=values, offset=offset, limit=limit, message=message, error=error, prediction=prediction, services=results["status"], data=results["data"], summary=results["summary"])


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@app.errorhandler(Exception)
def internal_error(error):
    app.logger.exception("Ошибка Visualization")
    return jsonify(error="Ошибка интерфейса. Подробности в журнале сервиса."), 500


if __name__ == "__main__":
    app.run(host=config["host"], port=config["port"])
