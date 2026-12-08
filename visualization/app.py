from pathlib import Path
import sys

import requests
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import load_config, service_url

config = load_config("visualization")
app = Flask(__name__)
app.json.ensure_ascii = False
master_url = service_url("master")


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
    selected_model = request.form.get("model")
    normalize = "normalize" in request.form if request.form.get("action") == "model" else None
    try:
        if request.method == "POST":
            action = request.form["action"]
            if action == "collect":
                result = call_master("POST", "/collect", {"offset": int(offset), "limit": int(limit)})
                message = f"Набор данных заменён. Загружено строк: {result['saved']}."
            elif action == "model":
                call_master("POST", "/model", {"model": selected_model, "normalize": normalize})
                message = "Создана новая необученная модель. Теперь её можно обучить."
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
    summary = results["summary"]
    selected_model = selected_model or ("catboost" if summary.get("model") == "CatBoostRegressor" else "random_forest")
    normalize = normalize if normalize is not None else summary.get("normalize", False)
    return render_template("index.html", config=config, values=values, offset=offset, limit=limit, selected_model=selected_model, normalize=normalize, message=message, error=error, prediction=prediction, services=results["status"], data=results["data"], summary=summary)


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@app.errorhandler(Exception)
def internal_error(error):
    app.logger.exception("Ошибка Visualization")
    return jsonify(error="Ошибка интерфейса. Подробности в журнале сервиса."), 500


if __name__ == "__main__":
    app.run(host=config["host"], port=config["port"], load_dotenv=False)
