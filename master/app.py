from pathlib import Path
import sys

import requests
from flask import Flask, abort, jsonify, request
from werkzeug.exceptions import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import load_config, service_url

config = load_config("master")
app = Flask(__name__)
app.json.ensure_ascii = False
services = {name: service_url(name) for name in ["collector", "storage", "ml"]}


def call_service(name, method, path, data=None, params=None, timeout=None):
    response = requests.request(method, services[name] + path, json=data, params=params, timeout=timeout or config["timeout"])
    response.raise_for_status()
    return response.json()


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.get("/status")
def status():
    result = {"master": "ok"}
    for name in services:
        try:
            call_service(name, "GET", "/health", timeout=config["status_timeout"])
            result[name] = "ok"
        except requests.RequestException:
            result[name] = "unavailable"
    return jsonify(result)


@app.post("/collect")
def collect():
    data = request.get_json()
    if not isinstance(data, dict):
        abort(400, "Тело запроса должно быть JSON-объектом.")
    offset = data.get("offset", 0)
    limit = data.get("limit", config["batch_size"])
    if type(offset) is not int or type(limit) is not int or offset < 0 or limit < 1:
        abort(400, "offset должен быть целым неотрицательным числом, limit — целым положительным.")
    batch = call_service("collector", "GET", "/batch", params={"offset": offset, "limit": limit})
    saved = call_service("storage", "PUT", "/records", {"records": batch["records"]}, params={"kind": "raw"})["saved"]
    return jsonify(saved=saved, total=batch["total"], next_offset=batch["next_offset"])


@app.get("/data")
def data():
    records = call_service("storage", "GET", "/records", params={"kind": "raw"})["records"]
    distribution = {}
    for record in records:
        quality = str(int(record["quality"]))
        distribution[quality] = distribution.get(quality, 0) + 1
    average = sum(record["quality"] for record in records) / len(records) if records else None
    return jsonify(count=len(records), average_quality=round(average, 2) if average is not None else None, distribution=distribution, preview=records[:10])


@app.post("/model")
def create_model():
    data = request.get_json() if request.data else {}
    if not isinstance(data, dict):
        abort(400, "Тело запроса должно быть JSON-объектом.")
    return jsonify(call_service("ml", "POST", "/model", data)), 201


@app.post("/prepare")
def prepare():
    return jsonify(call_service("ml", "POST", "/prepare"))


@app.post("/train")
def train():
    return jsonify(call_service("ml", "POST", "/train"))


@app.get("/summary")
def summary():
    return jsonify(call_service("ml", "GET", "/summary"))


@app.post("/predict")
def predict():
    data = request.get_json()
    if not isinstance(data, dict):
        abort(400, "Тело запроса должно быть JSON-объектом.")
    return jsonify(call_service("ml", "POST", "/predict", data))


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.description), error.code


@app.errorhandler(ValueError)
@app.errorhandler(TypeError)
@app.errorhandler(KeyError)
@app.errorhandler(OverflowError)
def input_error(error):
    return jsonify(error="Проверьте поля запроса и числовые значения."), 400


@app.errorhandler(requests.RequestException)
def service_error(error):
    if error.response is not None:
        return error.response.content, error.response.status_code, {"Content-Type": "application/json"}
    return jsonify(error="Сервис недоступен. Проверьте запуск Collector, Storage и ML."), 503


@app.errorhandler(Exception)
def internal_error(error):
    app.logger.exception("Ошибка Web Master")
    return jsonify(error="Ошибка Web Master. Подробности в журнале сервиса."), 500


if __name__ == "__main__":
    app.run(host=config["host"], port=config["port"], load_dotenv=False)
