import json
import math
import os
from pathlib import Path

import joblib
import requests
from flask import Flask, abort, jsonify, request
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from werkzeug.exceptions import HTTPException

project_dir = Path(__file__).resolve().parent.parent
config = json.loads((project_dir / "ml/config.json").read_text(encoding="utf-8"))
app = Flask(__name__)
app.json.ensure_ascii = False
storage_url = os.getenv("STORAGE_URL", config["storage_url"])
model_file = project_dir / config["model_file"]
summary_file = project_dir / config["summary_file"]
model_file.parent.mkdir(parents=True, exist_ok=True)
summary_file.parent.mkdir(parents=True, exist_ok=True)


def call_storage(method, kind, data=None):
    response = requests.request(method, storage_url + "/records", params={"kind": kind}, json=data, timeout=config["timeout"])
    response.raise_for_status()
    return response.json()


def validate_wine(record, with_quality=True):
    fields = config["features"] + ["quality"] if with_quality else config["features"]
    wine = {field: float(record[field]) for field in fields}
    if any(not math.isfinite(value) or value < 0 for value in wine.values()):
        abort(400, "Значения должны быть конечными неотрицательными числами.")
    if with_quality and (wine["quality"] > 10 or not wine["quality"].is_integer()):
        abort(400, "quality должен быть целым числом от 0 до 10.")
    return wine


def prepare_records():
    records = call_storage("GET", "raw")["records"]
    unique = {}
    for record in records:
        wine = validate_wine(record)
        key = tuple(wine.values())
        if key not in unique:
            unique[key] = dict(wine, source_id=record["source_id"])
    records = list(unique.values())
    if len(records) < config["min_samples"]:
        abort(400, f"Для обучения загрузите не менее {config['min_samples']} уникальных записей.")
    call_storage("DELETE", "processed")
    call_storage("POST", "processed", {"records": records})
    return records


def save_model(model, summary):
    joblib.dump(model, model_file)
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/model")
def create_model():
    if model_file.exists():
        abort(409, "Модель уже создана. Для повторного обучения используйте /train.")
    model = RandomForestRegressor(n_estimators=config["n_estimators"], max_depth=config["max_depth"], random_state=config["random_state"])
    summary = {"status": "created", "model": "RandomForestRegressor", "n_estimators": model.n_estimators, "max_depth": model.max_depth}
    save_model(model, summary)
    return jsonify(summary), 201


@app.post("/prepare")
def prepare():
    return jsonify(prepared=len(prepare_records()))


@app.post("/train")
def train():
    if not model_file.exists():
        abort(400, "Сначала создайте модель.")
    records = prepare_records()
    x = [[record[field] for field in config["features"]] for record in records]
    y = [record["quality"] for record in records]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=config["test_size"], random_state=config["random_state"])
    model = joblib.load(model_file)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    summary = {
        "status": "trained",
        "model": "RandomForestRegressor",
        "n_estimators": model.n_estimators,
        "max_depth": model.max_depth,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "mae": round(mean_absolute_error(y_test, predictions), 4),
        "r2": round(r2_score(y_test, predictions), 4),
        "baseline_mae": round(mean_absolute_error(y_test, [sum(y_train) / len(y_train)] * len(y_test)), 4),
        "feature_importance": dict(zip(config["features"], model.feature_importances_.tolist()))
    }
    save_model(model, summary)
    return jsonify(summary)


@app.get("/summary")
def summary():
    if not summary_file.exists():
        return jsonify(status="not_created")
    return jsonify(json.loads(summary_file.read_text(encoding="utf-8")))


@app.post("/predict")
def predict():
    if not summary_file.exists() or json.loads(summary_file.read_text(encoding="utf-8"))["status"] != "trained":
        abort(400, "Сначала обучите модель.")
    wine = validate_wine(request.get_json(), with_quality=False)
    model = joblib.load(model_file)
    prediction = model.predict([[wine[field] for field in config["features"]]])[0]
    return jsonify(quality=round(float(prediction), 2))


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
def storage_error(error):
    if error.response is not None:
        return error.response.content, error.response.status_code, {"Content-Type": "application/json"}
    return jsonify(error="Storage недоступен. Проверьте запуск сервиса."), 503


@app.errorhandler(Exception)
def internal_error(error):
    app.logger.exception("Ошибка ML Service")
    return jsonify(error="Ошибка ML Service. Подробности в журнале сервиса."), 500


if __name__ == "__main__":
    app.run(host=config["host"], port=config["port"])
