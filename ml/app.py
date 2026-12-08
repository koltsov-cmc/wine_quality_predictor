import json
import math
from pathlib import Path
import sys

import joblib
import requests
from catboost import CatBoostRegressor
from flask import Flask, abort, jsonify, request
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from werkzeug.exceptions import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import load_config, project_dir, service_url

config = load_config("ml")
app = Flask(__name__)
app.json.ensure_ascii = False
storage_url = service_url("storage")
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
    x = [[record[field] for field in config["features"]] for record in records]
    y = [record["quality"] for record in records]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=config["test_size"], random_state=config["random_state"])
    return records, x_train, x_test, y_train, y_test


def save_processed(records, scaler=None):
    if scaler is not None:
        x = [[record[field] for field in config["features"]] for record in records]
        records = [dict(zip(config["features"], values), quality=record["quality"], source_id=record["source_id"]) for record, values in zip(records, scaler.transform(x).tolist())]
    call_storage("PUT", "processed", {"records": records})


def describe_model(model):
    estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    fields = ["iterations", "depth", "learning_rate"] if isinstance(estimator, CatBoostRegressor) else ["n_estimators", "max_depth"]
    parameters = estimator.get_params()
    return dict({field: parameters[field] for field in fields}, model=type(estimator).__name__, normalize=isinstance(model, Pipeline))


def save_model(model, summary):
    joblib.dump(model, model_file)
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/model")
def create_model():
    data = request.get_json() if request.data else {}
    if not isinstance(data, dict):
        abort(400, "Тело запроса должно быть JSON-объектом.")
    name = data.get("model", config["model"])
    normalize = data.get("normalize", config["normalize"])
    if name not in ["random_forest", "catboost"] or not isinstance(normalize, bool):
        abort(400, "Выберите random_forest или catboost и передайте normalize как true или false.")
    if name == "catboost":
        model = CatBoostRegressor(**config["catboost"], random_seed=config["random_state"], verbose=False, allow_writing_files=False, allow_const_label=True)
    else:
        model = RandomForestRegressor(n_estimators=config["n_estimators"], max_depth=config["max_depth"], random_state=config["random_state"])
    if normalize:
        model = Pipeline([("scaler", MinMaxScaler(clip=True)), ("model", model)])
    summary = dict(describe_model(model), status="created")
    save_model(model, summary)
    return jsonify(summary), 201


@app.post("/prepare")
def prepare():
    records, x_train, *_ = prepare_records()
    normalize = isinstance(joblib.load(model_file), Pipeline) if model_file.exists() else config["normalize"]
    save_processed(records, MinMaxScaler(clip=True).fit(x_train) if normalize else None)
    return jsonify(prepared=len(records))


@app.post("/train")
def train():
    if not model_file.exists():
        abort(400, "Сначала создайте модель.")
    records, x_train, x_test, y_train, y_test = prepare_records()
    model = joblib.load(model_file)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    importances = estimator.feature_importances_.tolist()
    total_importance = sum(importances)
    summary = {
        **describe_model(model),
        "status": "trained",
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "mae": round(mean_absolute_error(y_test, predictions), 4),
        "r2": round(r2_score(y_test, predictions), 4),
        "baseline_mae": round(mean_absolute_error(y_test, [sum(y_train) / len(y_train)] * len(y_test)), 4),
        "feature_importance": dict(zip(config["features"], [value / total_importance if total_importance else 0 for value in importances]))
    }
    save_processed(records, model.steps[0][1] if isinstance(model, Pipeline) else None)
    save_model(model, summary)
    return jsonify(summary)


@app.get("/summary")
def summary():
    if not summary_file.exists():
        return jsonify(status="not_created", model="CatBoostRegressor" if config["model"] == "catboost" else "RandomForestRegressor", normalize=config["normalize"])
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
    app.run(host=config["host"], port=config["port"], load_dotenv=False)
