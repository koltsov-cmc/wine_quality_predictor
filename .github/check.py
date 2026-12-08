import json
import math
from pathlib import Path
import sys
import time

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import service_url

master_url = service_url("master")
visualization_url = service_url("visualization")


def call(method, path, data=None, status=200):
    response = requests.request(method, master_url + path, json=data, timeout=120)
    assert response.status_code == status, (path, response.status_code, response.text)
    return response.json()


for _ in range(60):
    try:
        response = requests.get(master_url + "/status", timeout=10)
        response.raise_for_status()
        if all(value == "ok" for value in response.json().values()):
            requests.get(visualization_url + "/health", timeout=3).raise_for_status()
            break
    except requests.RequestException:
        pass
    time.sleep(1)
else:
    raise RuntimeError("Services did not start")

batch = call("POST", "/collect", {"offset": 0, "limit": 10})
assert call("GET", "/data")["count"] == batch["saved"] == 10
call("POST", "/collect", {"offset": 3, "limit": 1})
data = call("GET", "/data")
assert data["count"] == 1 and data["preview"][0]["source_id"] == 4
call("POST", "/collect", {"offset": 0, "limit": batch["total"]})
data = call("GET", "/data")
assert data["count"] == batch["total"]
sample = data["preview"][0]
reports = []
for name, class_name in [("random_forest", "RandomForestRegressor"), ("catboost", "CatBoostRegressor")]:
    for normalize in [False, True]:
        form = {"action": "model", "model": name}
        if normalize:
            form["normalize"] = "on"
        page = requests.post(visualization_url + "/", data=form, timeout=120)
        assert page.status_code == 200 and class_name in page.text
        created = call("GET", "/summary")
        assert created["status"] == "created" and created["model"] == class_name and created["normalize"] == normalize
        call("POST", "/predict", sample, status=400)
        prepared = call("POST", "/prepare")["prepared"]
        summary = call("POST", "/train")
        assert summary["status"] == "trained" and summary["model"] == class_name and summary["normalize"] == normalize
        assert summary["train_rows"] + summary["test_rows"] == prepared
        assert all(math.isfinite(summary[field]) for field in ["mae", "r2", "baseline_mae"])
        assert abs(sum(summary["feature_importance"].values()) - 1) < 1e-6
        assert call("GET", "/summary") == summary
        prediction = call("POST", "/predict", sample)["quality"]
        assert math.isfinite(prediction) and 0 <= prediction <= 10
        page = requests.post(visualization_url + "/", data=dict(sample, action="predict"), timeout=120)
        assert page.status_code == 200 and "Прогноз качества" in page.text and class_name in page.text
        assert all(str(summary[field]) in page.text for field in ["mae", "r2", "baseline_mae"])
        assert "MAE прогноза средним" in page.text
        response = requests.get(service_url("storage") + "/records", params={"kind": "processed"}, timeout=120)
        response.raise_for_status()
        processed = response.json()["records"]
        assert len(processed) == prepared
        if normalize:
            assert all(0 <= row[field] <= 1 for row in processed for field in sample if field not in ["id", "source_id", "quality"])
        else:
            assert processed[0]["alcohol"] == sample["alcohol"]
        reports.append({"model": class_name, "normalize": normalize, "mae": summary["mae"], "r2": summary["r2"], "prediction": prediction})
call("POST", "/model", status=201)
assert call("GET", "/summary")["status"] == "created"
call("POST", "/predict", sample, status=400)
for invalid in [{"model": "wrong"}, {"normalize": "true"}, []]:
    call("POST", "/model", invalid, status=400)
print(json.dumps({"status": "ok", "records": data["count"], "models": reports}, ensure_ascii=False))
