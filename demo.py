import json
import os
from pathlib import Path
import sys

import requests

project_dir = Path(__file__).resolve().parent
config = json.loads((project_dir / "master/config.json").read_text(encoding="utf-8"))
master_url = os.getenv("MASTER_URL", f"http://localhost:{config['port']}")


def call(method, path, data=None):
    response = requests.request(method, master_url + path, json=data, timeout=config["timeout"])
    result = response.json()
    print(path, json.dumps(result, ensure_ascii=False, indent=2), sep="\n")
    response.raise_for_status()
    return result


try:
    if any(status != "ok" for status in call("GET", "/status").values()):
        raise SystemExit("Не все сервисы доступны.")
    call("POST", "/collect", {"offset": 0, "limit": config["batch_size"]})
    records = call("GET", "/data")["preview"]
    if call("GET", "/summary")["status"] == "not_created":
        call("POST", "/model")
    call("POST", "/train")
    call("POST", "/predict", records[0])
except requests.RequestException as error:
    print(f"Ошибка запроса: {error}", file=sys.stderr)
    raise SystemExit(1)
