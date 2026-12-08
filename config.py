from configparser import ConfigParser
import json
import os
from pathlib import Path

project_dir = Path(__file__).resolve().parent
ports = ConfigParser(interpolation=None)
ports.read_string("[ports]\n" + (project_dir / ".env").read_text(encoding="utf-8"))


def get_port(service):
    name = service.upper() + "_PORT"
    port = int(os.getenv(name, ports["ports"][name]))
    if not 1 <= port <= 65535:
        raise ValueError(f"{name} должен быть от 1 до 65535.")
    return port


def load_config(service):
    config = json.loads((project_dir / service / "config.json").read_text(encoding="utf-8"))
    config["port"] = get_port(service)
    return config


def service_url(service):
    return os.getenv(service.upper() + "_URL", f"http://localhost:{get_port(service)}")
