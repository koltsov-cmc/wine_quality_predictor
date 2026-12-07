import json
from pathlib import Path
import signal
import subprocess
import sys
import time

project_dir = Path(__file__).resolve().parent
config = json.loads((project_dir / "visualization/config.json").read_text(encoding="utf-8"))
processes = []
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

try:
    for service in ["collector", "storage", "ml", "master", "visualization"]:
        processes.append(subprocess.Popen([sys.executable, str(project_dir / service / "app.py")], cwd=project_dir))
    print(f"Откройте http://localhost:{config['port']}. Для остановки нажмите Ctrl+C.", flush=True)
    while all(process.poll() is None for process in processes):
        time.sleep(0.2)
    raise SystemExit(next(process.returncode for process in processes if process.returncode is not None) or 1)
except KeyboardInterrupt:
    pass
finally:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
