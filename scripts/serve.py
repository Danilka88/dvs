"""Надёжный запуск сервера в фоне: start / stop / status."""
from __future__ import annotations

import os
import signal
import sys
import time
from contextlib import suppress

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PID_FILE = os.path.join(ROOT, "logs", "server.pid")
LOG_FILE = os.path.join(ROOT, "logs", "server.log")
PYTHON = os.path.join(ROOT, ".venv", "bin", "python")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start() -> None:
    if os.path.exists(PID_FILE):
        try:
            pid = int(open(PID_FILE).read().strip())
        except ValueError:
            pid = 0
        if pid and alive(pid):
            print(f"уже запущен: {pid}")
            return
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    pid = os.fork()
    if pid > 0:
        time.sleep(1.0)
        print(f"запущен: {pid}")
        return
    os.setsid()
    pid = os.fork()
    if pid > 0:
        os._exit(0)
    os.chdir(ROOT)
    fd = os.open(LOG_FILE, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    with open(PID_FILE, "w") as fh:
        fh.write(str(os.getpid()))
    os.execv(PYTHON, [PYTHON, "-m", "uvicorn", "app.main:app",
                      "--host", "127.0.0.1", "--port", "8000"])


def stop() -> None:
    try:
        pid = int(open(PID_FILE).read().strip())
    except (OSError, ValueError):
        print("не запущен")
        return
    if alive(pid):
        os.kill(pid, signal.SIGTERM)
        time.sleep(1)
        print(f"остановлен: {pid}")
    else:
        print("процесс уже завершён")
    with suppress(OSError):
        os.remove(PID_FILE)


def status() -> None:
    try:
        pid = int(open(PID_FILE).read().strip())
        print(("работает: " if alive(pid) else "не работает: ") + str(pid))
    except (OSError, ValueError):
        print("не запущен")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"start": start, "stop": stop, "status": status}.get(command, status)()
