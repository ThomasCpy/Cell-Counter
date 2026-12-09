"""Background jobs that the interface polls"""

from __future__ import annotations

import threading
import time
import uuid


class Jobs:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._stops: dict[str, threading.Event] = {}

    def start(self, kind: str, work) -> str:
        """Run work(progress) in a thread; progress(done, total, **info) updates the state"""
        job = uuid.uuid4().hex[:12]
        stop = threading.Event()
        with self._lock:
            self._jobs[job] = {"kind": kind, "state": "running", "done": 0, "total": 0,
                               "info": {}, "started": time.time(), "seconds": 0.0}
            self._stops[job] = stop

        def progress(done: int, total: int, **info) -> None:
            with self._lock:
                entry = self._jobs[job]
                entry.update(done=done, total=total)
                entry["info"].update(info)

        progress.stop = stop

        def run() -> None:
            try:
                result = work(progress)
                if stop.is_set():
                    update = {"state": "stopped", "result": result}
                else:
                    update = {"state": "done", "result": result}
            except Exception as exc:
                update = {"state": "failed", "error": f"{type(exc).__name__}: {exc}"}
            with self._lock:
                entry = self._jobs[job]
                entry.update(update)
                entry["seconds"] = round(time.time() - entry["started"], 1)

        threading.Thread(target=run, daemon=True).start()
        return job

    def status(self, job: str) -> dict:
        with self._lock:
            found = self._jobs.get(job)
            if not found:
                return {"state": "unknown", "error": "Job not found."}
            out = dict(found)
            out["info"] = dict(found["info"])
            if out["state"] == "running":
                out["seconds"] = round(time.time() - out["started"], 1)
            return out

    def stop(self, job: str) -> dict:
        event = self._stops.get(job)
        if event is not None:
            event.set()
        return self.status(job)

    def running(self, kind: str | None = None) -> str:
        with self._lock:
            return next((j for j, e in self._jobs.items()
                         if e["state"] == "running" and (kind is None or e["kind"] == kind)), "")
