"""What happened: a JSON-lines log of every task, spoken line and fault, snapshots of the camera
when something goes wrong, and the day's statistics for the web page.

    logs/events-YYYY-MM-DD.jsonl    one JSON object per line
    logs/snapshots/*.jpg            the camera view at the moment of a fault / missed grip
"""
import json
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

MAX_SNAPSHOTS = 60


class History:
    def __init__(self, log_dir):
        self.dir = Path(log_dir)
        self.snap_dir = self.dir / "snapshots"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.today = time.strftime("%Y-%m-%d")
        self.records = self._load_today()
        self._open = {}

    # ------------------------------------------------------------- writing

    def _path(self):
        return self.dir / f"events-{time.strftime('%Y-%m-%d')}.jsonl"

    def _load_today(self):
        path = self._path()
        records = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    records.append(json.loads(line))
                except ValueError:
                    pass
        return records

    def event(self, kind, **fields):
        record = {"t": round(time.time(), 3), "time": time.strftime("%H:%M:%S"), "kind": kind, **fields}
        with self.lock:
            if time.strftime("%Y-%m-%d") != self.today:   # midnight: new file, fresh statistics
                self.today = time.strftime("%Y-%m-%d")
                self.records = []
            self.records.append(record)
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                with open(self._path(), "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            except OSError as exc:              # full disk, folder deleted, file locked: keep running
                print(f"[history] could not write the event log: {exc}")
        return record

    def task_started(self, task, item=None, source="web"):
        key = (task, item)
        self._open[key] = time.time()
        self.event("task_start", task=task, item=item, source=source)

    def task_finished(self, task, item=None, result="ok", reason=""):
        started = self._open.pop((task, item), None)
        seconds = round(time.time() - started, 1) if started else None
        self.event("task_end", task=task, item=item, result=result, reason=reason, seconds=seconds)

    def snapshot(self, frame, tag="fault"):
        """Save the camera view; keeps the newest MAX_SNAPSHOTS files. Returns the path or None."""
        if frame is None:
            return None
        path = self.snap_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}.jpg"
        try:
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        except Exception:
            return None
        old = sorted(self.snap_dir.glob("*.jpg"))
        for stale in old[:-MAX_SNAPSHOTS]:
            try:
                stale.unlink()
            except OSError:
                pass
        self.event("snapshot", tag=tag, file=path.name)
        return path

    # ------------------------------------------------------------- reading

    def stats(self):
        """Today's numbers: tasks by kind and result, per-item fetch counts, mean task time."""
        with self.lock:
            records = list(self.records)
        ends = [r for r in records if r.get("kind") == "task_end"]
        by_task = defaultdict(Counter)
        per_item = Counter()
        durations = []
        for r in ends:
            by_task[r.get("task")][r.get("result", "?")] += 1
            if r.get("task") == "fetch" and r.get("result") == "ok" and r.get("item"):
                per_item[r["item"]] += 1
            if r.get("seconds") is not None and r.get("result") == "ok":
                durations.append(r["seconds"])
        done = sum(c["ok"] for c in by_task.values())
        failed = sum(sum(v for k, v in c.items() if k != "ok") for c in by_task.values())
        return {
            "date": self.today,
            "tasks_ok": done,
            "tasks_failed": failed,
            "by_task": {k: dict(v) for k, v in by_task.items()},
            "top_items": per_item.most_common(5),
            "mean_task_s": round(sum(durations) / len(durations), 1) if durations else None,
            "faults": sum(1 for r in records if r.get("kind") == "fault"),
            "snapshots": sum(1 for r in records if r.get("kind") == "snapshot"),
        }

    def recent(self, n=50):
        with self.lock:
            return list(self.records)[-n:]
