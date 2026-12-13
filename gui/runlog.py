"""One run on disk: the prompt log, the pictures in it and the video, in runs/<id>/.

`LoggedClient` sits between the robot and OpenAI, so the log holds what was REALLY sent and answered,
whichever brain is asking; nothing is reconstructed afterwards.
"""

from __future__ import annotations

import base64
import json
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

RUNS = Path(__file__).resolve().parent.parent / "runs"
RUN_ID = re.compile(r"\d{8}-\d{6}-[A-Za-z0-9_]+-[A-Za-z0-9_]+")


class RunLog:
    """items = [{"kind": "ask", ...} | {"kind": "note", "text"}], in the order things happened."""

    def __init__(self, root: Path, **about) -> None:
        self.id = f"{time.strftime('%Y%m%d-%H%M%S')}-{about['room']}-{about['target']}"
        self.dir = root / self.id
        self.dir.mkdir(parents=True)
        self.data = {"id": self.id, **about, "started": time.time(), "outcome": None, "items": []}
        self.version = 0
        self._lock = threading.Lock()
        self._save()

    def _save(self) -> None:
        with self._lock:
            tmp = self.dir / "log.tmp"
            tmp.write_text(json.dumps(self.data), encoding="utf-8")
            tmp.replace(self.dir / "log.json")
            self.version += 1

    def note(self, text) -> None:
        text = str(text).strip()
        if text and not text.startswith("GPT "):     # (its answer is already in the log)
            self.data["items"].append({"kind": "note", "text": text, "at": time.time()})
            self._save()

    def result(self, **r) -> None:
        """One finished test of a drill (robot/drills.py)."""
        self.data["items"].append({"kind": "result", "at": time.time(), **r})
        self._save()

    def finish(self, outcome: dict) -> None:
        self.data.update(outcome=outcome, seconds=round(time.time() - self.data["started"]))
        self._save()

    def asked(self, request: dict) -> dict:
        """Log a request as it goes out; returns the item, to be completed by `answered`."""
        system, text, images, caption = "", [], [], None
        n = sum(i["kind"] == "ask" for i in self.data["items"]) + 1
        for msg in request["messages"]:
            if isinstance(msg["content"], str):
                system = msg["content"] if msg["role"] == "system" else system
                text += [msg["content"]] if msg["role"] != "system" else []
                continue
            parts = msg["content"]
            for k, p in enumerate(parts):
                if p["type"] == "text":
                    if k and k + 1 < len(parts) and parts[k + 1]["type"] == "image_url":
                        caption = p["text"]          # a text right before a picture labels it
                    else:
                        text.append(p["text"])
                else:
                    name = f"ask{n}_{len(images)}.jpg"
                    (self.dir / name).write_bytes(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]))
                    images.append({"src": name, "caption": caption})
                    caption = None
        item = {"kind": "ask", "n": n, "at": time.time(), "status": "waiting", "model": request["model"],
                "question": request["response_format"]["json_schema"]["name"], "system": system,
                "text": "\n".join(text), "images": images}
        self.data["items"].append(item)
        self._save()
        return item

    def answered(self, item, **result) -> None:
        item.update(result, seconds=round(time.time() - item["at"], 1))
        self._save()


class LoggedClient:
    """Looks like the OpenAI client to the brains; logs every question and answer."""

    def __init__(self, client, log: RunLog, check_stop=lambda: None) -> None:
        self._client, self._log, self._check = client, log, check_stop
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **request):
        self._check()
        item = self._log.asked(request)
        try:
            r = self._client.chat.completions.create(**request)
        except Exception as e:
            self._log.answered(item, status="failed", error=explain(e))
            raise
        raw = r.choices[0].message.content or ""
        use = getattr(r, "usage", None)
        try:
            reply = json.loads(raw)
        except json.JSONDecodeError:
            reply = None
        self._log.answered(item, status="done", raw=raw, reply=reply, tokens=use and
                           {"in": use.prompt_tokens, "out": use.completion_tokens})
        self._check()
        return r


def explain(e: Exception) -> str:
    """An error in words the person at the screen can act on. Never repeats (parts of) the key."""
    name = type(e).__name__
    if name == "AuthenticationError":
        return "OpenAI did not accept the API key. Enter it again (key button, top right)."
    if name == "RateLimitError":
        return "OpenAI refused the request: rate limit reached or no credit left on the account."
    if name in ("APIConnectionError", "APITimeoutError"):
        return "Could not reach OpenAI. Check the internet connection."
    if name == "NotFoundError":
        return "OpenAI does not know this model, or the key may not use it."
    return re.sub(r"sk-[\w*-]+", "sk-...", f"{name}: {e}")[:600]


def past_runs(root: Path) -> list[dict]:
    """Newest first: {id, room, target, outcome, questions}."""
    out = []
    for p in sorted(root.glob("*/log.json"), key=lambda p: p.parent.name, reverse=True)[:100]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({**{k: d.get(k) for k in ("id", "room", "target", "goal", "outcome", "started", "drill")},
                        "questions": sum(i["kind"] == "ask" for i in d["items"])})
        except (OSError, ValueError):
            continue                                  # half-written or not ours
    return out
