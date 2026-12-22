"""Server-side device discovery and per-request progress reporting."""

from contextvars import ContextVar
from functools import lru_cache
from time import monotonic

reporter = ContextVar("studio_progress", default=None)


def progress(stage, done=0, total=0):
    callback = reporter.get()
    if callback:
        callback(stage, done, total)


class Progress:
    def __init__(self, emit):
        self.emit = emit
        self.stage = None

    def __call__(self, stage, done=0, total=0):
        now = monotonic()
        if stage != self.stage:
            self.stage = stage
            self.start = now
        elapsed = now - self.start
        eta = elapsed * (total - done) / done if done and total else None
        self.emit(dict(stage=stage, done=done, total=total, eta=eta))


@lru_cache(maxsize=1)
def devices():
    choices = {}
    try:
        import torch

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                choices[f"cuda:{i}"] = f"GPU {i} · {torch.cuda.get_device_name(i)}"
        mps = getattr(torch.backends, "mps", None)
        if mps and mps.is_available():
            choices["mps"] = "Apple GPU · MPS"
    except (ImportError, OSError, RuntimeError):
        pass
    choices["cpu"] = "CPU"
    return choices


def resolve_device(key):
    options = devices()
    if key == "auto":
        return next(iter(options))
    if key not in options:
        raise ValueError("This device is unavailable on the Studio server.")
    return key
