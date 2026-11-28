"""Minimal stand-in for the `streamlit` module so dashboard pages can be smoke-tested without a server.

It executes page code top to bottom, validates arguments that commonly break pages (slider ranges,
image paths, selectbox indices) and records what was rendered."""
from __future__ import annotations

import sys
import types
from pathlib import Path


class StopPage(Exception):
    pass


class SessionState(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


class Stub:
    def __init__(self, log, inputs):
        self._log, self._inputs = log, inputs

    # generic: any unknown call is recorded and returns another stub
    def __getattr__(self, name):
        def call(*a, **k):
            self._log.append(name)
            return Stub(self._log, self._inputs)
        return call

    def __call__(self, *a, **k):
        return Stub(self._log, self._inputs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __bool__(self):
        return False

    # widgets with semantics
    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [Stub(self._log, self._inputs) for _ in range(n)]

    def tabs(self, labels):
        return [Stub(self._log, self._inputs) for _ in labels]

    def selectbox(self, label, options, index=0, **k):
        options = list(options)
        assert 0 <= index < len(options), f"selectbox index out of range: {label}"
        return self._inputs.get(label, options[index])

    def multiselect(self, label, options, default=None, **k):
        return self._inputs.get(label, list(default or []))

    def text_input(self, label, value="", **k):
        return self._inputs.get(label, value)

    def slider(self, label, min_value, max_value, value, step=None, **k):
        assert min_value <= value <= max_value, f"slider '{label}': {value} not in [{min_value}, {max_value}]"
        return value

    def button(self, *a, **k):
        return False

    def chat_input(self, *a, **k):
        return self._inputs.get("chat_input")

    def image(self, path, *a, **k):
        assert Path(path).exists(), f"missing image {path}"
        self._log.append("image")

    def pyplot(self, fig, *a, **k):
        import matplotlib.pyplot as plt
        plt.close(fig)
        self._log.append("pyplot")

    def stop(self):
        raise StopPage()

    def metric(self, label, value, *a, **k):
        self._log.append(("metric", label, value))

    def dataframe(self, data, *a, **k):
        self._log.append(("dataframe", getattr(data, "shape", None)))


def install(inputs: dict | None = None):
    log: list = []
    root = Stub(log, inputs or {})
    mod = types.ModuleType("streamlit")
    mod.__getattr__ = lambda name: getattr(root, name)

    def cache(func=None, **k):
        return func if func is not None else (lambda f: f)

    mod.cache_data = cache
    mod.cache_resource = cache
    mod.session_state = SessionState()
    mod.sidebar = root
    mod.column_config = root
    mod.columns, mod.tabs = root.columns, root.tabs
    for n in ("selectbox", "multiselect", "text_input", "slider", "button", "chat_input", "image", "pyplot",
              "stop", "metric", "dataframe"):
        setattr(mod, n, getattr(root, n))
    sys.modules["streamlit"] = mod
    return mod, log
