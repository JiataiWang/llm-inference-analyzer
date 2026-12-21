"""Bundle a static forward graph with each HTML report. No torch import."""
from __future__ import annotations

import logging
from pathlib import Path

import forward_graph
import forward_source


def build(cfg):
    try:
        src = forward_source.extract(cfg)
        result = forward_graph.build(cfg, src)
        # Raw steps were consumed by the builder. Keep verifiable text and line
        # numbers, not a second copy of the parser's intermediate representation.
        result["source"] = {
            **src,
            "functions": {
                name: {k: fn[k] for k in ("line", "end", "code") if k in fn}
                for name, fn in src.get("functions", {}).items()
            },
        }
        result["depth"] = cfg.get("num_hidden_layers")
        result["maxPos"] = cfg.get("max_position_embeddings")
        return result
    except Exception:
        logging.exception("Forward analysis unavailable; preserving the rest of the report")
        return {"mode": "unavailable", "root": None, "graphs": {}, "source": {}}


def assets():
    base = Path(__file__).resolve().parent
    return {key: (base / ("forward_canvas." + suffix)).read_text(encoding="utf-8")
            for key, suffix in [("forward_js", "js"), ("forward_css", "css")]}
