"""Offline, standard-library-only checks for source resolution and dataflow."""
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import forward_source as src


MODEL = '''# Copyright example authors
# Apache License
raise RuntimeError("modeling files must never be imported")

def repeat_kv(x):
    return x.expand(2, 4)

def eager_attention_forward(query, key):
    k = repeat_kv(key)
    return query @ k.T

class DemoAttention:
    def forward(self, x, cache=None):
        q, k = project(x)
        if cache is not None:
            k = cache.update(k)
        backend: Callable = eager_attention_forward
        if self.use_fused:
            backend = fused_attention
        return backend(q, k)

class DemoFFN:
    def forward(self, x):
        return self.down(self.up(x))

class DemoExperts:
    def __init__(self):
        self.experts = nn.ModuleList([DemoFFN() for i in range(3)])

    def forward(self, x, ids):
        buf = torch.zeros_like(x)
        for i in ids:
            expert = self.experts[i]
            value = expert(x[i])
            buf.index_add_(0, i, value)
        return buf

class DemoBlock:
    def __init__(self):
        self.attn = DemoAttention()
        if self.sparse:
            self.mlp = DemoExperts()
        else:
            self.mlp = DemoFFN()

    def forward(self, x):
        skip = x
        x = self.attn(x)
        x = skip + x
        return self.mlp(x)

class DemoForCausalLM:
    def __init__(self):
        self.blocks = nn.ModuleList(DemoBlock() for i in range(4))

    def forward(self, input_ids, **kwargs):
        x = self.embed_tokens(input_ids)
        for block in self.blocks[:4]:
            x = block(x)
        return self.lm_head(x)
'''


class ForwardSourceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.file = root / "demo" / "modeling_demo.py"
        self.file.parent.mkdir()
        self.file.write_text(MODEL, encoding="utf-8")
        env = patch.dict(os.environ, {"TRANSFORMERS_MODELS_DIR": str(root),
                                      "TRANSFORMERS_SOURCE_REF": "v4.57.1",
                                      "TRANSFORMERS_OFFLINE": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_reachable_graph_and_source_ranges(self):
        data = src.extract({"architectures": ["DemoForCausalLM"]})
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["origin"], "local")
        self.assertTrue(data["url"].endswith("/demo/modeling_demo.py"))
        self.assertIn("Copyright example", data["notice"])
        funcs = data["functions"]
        self.assertEqual(set(funcs), {"DemoForCausalLM", "DemoBlock", "DemoFFN", "DemoExperts",
                                      "DemoAttention", "eager_attention_forward", "repeat_kv"})
        for fn in funcs.values():
            self.assertEqual(fn["code"], "\n".join(MODEL.splitlines()[fn["line"]-1:fn["end"]]))
            self.assertTrue(all(fn["line"] <= s["line"] <= s["end"] <= fn["end"]
                                for s in fn["steps"]))
        self.assertEqual(json.loads(json.dumps(data)), data)

    def test_aliases_branches_and_in_place_writes(self):
        fs = src.extract({"model_type": "demo"})["functions"]
        model = fs["DemoForCausalLM"]["steps"]
        self.assertEqual(model[2]["target"], "DemoBlock")
        self.assertIn("for block", model[2]["guard"])
        block = fs["DemoBlock"]["steps"]
        self.assertEqual(block[2]["sources"], {"skip": [block[0]["line"]], "x": [block[1]["line"]]})
        self.assertEqual(set(block[-1]["targets"]), {"DemoExperts", "DemoFFN"})
        attn = fs["DemoAttention"]["steps"]
        self.assertEqual(attn[0]["writes"], ["q", "k"])
        self.assertEqual(attn[0]["sources"], {"x": [0]})
        self.assertEqual(attn[-1]["target"], "eager_attention_forward")
        self.assertEqual(set(attn[-1]["sources"]["k"]), {attn[0]["line"], attn[1]["line"]})
        moe = fs["DemoExperts"]["steps"]
        self.assertEqual(moe[-3]["target"], "DemoFFN")
        self.assertEqual(moe[-2]["writes"], ["buf"])
        self.assertIn(moe[-2]["line"], moe[-1]["sources"]["buf"])

    def test_wrong_architecture_malformed_source_and_limits(self):
        for bad in ("WrongForCausalLM", "../demo", "x<script>"):
            self.assertEqual(src.extract(dict(model_type="demo", architectures=[bad]))["functions"], {})
        self.file.write_text("class DemoForCausalLM(", encoding="utf-8")
        self.assertEqual(src.extract(dict(model_type="demo"))["status"], "unavailable")
        self.file.write_text("class DemoModel:\n    def forward(self, x):\n" + "        x += 1\n"*300)
        d = src.extract(dict(model_type="demo"))
        self.assertEqual(d["status"], "partial")
        self.assertEqual(len(d["functions"]["DemoModel"]["steps"]), src.MAX_STEPS)

    def test_offline_and_paths(self):
        with patch.object(src, "_load", side_effect=AssertionError("unexpected read")):
            for bad in ("../../etc/passwd", "https://example.com/q", "///", "x"*81, 17):
                self.assertEqual(src.extract({"model_type": bad})["status"], "unavailable")
        with patch.dict(os.environ, {"TRANSFORMERS_MODELS_DIR": ""}), \
                patch.object(src.metadata, "distribution", side_effect=src.metadata.PackageNotFoundError), \
                patch.object(src, "_fetch", side_effect=AssertionError("unexpected download")):
            self.assertEqual(src.extract(dict(model_type="demo"))["status"], "unavailable")

    def test_pinned_download_and_cache(self):
        with patch.dict(os.environ, {"TRANSFORMERS_MODELS_DIR": "", "HF_HUB_OFFLINE": "",
                                     "TRANSFORMERS_OFFLINE": ""}), \
                patch.object(src.metadata, "distribution", side_effect=src.metadata.PackageNotFoundError), \
                patch.object(src.urllib.request, "build_opener") as opener:
            src._fetch.cache_clear()
            self.addCleanup(src._fetch.cache_clear)
            opener.return_value.open.return_value = io.BytesIO(MODEL.encode())
            d = src.extract({"model_type": "demo", "auto_map": {"AutoModel": "other/remote"}})
            self.assertEqual(d["origin"], "github")
            self.assertEqual(d, src.extract(dict(model_type="demo")))
            opener.return_value.open.assert_called_once_with(
                "https://raw.githubusercontent.com/huggingface/transformers/"
                + src.PIN + "/src/transformers/models/demo/modeling_demo.py", timeout=3)


if __name__ == "__main__":
    unittest.main()
