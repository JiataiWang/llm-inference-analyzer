"""Offline checks for forward dependency graphs and architecture shape rules."""
import json
import os
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import forward_graph
import forward_source


DENSE = dict(model_type="qwen3", num_hidden_layers=64, hidden_size=5120, head_dim=128,
             num_attention_heads=64, num_key_value_heads=8, intermediate_size=25600, vocab_size=151936)
MOE = dict(DENSE, model_type="qwen3_moe", num_hidden_layers=48, hidden_size=2048,
           num_attention_heads=32, num_key_value_heads=4, num_experts=128, num_experts_per_tok=8,
           intermediate_size=6144, moe_intermediate_size=768, decoder_sparse_step=1)
MLA = dict(model_type="deepseek_v3", hidden_size=7168, num_hidden_layers=61, vocab_size=129280,
           intermediate_size=18432, first_k_dense_replace=3, moe_intermediate_size=2048,
           num_attention_heads=128, num_key_value_heads=128, q_lora_rank=1536, kv_lora_rank=512,
           qk_rope_head_dim=64, qk_nope_head_dim=128, v_head_dim=128,
           n_routed_experts=256, n_shared_experts=1, num_experts_per_tok=8)


def node(result, graph, uid):
    return next(n for n in result["graphs"][graph]["nodes"] if n["id"] == uid)


class ForwardGraphTest(unittest.TestCase):
    def check_graphs(self, result, source=None):
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertIn(result["root"], result["graphs"])
        for key, graph in result["graphs"].items():
            order = {n["id"]: i for i, n in enumerate(graph["nodes"])}
            self.assertEqual(len(order), len(graph["nodes"]), key)
            for edge in graph["edges"]:
                self.assertLess(order[edge["from"]], order[edge["to"]], (key, edge))
            for n in graph["nodes"]:
                if "child" in n:
                    self.assertIn(n["child"], result["graphs"])
                if "choices" in n:
                    self.assertNotIn("child", n)
                    self.assertGreater(len(set(n["choices"])), 1)
                    for choice in n["choices"]:
                        self.assertIn(choice, result["graphs"])
                for child in n.get("childrenByLayer", []):
                    self.assertIn(child, result["graphs"])
                if source:
                    fn = source["functions"][n["fn"]]
                    self.assertTrue(fn["line"] <= n["line"] <= n["end"] <= fn["end"], (key, n))
                else:
                    self.assertNotIn("line", n)

    def test_gqa_and_residuals(self):
        data = forward_graph.build(DENSE, {})
        self.check_graphs(data)
        self.assertEqual(data["mode"], "config")
        self.assertEqual(node(data, "model", "layers")["repeat"], 64)
        self.assertEqual(node(data, "model", "head")["shape"], ["B", "K", 151936])
        # Qwen3 does not require hidden_size == num_attention_heads * head_dim.
        self.assertEqual(node(data, "attention", "q_proj")["shape"], ["B", "S", 8192])
        self.assertEqual(node(data, "attention", "k_cache")["shape"], ["B", 8, "P+S", 128])
        self.assertEqual(node(data, "attention_core", "k_all")["shape"], ["B", 64, "P+S", 128])
        self.assertEqual(node(data, "attention_core", "prob")["shape"], ["B", 64, "S", "P+S"])
        self.assertEqual(node(data, "attention", "out")["shape"], ["B", "S", 5120])
        self.assertEqual(node(data, "ffn", "mul")["shape"], ["B", "S", 25600])
        bypass = [(e["from"], e["to"]) for e in data["graphs"]["decoder"]["edges"] if e["label"] == "residual"]
        self.assertEqual(bypass, [("input", "add1"), ("add1", "add2")])

    def test_moe_layer_dispatch(self):
        data = forward_graph.build(MOE, {})
        self.check_graphs(data)
        self.assertEqual(node(data, "decoder", "ffn")["child"], "router")
        self.assertEqual(node(data, "router", "assign")["shape"], [128, 8, "B*S"])
        self.assertEqual(node(data, "expert", "gate")["shape"], ["Tₑ", 768])
        self.assertNotIn("ffn", data["graphs"])
        mixed = forward_graph.build(dict(MOE, decoder_sparse_step=2, mlp_only_layers=[3]), {})
        self.check_graphs(mixed)
        layers = node(mixed, "model", "layers")["childrenByLayer"]
        self.assertEqual(layers[:4], ["decoder", "decoder_moe", "decoder", "decoder"])
        self.assertEqual(node(mixed, layers[0], "ffn")["child"], "ffn")
        self.assertEqual(node(mixed, layers[1], "ffn")["child"], "router")

    def test_mla_and_shared_experts(self):
        data = forward_graph.build(MLA, {})
        self.check_graphs(data)
        self.assertEqual(node(data, "model", "layers")["childrenByLayer"].count("decoder"), 3)
        self.assertEqual(node(data, "attention", "kv_low")["shape"], ["B", "S", 576])
        self.assertEqual(node(data, "attention", "k_cache")["shape"], ["B", 128, "P+S", 192])
        self.assertEqual(node(data, "attention", "v_cache")["shape"], ["B", 128, "P+S", 128])
        self.assertEqual(node(data, "router", "assign")["shape"], [256, "B*S", 8])
        self.assertEqual(node(data, "router", "shared")["child"], "shared")
        split = {e["label"]: e["shape"][-1] for e in data["graphs"]["attention"]["edges"]
                 if e["from"] == "q_split"}
        self.assertEqual(split, {"q_pass": 128, "q_rot": 64})

    def test_unknown_model_preserves_branches_and_children(self):
        code = """
class OtherLayer:
    def forward(self, x):
        return x.reshape(-1)
class OtherForCausalLM:
    def __init__(self):
        self.layer = OtherLayer()
    def forward(self, x, skip):
        y = self.layer(x)
        if skip:
            y = y + x
        return y
"""
        with patch.object(forward_source, "_load", return_value=(code, "local", "")):
            source = forward_source.extract(dict(model_type="other"))
        for cfg in (dict(model_type="other"), DENSE):
            data = forward_graph.build(cfg, source)
            self.check_graphs(data, source)
            self.assertEqual(data["mode"], "source")
            graph = data["graphs"][data["root"]]
            self.assertTrue(all(n["shape"] == ["?"] for n in graph["nodes"]))
            self.assertEqual(node(data, data["root"], "s0")["child"], "ast_OtherLayer")
            self.assertEqual({e["from"] for e in graph["edges"] if e["to"] == "s2"}, {"s0", "s1"})

    def test_mixed_forward_targets(self):
        code = """
class Sparse:
    def forward(self, x):
        return self.experts(x)
class Dense:
    def forward(self, x):
        return self.proj(x)
class MixedForCausalLM:
    def __init__(self, sparse):
        if sparse:
            self.ffn = Sparse()
        else:
            self.ffn = Dense()
    def forward(self, x, enabled):
        if enabled:
            x = self.ffn(x)
        return x
"""
        cfg = dict(model_type="mixed")
        with patch.object(forward_source, "_load", return_value=(code, "local", "")):
            source = forward_source.extract(cfg)
        data = forward_graph.build(cfg, source)
        self.check_graphs(data, source)
        call = node(data, data["root"], "s0")
        self.assertEqual(call["choices"], ["ast_Sparse", "ast_Dense"])
        for name in ("Sparse", "Dense", "enabled"):
            self.assertIn(name, call["desc"])
        # A truncated source tree may retain only the second candidate.
        partial = deepcopy(source)
        del partial["functions"]["Sparse"]
        limited = forward_graph.build(cfg, partial)
        single = node(limited, limited["root"], "s0")
        self.assertEqual(single["child"], "ast_Dense")
        self.assertNotIn("choices", single)

    def test_unavailable_or_inconsistent(self):
        for cfg in ({}, dict(DENSE, model_type="unrecognized"), dict(DENSE, num_key_value_heads=7),
                    dict(DENSE, architectures=["Qwen3ForSequenceClassification"]),
                    dict(MLA, qk_head_dim=64), dict(MOE, num_experts_per_tok=180)):
            self.assertEqual(forward_graph.build(cfg, {})["mode"], "unavailable")

    def test_local_transformers_sources(self):
        # Optional integration test, only from a supplied checkout, never a network fetch.
        folder = os.environ.get("TRANSFORMERS_MODELS_DIR")
        if not folder or os.environ.get("TRANSFORMERS_SOURCE_REF") != forward_source.PIN:
            self.skipTest("Set TRANSFORMERS_MODELS_DIR and TRANSFORMERS_SOURCE_REF to test the pinned release")
        for cfg in (DENSE, MOE, MLA, dict(DENSE, model_type="llama"), dict(DENSE, model_type="mistral")):
            family = cfg["model_type"]
            if not (Path(folder) / family / ("modeling_" + family + ".py")).is_file():
                continue
            with self.subTest(model_type=family):
                source = forward_source.extract(cfg)
                data = forward_graph.build(cfg, source)
                self.assertEqual(data["mode"], "source+config")
                self.assertIn(data["astRoot"], data["graphs"])
                self.check_graphs(data, source)
                if family in ("deepseek_v3", "qwen3_moe"):
                    prefix = "ast_DeepseekV3" if family == "deepseek_v3" else "ast_Qwen3Moe"
                    sparse = "MoE" if family == "deepseek_v3" else "SparseMoeBlock"
                    layer = data["graphs"][prefix + "DecoderLayer"]
                    call = next(n for n in layer["nodes"] if n["op"] == "self.mlp")
                    self.assertEqual(call["choices"], [prefix + sparse, prefix + "MLP"])
                # A changed forward must not inherit unrelated line annotations.
                changed = deepcopy(source)
                changed["functions"]["eager_attention_forward"]["steps"] = []
                self.assertEqual(forward_graph.build(cfg, changed)["mode"], "source")


if __name__ == "__main__":
    unittest.main()
