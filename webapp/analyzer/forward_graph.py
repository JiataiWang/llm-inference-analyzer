"""A source data-flow graph plus optional shape overlays for text decoder families.

The AST view is independent of the model family. The shape view describes one
inference path (eager attention, dynamic cache, no padding, no parallelism).
It is not an execution trace or a prediction of allocated GPU buffers.
"""
from __future__ import annotations

from collections import defaultdict

_FAMILIES = {"qwen3": "Qwen3", "qwen3_moe": "Qwen3Moe", "llama": "Llama",
             "mistral": "Mistral", "deepseek_v3": "DeepseekV3"}
_UNKNOWN = ["?"]


def _symbol(name):
    return "ast_" + name.replace(".", "_")


def _short(text, n=27):
    return text if len(text) <= n else text[:n - 1] + "…"


def _ast_graphs(source):
    """Create one graph per function, preserving def-use links and branch joins."""
    funcs = source.get("functions", {})
    graphs = {}
    for fn, f in funcs.items():
        steps = f.get("steps", [])
        ids = {}  # source line -> preceding statement, in evaluation order
        latest = {}
        nodes, edges = [], []
        params = set(f.get("params", [])) - {"self", "cls"}
        entry = {"id": "args", "kind": "io", "title": "函数输入", "op": "arguments",
                 "shape": _UNKNOWN, "fn": fn, "line": f["line"], "end": f["line"],
                 "desc": "参数为 " + " · ".join(p for p in f.get("params", []) if p in params)}
        nodes.append(entry)
        for i, step in enumerate(steps):
            sid = "s" + str(i)
            inputs = defaultdict(list)
            for name in step["reads"]:
                if name in ("self", "cls"):
                    continue
                origins = step.get("sources", {}).get(name)
                if origins is None:
                    origins = [latest.get(name, 0)] if name in latest or name in params else []
                for ln in origins:
                    predecessor = "args" if ln == 0 else ids.get(ln)
                    if predecessor and name not in inputs[predecessor]:
                        inputs[predecessor].append(name)
            for previous, names in inputs.items():
                edges.append({"from": previous, "to": sid, "label": ", ".join(names)})
            ids[step["line"]] = sid
            output = ", ".join(step["writes"])
            latest.update({name: step["line"] for name in step["writes"]})
            expr = step["expr"].strip()
            ret = expr.startswith("return")
            call = next(iter(step["calls"]), "")
            guard = step.get("guard")
            desc = ("条件或循环范围为 " + guard + "。\n" if guard else "") + expr
            node = {"id": sid, "fn": fn, "line": step["line"], "end": step["end"],
                    "title": _short("返回值" if ret else output or call or expr.split("\n")[0]),
                    "op": _short(call or ("return" if ret else "assign")),
                    "kind": "io" if ret else "other", "shape": _UNKNOWN, "desc": desc}
            # A single attribute may refer to different modules across layers.
            # Retain all available callees, excluding recursive or truncated ones.
            resolved = step.get("targets") or [step.get("target")]
            targets = [name for name in dict.fromkeys(resolved) if name in funcs and name != fn]
            if len(targets) == 1:
                node["child"] = _symbol(targets[0])
            elif targets:
                node["choices"] = [_symbol(name) for name in targets]
                node["desc"] += "\n本语句可能调用 " + "、".join(targets) + "。实际调用取决于模块初始化和运行时分支。"
            nodes.append(node)
        graphs[_symbol(fn)] = {"title": fn, "desc": "按 Python 语句展示变量依赖。箭头表示可能的数据来源，条件分支可互斥。未知维度标为 ?。",
                               "nodes": nodes, "edges": edges}
    return graphs


class _Graph:
    """Bind mathematical operations to matching executable statements, not comments."""

    def __init__(self, owner, key, title, desc, func):
        self.funcs = owner.funcs
        self.default = func
        self.nodes, self.edges = [], []
        owner.graphs[key] = {"title": title, "desc": desc,
                             "nodes": self.nodes, "edges": self.edges}

    def add(self, uid, title, op, kind, shape, desc, match="", child="", fn="", nth=0, **extra):
        node = dict(id=uid, title=title, op=op, kind=kind, shape=shape, desc=desc, **extra)
        if child:
            node["child"] = child
        self.nodes.append(node)
        fn = fn or self.default
        if fn not in self.funcs:
            return
        node["fn"] = fn
        f = self.funcs[fn]
        if not match:
            node.update(line=f["line"], end=f["line"])
            return
        hits = [s for s in f["steps"] if match in s["expr"]]
        if nth < len(hits):
            step = hits[nth]
            node.update(line=step["line"], end=step["end"])

    def wire(self, *pairs):
        for src, dst, label in pairs:
            self.edges.append({"from": src, "to": dst, "label": label})


def _positive(cfg, key, default=None):
    val = cfg.get(key, default)
    if type(val) is not int or not 0 < val <= 10**9:
        raise ValueError(key)
    return val


class _Decoder:
    def __init__(self, cfg, source, prefix):
        self.cfg = cfg
        self.funcs = source.get("functions", {})
        self.graphs = {}
        self.prefix = prefix
        self.ds = prefix == "DeepseekV3"
        self.qwen = prefix.startswith("Qwen3")
        self.hidden = _positive(cfg, "hidden_size")
        self.vocab = _positive(cfg, "vocab_size")
        self.layers = _positive(cfg, "num_hidden_layers")
        self.heads = _positive(cfg, "num_attention_heads")
        self.kv = _positive(cfg, "num_key_value_heads", self.heads)
        if self.layers > 4096 or self.heads % self.kv or (self.ds and self.heads != self.kv):
            raise ValueError("inconsistent layer/head counts")
        if self.ds:
            self.rope = _positive(cfg, "qk_rope_head_dim")
            self.nope = _positive(cfg, "qk_nope_head_dim")
            self.dim = self.rope + self.nope
            if cfg.get("qk_head_dim", self.dim) != self.dim:
                raise ValueError("inconsistent QK split")
            self.dv = _positive(cfg, "v_head_dim")
        else:
            if "head_dim" not in cfg and self.hidden % self.heads:
                raise ValueError("ambiguous attention head width")
            self.dim = self.dv = self.rope = _positive(cfg, "head_dim", self.hidden // self.heads)
        if self.rope % 2 or cfg.get("partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("unsupported rotary embedding layout")
        self.x = ["B", "S", self.hidden]
        self.attn = prefix + "Attention"
        self.span = "P+S"
        self.moe = [False] * self.layers
        if self.ds:
            first = cfg.get("first_k_dense_replace", 0)
            if type(first) is not int or first < 0:
                raise ValueError("invalid dense prefix length")
            self.moe = [i >= first for i in range(self.layers)]
        elif prefix == "Qwen3Moe" and cfg["num_experts"]:
            step = _positive(cfg, "decoder_sparse_step", 1)
            only = set(cfg.get("mlp_only_layers") or [])
            self.moe = [(i + 1) % step == 0 and i not in only for i in range(self.layers)]

    def make(self):
        self.model()
        self.decoder(self.moe[0], "decoder")
        if not all(self.moe):
            self.ffn("ffn", _positive(self.cfg, "intermediate_size"), self.x)
        if any(self.moe):
            width = _positive(self.cfg, "moe_intermediate_size")
            self.router()
            self.ffn("expert", width, ["Tₑ", self.hidden])
            if self.ds:
                self.ffn("shared", width * _positive(self.cfg, "n_shared_experts"), self.x)
        if not all(m == self.moe[0] for m in self.moe):
            self.decoder(not self.moe[0], "decoder_dense" if self.moe[0] else "decoder_moe")
        self.norm()
        self.position()
        self.attention()
        self.attention_core()
        return self.graphs

    def model(self):
        base = self.prefix + "Model"
        lm = self.prefix + "ForCausalLM"
        g = _Graph(self, "model", "模型全景", "从输入 ID 到词表分数，展示文本生成的主计算路径。", base)
        g.add("input", "输入序列", "input_ids", "io", ["B", "S"],
              "每个整数指定一个词表行。B 是批量，S 是本次送入的 token 数。", "self.model(", fn=lm)
        g.add("embed", "词向量查表", "embed_tokens", "linear", self.x,
              f"在 {self.vocab} 行、{self.hidden} 列的嵌入矩阵中取出每个 token 的向量。", "self.embed_tokens(")
        g.add("rope", "共享位置编码", "rotary_emb", "attn", [1, "S", self.rope],
              "默认 position_ids 由 cache_position 增加一轴得到。cos 和 sin 形状相同，所有层共享，广播到整个批次。",
              "self.rotary_emb(", "position")
        mixed = 0 < sum(self.moe) < self.layers
        kinds = ["decoder" if m == self.moe[0] else ("decoder_moe" if m else "decoder_dense")
                 for m in self.moe]
        g.add("layers", "解码器堆栈", "DecoderLayer", "attn", self.x,
              f"顺序经过 {self.layers} 层。每层接收前一层的隐藏状态，保留自己的 KV 缓存，共有 {sum(self.moe)} 层包含路由专家。",
              "decoder_layer(", "decoder", repeat=self.layers,
              **({"childrenByLayer": kinds} if mixed else {}))
        g.add("norm", "末层归一化", "RMSNorm", "norm", self.x,
              "按隐藏维度归一化，每个位置的向量长度保持不变。", "self.norm(", "norm")
        g.add("slice", "选择输出位置", "logits_to_keep", "reshape", ["B", "K", self.hidden],
              "保留 K 个位置。默认 logits_to_keep=0 保留全部 S 个位置，生成时可只留最后一位。",
              "slice_indices =", fn=lm)
        g.add("head", "词表分数", "lm_head", "linear", ["B", "K", self.vocab],
              f"将最后一维从 {self.hidden} 投影到 {self.vocab}。输出为未归一化的 logits，采样属于后续步骤。",
              "self.lm_head(", fn=lm)
        g.wire(("input", "embed", "input_ids"), ("embed", "rope", "hidden_states"),
               ("embed", "layers", "hidden_states"), ("rope", "layers", "cos, sin"),
               ("layers", "norm", "hidden_states"), ("norm", "slice", "last_hidden_state"),
               ("slice", "head", "selected_states"))

    def decoder(self, moe, key):
        g = _Graph(self, key, "解码层 · " + ("MoE" if moe else "Dense"),
                   "两次归一化分别先于注意力和前馈网络。两条残差路径均保留原有形状。",
                   self.prefix + "DecoderLayer")
        x = self.x
        g.add("input", "层输入", "hidden_states", "io", x, "来自词嵌入或上一层输出，保留一份走残差支路。", "residual =")
        g.add("norm1", "注意力前归一化", "input_layernorm", "norm", x, "独立归一化各 token。", "self.input_layernorm(", "norm")
        label = "MLA" if self.ds else "GQA" if self.kv != self.heads else "MHA"
        g.add("attn", "自注意力", label, "attn", x, "使用位置编码、掩码和当前层 KV 缓存。点击展开 Q、K、V 三条路径。",
              "self.self_attn(", "attention")
        g.add("add1", "注意力残差", "add", "add", x, "把注意力分支的输出与原始层输入逐元素相加。", "residual + hidden_states")
        g.add("norm2", "前馈前归一化", "post_attention_layernorm", "norm", x,
              "保留残差副本，归一化后的结果送入前馈网络。", "self.post_attention_layernorm(", "norm")
        g.add("ffn", "专家路由" if moe else "门控前馈", "MoE" if moe else "MLP", "moe" if moe else "ffn", x,
              "按 token 选择专家并聚合输出。" if moe else "各 token 通过相同的门控前馈网络。", "self.mlp(", "router" if moe else "ffn")
        g.add("add2", "前馈残差", "add", "add", x, "前馈输出加上注意力残差结果，传给下一层或末层归一化。",
              "residual + hidden_states", nth=1)
        g.wire(("input", "norm1", "hidden_states"), ("input", "add1", "residual"),
               ("norm1", "attn", "hidden_states"), ("attn", "add1", "attn_output"),
               ("add1", "norm2", "hidden_states"), ("add1", "add2", "residual"),
               ("norm2", "ffn", "hidden_states"), ("ffn", "add2", "mlp_output"))

    def norm(self):
        g = _Graph(self, "norm", "RMSNorm", "最后一维计算均方值，按 token 独立缩放。", self.prefix + "RMSNorm")
        x = self.x
        g.add("cast", "提高计算精度", "float32", "io", x, "保留原始数据类型，转换至 FP32。", ".to(torch.float32)")
        g.add("ms", "逐位置均方", "pow → mean", "norm", ["B", "S", 1],
              "每个位置的全部隐藏分量先平方再取平均，保留长度为 1 的末轴。", ".pow(2)")
        g.add("scale", "按均方根缩放", "x × rsqrt", "norm", x, "加上 ε 后求平方根倒数，广播至所有隐藏分量并与输入相乘。", "torch.rsqrt(")
        g.add("weight", "逐通道增益", "weight × x", "linear", x,
              f"恢复输入精度，乘以长度为 {self.hidden} 的可学习向量。", "self.weight *")
        g.wire(("cast", "ms", "x"), ("cast", "scale", "x"), ("ms", "scale", "variance"), ("scale", "weight", "scaled"))

    def position(self):
        g = _Graph(self, "position", "旋转位置编码", "动态缓存下位置从 P 递增至 P + S − 1。此处使用默认位置索引。",
                   self.prefix + "RotaryEmbedding")
        half = self.rope // 2
        g.add("ids", "位置索引", "unsqueeze", "io", [1, 1, "S"], "把位置索引展开为行向量。", "position_ids[:, None")
        g.add("freq", "逆频率", "inv_freq", "io", [1, half, 1], "每一对旋转分量使用一个频率。", "self.inv_freq[")
        g.add("angle", "旋转角", "matmul → transpose", "attn", [1, "S", half],
              "计算位置与逆频率的外积，再交换序列和频率轴。", "freqs =")
        g.add("duplicate", "展开角度", "cat", "reshape", [1, "S", self.rope],
              "把角度沿最后一轴拼接两次，配合向量的两个半区。", "torch.cat(")
        for name in ("cos", "sin"):
            g.add(name, name + " 系数", name, "attn", [1, "S", self.rope], "计算三角函数并应用配置中的缩放系数。", "emb." + name + "(")
        g.wire(("ids", "angle", "positions"), ("freq", "angle", "inv_freq"),
               ("angle", "duplicate", "freqs"), ("duplicate", "cos", "emb"), ("duplicate", "sin", "emb"))

    def attention(self):
        g = _Graph(self, "attention", "自注意力 · " + ("MLA" if self.ds else "Q / K / V"),
                   "沿箭头追踪每个分支。缓存形状按 Transformers 的 eager 路径推导，非推理引擎的物理显存布局。", self.attn)
        g.add("input", "注意力输入", "hidden_states", "io", self.x, "接收归一化后的隐藏状态。")
        if self.ds:
            self.mla(g)
        else:
            for key, count in (("q", self.heads), ("k", self.kv), ("v", self.kv)):
                letter = key.upper()
                proj = key + "_proj"
                match = "self." + proj + "("
                g.add(proj, letter + " 投影", proj, "linear", ["B", "S", count * self.dim],
                      f"每个 token 从 {self.hidden} 维投影为 {count} 个 {self.dim} 维的头。", match)
                norm = self.qwen and key != "v"
                instruction = f"先拆成 [B, S, {count}, {self.dim}]，"
                if norm:
                    instruction += f"对每个头的 {self.dim} 维做 RMSNorm，"
                g.add(key + "_heads", letter + " 分头", "view → " + ("norm → " if norm else "") + "transpose",
                      "reshape", ["B", count, "S", self.dim], instruction + "再交换序列轴和头轴。", match)
                g.wire(("input", proj, "hidden_states"), (proj, key + "_heads", letter))
            g.add("trig", "位置系数", "cos, sin", "io", [1, "S", self.dim],
                  "cos、sin 分别广播至所有注意力头，V 无需旋转。", "= position_embeddings", "position")
            for k, count in (("q", self.heads), ("k", self.kv)):
                g.add(k, k.upper() + " 旋转", "RoPE", "attn", ["B", count, "S", self.dim],
                      "将向量旋转到对应位置。x′ = x × cos + rotate_half(x) × sin，形状保持不变。",
                      "apply_rotary_pos_emb(")
                g.wire((k + "_heads", k, k.upper()), ("trig", k, "cos, sin"))
        for k, src, size in (("k", "k", self.dim), ("v", "v_heads", self.dv)):
            g.add(k + "_cache", k.upper() + " 缓存更新", "Cache.update", "cache", ["B", self.kv, self.span, size],
                  "动态缓存包含 P 个历史位置和本次 S 个位置。首次调用时 P 为 0。", "past_key_values.update(")
            g.wire((src, k + "_cache", k.upper()))
        g.add("core", "注意力计算", "eager attention", "attn", ["B", "S", self.heads, self.dv],
              "展开查看 QKᵀ、掩码、Softmax 和加权求和。融合内核可省略中间张量的实际写回。",
              "attention_interface(", "attention_core")
        g.add("merge", "合并注意力头", "reshape", "reshape", ["B", "S", self.heads * self.dv],
              f"把最后两轴合并成 {self.heads} × {self.dv} = {self.heads * self.dv}。", "attn_output.reshape(")
        g.add("out", "输出投影", "o_proj", "linear", self.x,
              f"映射回 {self.hidden} 维，准备与残差逐元素相加。", "self.o_proj(")
        g.wire(("q", "core", "query"), ("k_cache", "core", "key"), ("v_cache", "core", "value"),
               ("core", "merge", "attn_output"), ("merge", "out", "merged"))

    def mla(self, g):
        n, dim, r = self.heads, self.dim, self.rope
        rank = _positive(self.cfg, "kv_lora_rank")
        qrank = self.cfg.get("q_lora_rank")
        if qrank is not None:
            qrank = _positive(self.cfg, "q_lora_rank")
            g.add("q_low", "Q 低秩投影", "q_a_proj", "linear", ["B", "S", qrank], "压缩隐藏状态并归一化。", "self.q_a_proj(")
            g.wire(("input", "q_low", "hidden_states"))
        op = "q_b_proj" if qrank else "q_proj"
        g.add("q_proj", "Q 多头投影", op, "linear", ["B", "S", n * dim], "先得到全部头的查询向量。", "self." + op + "(")
        g.add("q_split", "分头与拆分", "view → split", "reshape", ["B", n, "S", dim],
              f"每个头保留 {self.nope} 维内容分量，仅对余下 {r} 维使用旋转编码。", "torch.split(q_states")
        g.add("kv_low", "压缩 KV", "kv_a_proj_with_mqa", "linear", ["B", "S", rank + r],
              f"拆成 {rank} 维 KV 潜变量与 {r} 维共享 K 位置分量。", "self.kv_a_proj_with_mqa(")
        g.add("latent", "KV 潜变量", "split", "reshape", ["B", "S", rank],
              "取低秩向量传入 RMSNorm。", "torch.split(compressed_kv")
        g.add("kv", "重建内容向量", "norm → kv_b_proj", "linear", ["B", n, "S", self.nope + self.dv],
              f"将低秩 KV 还原为 {n} 个头，每个头包含 K 内容分量与 V。", "self.kv_b_proj(")
        g.add("v_heads", "提取 V", "split", "reshape", ["B", n, "S", self.dv], "保留未旋转的值向量。", "torch.split(k_pass")
        g.add("kp", "提取 K 内容", "split", "reshape", ["B", n, "S", self.nope], "提取 K 内容分量。", "torch.split(k_pass")
        g.add("kr", "共享 K 位置", "split → view", "reshape", ["B", 1, "S", r], "旋转前仅有一个位置头。", "k_rot.view(")
        g.add("trig", "位置系数", "cos, sin", "io", [1, "S", r], "只旋转 Q 和 K 的位置分量。", "= position_embeddings", "position")
        rope = "apply_rotary_pos_emb" + ("_interleave" if self.cfg.get("rope_interleave") else "") + "("
        g.add("q_rot", "Q 位置旋转", "RoPE", "attn", ["B", n, "S", r], "对 Q 的位置分量应用旋转。", rope)
        g.add("k_rot", "K 位置旋转", "RoPE → expand", "attn", ["B", n, "S", r], "旋转后扩展到所有头。", rope)
        for k in ("q", "k"):
            g.add(k, k.upper() + " 拼接", "cat", "reshape", ["B", n, "S", dim],
                  f"拼接 {self.nope} 维内容和 {r} 维位置分量。", "torch.cat((" + k + "_pass")
        g.wire(("q_low" if qrank else "input", "q_proj", "query_input"), ("q_proj", "q_split", "q_states"),
               ("input", "kv_low", "hidden_states"), ("kv_low", "latent", "compressed_kv"),
               ("latent", "kv", "k_pass"), ("kv", "v_heads", "projected_kv"), ("kv", "kp", "projected_kv"),
               ("kv_low", "kr", "compressed_kv"), ("kr", "k_rot", "k_rot"),
               ("trig", "k_rot", "cos, sin"), ("trig", "q_rot", "cos, sin"),
               ("kp", "k", "k_pass"), ("k_rot", "k", "k_rot"), ("q_rot", "q", "q_rot"))
        for dst, label, size in (("q", "q_pass", self.nope), ("q_rot", "q_rot", r)):
            g.edges.append({"from": "q_split", "to": dst, "label": label, "shape": ["B", n, "S", size]})

    def attention_core(self):
        g = _Graph(self, "attention_core", "注意力内核 · eager",
                   "逻辑参考实现。FlashAttention 等后端会融合多个步骤，并可能避免完整注意力矩阵的物化。",
                   "eager_attention_forward")
        n, d, h = self.heads, self.dim, self.kv
        scores = ["B", n, "S", self.span]
        g.add("q", "查询向量", "query", "io", ["B", n, "S", d], "当前需要求解的 S 个位置。")
        for k, name, width in (("k", "key", d), ("v", "value", self.dv)):
            g.add(k, k.upper() + " 缓存", name, "cache", ["B", h, self.span, width], "包含历史位置和本次输入。")
            g.add(k + "_all", k.upper() + " 对齐查询头", "repeat_kv", "reshape", ["B", n, self.span, width],
                  f"每个 KV 头服务 {n // h} 个查询头。" + ("头数相等，直接返回。" if h == n else "先广播再合并头轴，缓存本身不扩容。"),
                  "repeat_kv(" + name)
            g.wire((k, k + "_all", name))
        g.add("scores", "缩放点积", "Q @ Kᵀ × scale", "attn", scores, f"消去头维度 {d}，每个查询得到一行覆盖全部键位置的分数。", "torch.matmul(query")
        g.add("mask", "可见范围", "causal_mask", "other", ["B", 1, "S", self.span],
              "此处假设显式加性掩码，沿头轴广播。若输入没有掩码则跳过。", "causal_mask =")
        g.add("masked", "遮挡不可见位置", "add", "add", scores, "将未来位置或被屏蔽位置的分数降至极小。", "+ causal_mask")
        g.add("prob", "归一化分数", "softmax", "attn", scores, "沿键位置轴以 FP32 计算概率，转回查询精度。推理时 dropout 关闭。", ".softmax(")
        g.add("sum", "加权汇聚", "A @ V", "attn", ["B", n, "S", self.dv], "对全部键位置求加权和，保留 V 的头维度。", "torch.matmul(attn_weights")
        g.add("out", "交换序列与头轴", "transpose", "reshape", ["B", "S", n, self.dv], "将头轴移到序列轴之后，接下来可合并所有头。", "attn_output.transpose(")
        g.wire(("q", "scores", "query"), ("k_all", "scores", "key_states"), ("scores", "masked", "scores"),
               ("mask", "masked", "causal_mask"), ("masked", "prob", "masked_scores"),
               ("prob", "sum", "attn_weights"), ("v_all", "sum", "value_states"), ("sum", "out", "attn_output"))

    def ffn(self, key, width, x):
        title = {"expert": "单个路由专家", "shared": "共享专家", "ffn": "门控前馈网络"}[key]
        g = _Graph(self, key, title, "两路并行投影在中间维度逐元素相乘。", self.prefix + "MLP")
        y = x[:-1] + [width]
        act = str(self.cfg.get("hidden_act") or "act_fn")
        g.add("input", "输入向量", "x", "io", x,
              "Tₑ 是本次分给该专家的 token 数，由实际路由决定。" if key == "expert" else "独立处理每个位置。")
        g.add("gate", "门控投影", "gate_proj", "linear", y, f"将 {self.hidden} 维映射到 {width} 维。", "self.gate_proj(")
        g.add("up", "内容投影", "up_proj", "linear", y, "使用独立权重投影到与门控分支相同的宽度。", "self.up_proj(")
        g.add("act", "门控激活", act, "ffn", y, f"逐元素应用 {act}，保留所有轴。", "self.act_fn(")
        g.add("mul", "逐元素门控", "multiply", "ffn", y, "乘以每个通道对应的门值。", "self.up_proj(")
        g.add("out", "降维投影", "down_proj", "linear", x, f"由 {width} 维回到 {self.hidden} 维。", "self.down_proj(")
        g.wire(("input", "gate", "x"), ("input", "up", "x"), ("gate", "act", "gate"),
               ("act", "mul", "activated"), ("up", "mul", "up"), ("mul", "out", "gated"))

    def router(self):
        cfg, ds = self.cfg, self.ds
        total = _positive(cfg, "n_routed_experts" if ds else "num_experts")
        k = _positive(cfg, "num_experts_per_tok")
        if k > total:
            raise ValueError("top-k exceeds number of experts")
        fn = self.prefix + ("MoE" if ds else "SparseMoeBlock")
        gate = "DeepseekV3TopkRouter" if ds else fn
        loop = fn + ".moe" if ds else fn
        g = _Graph(self, "router", "路由与专家计算",
                   f"每个 token 选择 {total} 个路由专家中的 {k} 个。Tₑ 随专家负载变化，所有路由专家的 Tₑ 之和为 B × S × {k}。", fn)
        flat, scores = ["B*S", self.hidden], ["B*S", total]
        selected, expert = ["B*S", k], ["Tₑ", self.hidden]
        g.add("input", "前馈输入", "hidden_states", "io", self.x, "输入按批次和序列排列。")
        g.add("flat", "展平 token", "view", "reshape", flat, "合并批次和序列轴。", "hidden_states.view(")
        g.add("logits", "专家打分", "linear" if ds else "gate", "linear", scores, "每个 token 得到一组专家分数。",
              "F.linear(" if ds else "self.gate(", fn=gate)
        g.add("scores", "路由分数", "sigmoid" if ds else "softmax", "moe", scores,
              "独立计算各专家分数。" if ds else "沿专家维做 FP32 Softmax。", ".sigmoid(" if ds else ".softmax(", fn=gate)
        g.add("topk", f"选出 {k} 个专家", "group top-k" if ds else "topk", "moe", selected,
              ("仅在选择时加入修正偏置。每组最高两个分数之和决定候选组，再选择组内专家。"
               if ds else "返回每个 token 的专家编号和原始路由概率，二者形状相同。"),
              "self.get_topk_indices(" if ds else "torch.topk(", fn=gate)
        norm = cfg.get("norm_topk_prob", True)
        weights = "对被选中的专家权重重新归一化。" if norm else "保留所选专家的原始概率。"
        g.add("weights", "专家权重", "gather × scale" if ds else "routing_weights", "moe", selected,
              ("从不含修正偏置的分数取值。" + weights + "再乘路由缩放系数。" if ds else weights + "转回输入精度。"),
              "self.routed_scaling_factor" if ds else ("routing_weights /=" if norm else "routing_weights.to("), fn=gate)
        g.add("assign", "专家分派掩码", "one_hot → permute", "reshape", [total, "B*S", k] if ds else [total, k, "B*S"],
              "把专家编号转换为独热向量，再把专家维放到最前。", "expert_mask.permute(" if ds else ".one_hot(", fn=loop)
        g.add("gather", "收集专家输入", "where → gather", "moe", expert, "按被分给专家 e 的位置提取对应 token。",
              "hidden_states[token_indices]" if ds else "hidden_states[None,", fn=loop)
        g.add("expert", "专家前馈", "expert MLP", "ffn", expert, "只处理当前专家收到的 Tₑ 个向量。",
              "expert(expert_input)" if ds else "expert_layer(", "expert", loop)
        g.add("weighted", "加权专家输出", "multiply", "moe", expert, "根据 token 和分派编号取对应权重，沿隐藏维广播。",
              "expert_output *" if ds else "expert_layer(", fn=loop)
        g.add("sum", "按位置累加", "index_add_", "add", flat,
              "将不同专家的结果写回相应 token 行，同一行的贡献相加。", ".index_add_(", fn=loop)
        g.add("restore", "恢复批次和序列", "reshape", "reshape", self.x, "将展平轴拆回 B 和 S。",
              "self.moe(" if ds else "final_hidden_states.reshape(")
        g.wire(("input", "flat", "hidden_states"), ("flat", "logits", "tokens"), ("logits", "scores", "router_logits"),
               ("scores", "topk", "scores"), ("topk", "assign", "indices"), ("topk", "weights", "indices" if ds else "top_values"),
               ("assign", "gather", "expert_mask"), ("flat", "gather", "tokens"), ("gather", "expert", "expert_input"),
               ("expert", "weighted", "expert_output"), ("weights", "weighted", "routing_weights"),
               ("weighted", "sum", "weighted_output"), ("sum", "restore", "combined"))
        if ds:
            g.add("shared", "共享专家", "shared_experts", "ffn", self.x, "所有 token 都通过共享专家分支。",
                  "self.shared_experts(", "shared")
            g.add("output", "融合共享分支", "add", "add", self.x, "将路由结果与共享分支逐元素相加。", "self.shared_experts(")
            g.wire(("scores", "weights", "scores"), ("input", "shared", "residuals"),
                   ("shared", "output", "shared"), ("restore", "output", "routed"))


def _overlay_prefix(cfg):
    model_type = cfg.get("model_type")
    if model_type and not isinstance(model_type, str):
        return None
    prefix = _FAMILIES.get(model_type.lower().replace("-", "_")) if model_type else None
    names = cfg.get("architectures") or []
    if not isinstance(names, (str, list, tuple)):
        return None
    architecture = names if isinstance(names, str) else next(iter(names), "")
    if not model_type:
        prefix = next((p for p in _FAMILIES.values() if architecture == p + "ForCausalLM"), None)
    if architecture and (not prefix or architecture != prefix + "ForCausalLM"):
        return None
    return prefix


def build(cfg, source):
    """Return JSON-serializable DAGs. Only show overlays for a matching implementation."""
    source = source or {}
    raw = _ast_graphs(source)
    root_fn = source.get("root") or ""
    raw_root = _symbol(root_fn) if _symbol(root_fn) in raw else next(iter(raw), "")
    prefix = _overlay_prefix(cfg)
    curated = {}
    if prefix and (not raw or root_fn == prefix + "ForCausalLM"):
        try:
            curated = _Decoder(cfg, source, prefix).make()
        except (ValueError, TypeError, KeyError):
            # Nonstandard configurations may still have useful source graphs.
            pass
    if curated and raw:
        # An incompatible revision must not silently display a different architecture.
        if any("line" not in n for g in curated.values() for n in g["nodes"]):
            curated = {}
    if curated:
        notice = ("按源码与配置推导" if raw else "未获取源码，仅按架构与配置估算")
        notice += "。形状对应未分片推理，使用 eager 注意力和完整动态 KV 缓存。"
        kinds = cfg.get("layer_types")
        if cfg.get("sliding_window") or isinstance(kinds, (list, tuple)) and "sliding_attention" in kinds:
            notice += "滑窗层的实际缓存和可见长度可能小于 P + S。"
        out = {"root": "model", "mode": "source+config" if raw else "config",
               "notice": notice, "graphs": {**curated, **raw}}
        if raw:
            out["astRoot"] = raw_root
        return out
    if raw_root:
        return {"root": raw_root, "graphs": raw, "mode": "source",
                "notice": "已解析 forward 的静态依赖。当前实现尚未覆盖此结构的维度推导，? 表示未知。"}
    return {"root": "", "graphs": {}, "mode": "unavailable",
            "notice": "未解析到对应的 forward，且没有可用的维度规则，无法可靠生成计算图。"}
