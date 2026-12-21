"""Inspect Transformers forwards without importing torch or executing model code.

This is a static, single-module analysis. Branches represent possible definitions;
the extractor does not claim to resolve runtime dispatch or unroll loops.
"""
from __future__ import annotations

import ast
import hashlib
import os
import re
import urllib.request
from functools import lru_cache
from http.client import HTTPException
from importlib import metadata
from pathlib import Path

PIN = "v4.57.1"
MAX_BYTES = 1_500_000
MAX_FUNCTIONS, MAX_STEPS, MAX_LINES = 48, 160, 420
_SLUG = re.compile(r"[a-z][a-z0-9_]{0,79}")
_REF = re.compile(r"(?:v[0-9]+\.[0-9]+\.[0-9]+|[0-9a-f]{40})")
_DEF = (ast.FunctionDef, ast.AsyncFunctionDef)


def _unique(seq):
    return list(dict.fromkeys(seq))


def _identity(cfg):
    arch = cfg.get("architectures") or []
    if isinstance(arch, str):
        arch = [arch]
    if not isinstance(arch, (tuple, list)):
        raise ValueError("Invalid architecture list")
    names = [s for s in arch[:8] if isinstance(s, str) and s.isidentifier() and len(s) <= 128]
    if arch and not names:
        raise ValueError("Invalid class name")
    kind = cfg.get("model_type")
    if not kind and names:
        prefix = re.split(r"For[A-Z]|LMHeadModel$|Model$", names[0])[0]
        kind = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", prefix)
    if not isinstance(kind, str):
        return "", names
    slug = kind.lower().replace("-", "_")
    return (slug if _SLUG.fullmatch(slug) else ""), names


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


@lru_cache(maxsize=16)
def _fetch(relative):
    # Only a validated module name on a fixed release of Transformers. No
    # trust_remote_code, no auto_map, no model-repository scripts or credentials.
    url = f"https://raw.githubusercontent.com/huggingface/transformers/{PIN}/src/transformers/models/{relative}"
    with urllib.request.build_opener(_NoRedirect()).open(url, timeout=3) as resp:
        return _read(resp)


def _read(stream):
    data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or not data:
        raise ValueError("Invalid model source size")
    return data.decode("utf-8-sig")


def _load(relative):
    local = os.environ.get("TRANSFORMERS_MODELS_DIR")
    if local:
        with (Path(local) / relative).open("rb") as f:
            return _read(f), "local", os.environ.get("TRANSFORMERS_SOURCE_REF", "")
    try:
        dist = metadata.distribution("transformers")
        path = Path(dist.locate_file("transformers/models/" + relative))
        if path.is_file():
            with path.open("rb") as f:
                return _read(f), "installed", "v" + dist.version
    except metadata.PackageNotFoundError:
        pass
    if any(os.environ.get(k, "").lower() in {"1", "true", "yes", "on"}
           for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        raise FileNotFoundError("Offline")
    return _fetch(relative), "github", PIN


def _name(node):
    """Dotted call or indexed attribute, excluding arguments and indices."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return (_name(node.value) + "." + node.attr).lstrip(".")
    if isinstance(node, ast.Subscript):
        return _name(node.value)
    if isinstance(node, ast.Call):
        return _name(node.func) + "()"
    return ""


def _assigned(node):
    if isinstance(node, (ast.Tuple, ast.List)):
        return [k for n in node.elts for k in _assigned(n)]
    if isinstance(node, ast.Starred):
        return _assigned(node.value)
    if isinstance(node, (ast.Name, ast.Subscript, ast.Attribute)):
        return [_name(node)]
    return []


def _targets(stmt):
    if isinstance(stmt, ast.Assign):
        return [name for n in stmt.targets for name in _assigned(n)]
    if isinstance(stmt, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.For)):
        return _assigned(stmt.target)
    return []


def _merge(*mappings):
    """Join possible definitions on outgoing branches, preserving order."""
    joined = {}
    for mapping in mappings:
        for name, values in mapping.items():
            joined[name] = _unique(joined.get(name, []) + values)
    return joined


def _constructor_bindings(cls, known):
    init = next((s for s in cls.body if isinstance(s, _DEF) and s.name == "__init__"), None)
    bindings = {}
    if init:
        for stmt in ast.walk(init):
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign)) or stmt.value is None:
                continue
            # Includes ModuleList([Block(...) for i in ...]) and conditional
            # constructions of dense and sparse FFNs under the same attribute.
            classes = [_name(c.func) for c in ast.walk(stmt.value)
                       if isinstance(c, ast.Call) and _name(c.func) in known]
            for name in _targets(stmt):
                if classes:
                    bindings[name] = _unique(bindings.get(name, []) + classes)
    return bindings


def _walk(fn, lines, known, bindings):
    """Record data dependencies for each assignment, call and return."""
    params = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs,
                             fn.args.vararg, fn.args.kwarg) if a and a.arg not in ("self", "cls")]
    steps = []
    first = fn.lineno
    last = min(fn.end_lineno, first + MAX_LINES - 1)
    clipped = fn.end_lineno > last

    def emit(stmt, value, defs, aliases, guard, *, header=None):
        nodes = list(ast.walk(value)) if value else []
        reads = [n.id for n in nodes if isinstance(n, ast.Name) and n.id in defs and isinstance(n.ctx, ast.Load)]
        writes = _targets(stmt)
        if isinstance(stmt, ast.AugAssign):
            reads = writes + reads
        if isinstance(stmt, ast.Assign):
            for item in stmt.targets:
                if isinstance(item, ast.Subscript):
                    reads += [n.id for n in ast.walk(item) if isinstance(n, ast.Name) and n.id in defs]
        calls = _unique(_name(n.func) for n in nodes if isinstance(n, ast.Call))
        if isinstance(stmt, ast.Expr) and isinstance(value, ast.Call):
            # PyTorch's trailing underscore denotes mutation (index_add_ etc.).
            method = value.func
            if isinstance(method, ast.Attribute) and method.attr.endswith("_"):
                base = _name(method.value)
                if base in defs:
                    writes.append(base)
        reads = _unique(reads)
        writes = _unique(k for k in writes if k and k != "_")
        resolved = _unique(name for c in calls for name in aliases.get(c, [c] if c in known else []))
        line = stmt.lineno
        row = dict(line=line, end=stmt.end_lineno if header is None else line,
                   expr=(ast.unparse(stmt) if header is None else header)[:2400],
                   reads=reads, writes=writes, calls=calls,
                   sources={k: defs.get(k, []) for k in reads},
                   target=resolved[0] if resolved else "", targets=resolved)
        if guard:
            row["guard"] = guard[:360]
        steps.append(row)
        # Alias bindings cover Python function references, experts[i], and
        # for layer in self.layers. A module's *result* is not itself callable.
        ref = _name(value)
        linked = aliases.get(ref, [ref] if ref in known else [])
        if (isinstance(stmt, ast.For) and isinstance(value, ast.Call)
                and ref == "enumerate()" and value.args):
            linked = aliases.get(_name(value.args[0]), [])
        for k in writes:
            defs[k] = [line]
            aliases[k] = linked if k == writes[-1] else []

    def block(stmts, defs, aliases, outer=""):
        nonlocal clipped
        for stmt in stmts:
            if len(steps) >= MAX_STEPS or stmt.end_lineno > last:
                clipped = True
                break
            if isinstance(stmt, (ast.If, ast.For, ast.While)):
                if isinstance(stmt, ast.For):
                    cond = "for " + ast.unparse(stmt.target) + " in " + ast.unparse(stmt.iter)
                else:
                    cond = ast.unparse(stmt.test)
                    for op in ast.walk(stmt.test):
                        if isinstance(op, ast.NamedExpr):
                            emit(op, op.value, defs, aliases, outer)
                left, links = defs.copy(), aliases.copy()
                if isinstance(stmt, ast.For):
                    emit(stmt, stmt.iter, left, links, outer, header=cond + ":")
                guard = (outer + " / " if outer else "") + cond
                block(stmt.body, left, links, guard)
                if stmt.orelse:
                    block(stmt.orelse, defs, aliases, (outer + " / " if outer else "") + "else " + cond)
                defs.update(_merge(left, defs))
                aliases.update(_merge(links, aliases))
            elif isinstance(stmt, ast.With):
                block(stmt.body, defs, aliases, outer)
            elif isinstance(stmt, ast.Try):
                outcomes = []
                for branch in [stmt.body + stmt.orelse] + [h.body for h in stmt.handlers]:
                    d, a = defs.copy(), aliases.copy()
                    block(branch, d, a, outer)
                    outcomes.append((d, a))
                defs.update(_merge(*(d for d, _ in outcomes)))
                aliases.update(_merge(*(a for _, a in outcomes)))
                block(stmt.finalbody, defs, aliases, outer)
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return, ast.Expr)):
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                    continue  # keep docstrings in code but not in the dataflow
                emit(stmt, stmt.value, defs, aliases, outer)
                if isinstance(stmt, ast.Return):
                    break
            elif not isinstance(stmt, (ast.Raise, ast.Pass, ast.Break, ast.Continue, ast.Assert)):
                clipped = True

    block(fn.body, {p: [0] for p in params}, bindings.copy())
    return dict(line=first, end=last, code="\n".join(lines[first-1:last]), params=params,
                steps=steps, truncated=clipped)


@lru_cache(maxsize=16)
def _parse(text, names, slug):
    tree = ast.parse(text)
    lines = text.splitlines()
    functions, owners, classes = {}, {}, {}
    for node in tree.body:
        if isinstance(node, _DEF):
            functions[node.name] = node
        elif isinstance(node, ast.ClassDef):
            classes[node.name] = node
            for method in node.body:
                if not isinstance(method, _DEF) or method.name.startswith("__"):
                    continue
                key = node.name if method.name == "forward" else node.name + "." + method.name
                functions[key] = method
                owners[key] = node.name

    candidates = [name for name in classes if name in functions]
    root = next((name for name in names if name in candidates), "")
    if not names:
        prefix = slug.replace("_", "")
        root = next((name for suffix in ("ForCausalLM", "ForConditionalGeneration", "Model")
                     for name in candidates if name.lower().replace("_", "") == prefix + suffix.lower()), "")
    if not root:
        raise LookupError("No matching class.forward in the selected Transformers module")

    todo, result, cache = [root], {}, {}
    while todo and len(result) < MAX_FUNCTIONS:
        key = todo.pop(0)
        if key in result:
            continue
        owner = owners.get(key)
        if owner and owner not in cache:
            bindings = _constructor_bindings(classes[owner], candidates)
            bindings.update({"self." + functions[k].name: [k] for k in owners if owners[k] == owner})
            cache[owner] = bindings
        info = _walk(functions[key], lines, functions, cache.get(owner, {}))
        result[key] = info
        for step in info["steps"]:
            for k in step["targets"]:
                if k not in result and k not in todo:
                    todo.append(k)
    limited = bool(todo) or any(f["truncated"] for f in result.values())
    notice = []
    for line in lines[:60]:
        if line and not line.startswith("#"):
            break
        if notice or "copyright" in line.lower() or "license" in line.lower():
            notice.append(line)
    return root, result, limited, "\n".join(notice).strip()


def extract(cfg):
    """Return JSON-compatible source evidence or an explicit unavailable status.

    Set TRANSFORMERS_MODELS_DIR for an authoritative local source tree and
    TRANSFORMERS_SOURCE_REF for its matching vX.Y.Z tag or commit. Otherwise
    inspect the installed distribution, then the pinned GitHub release.
    """
    out = dict(status="unavailable", origin="", version="", url="", file="", root="",
               message="", functions={}, notice="", license_url="", digest="")
    try:
        slug, names = _identity(cfg)
        if not slug:
            raise ValueError("Missing or invalid Transformers model type")
        filename = f"modeling_{slug}.py"
        relative = slug + "/" + filename
        out["file"] = filename
        text, origin, version = _load(relative)
        url = ""
        if _REF.fullmatch(version):
            url = ("https://github.com/huggingface/transformers/blob/"
                   + version + "/src/transformers/models/" + relative)
        out.update(origin=origin, version=version[:80], url=url,
                   digest=hashlib.sha256(text.encode()).hexdigest())
        root, funcs, partial, notice = _parse(text, tuple(names), slug)
        license_url = "https://www.apache.org/licenses/LICENSE-2.0" if "Apache" in notice else ""
        if not notice and url:
            # Some generated modeling_*.py files only have a generation marker.
            notice = f"Hugging Face Transformers {version} · {relative}"
            license_url = f"https://github.com/huggingface/transformers/blob/{version}/LICENSE"
        out.update(status="partial" if partial else "ok", root=root, functions=funcs, notice=notice,
                   message="Static extraction limited by unsupported syntax or source size." if partial else "",
                   license_url=license_url)
    except LookupError:
        out["message"] = "No matching forward in the selected Transformers source."
    except (OSError, HTTPException, SyntaxError, ValueError, RecursionError, TypeError, AttributeError):
        out["message"] = "No readable Transformers module for this model. Check the version or local source directory."
    return out
