"""Bounded lexical clues for explicit HIP/CUDA global kernels, not a C++ compiler.

No macro expansion, dependence proof, launch/shape inference or arithmetic-policy
inference. A serial loop can be intentional. Verify the actual route and shape.
"""
from __future__ import annotations

import hashlib
import re

from .rules import finding

SUFFIXES = (".hip", ".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp")
# A noise filter for literal trip counts, not a hardware/wave-size claim.
SMALL_LOOP_LIMIT = 32
TOKEN = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|R"([^ ()\\\t\r\n]{0,16})\([\s\S]*?\)\1"|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_]\w*|\d+(?:[uUlL]+)?|==|!=|<=|>=|\+\+|--|\+=|-=|>>|<<|&&|\|\||[^\s]')


def _tokens(text):
    # Keep source offsets, but do not parse conditional compilation as semantics.
    text = re.sub(r"^[ \t]*\#(?:[^\n]*\\\n)*[^\n]*", lambda m: re.sub(r"[^\n]", " ", m[0]), text, flags=re.M)
    tokens, offsets = [], []
    for match in TOKEN.finditer(text):
        word = match[0]
        if word in {'"', "'"}:
            raise ValueError("unterminated native literal")
        if word.startswith(("//", "/*", '"', "'", 'R"')):
            continue
        tokens.append(word); offsets.append(match.start())
    pairs, stack = {}, []
    for i, token in enumerate(tokens):
        if token in "({[": stack.append(i)
        elif token in ")}]":
            if not stack or tokens[stack[-1]] != {")": "(", "}": "{", "]": "["}[token]:
                raise ValueError("unbalanced native delimiters")
            start = stack.pop(); pairs[start] = i
        if token in {'"', "'"} or (token == "/" and tokens[i:i+2] == ["/", "*"]):
            raise ValueError("unterminated native comment or literal")
    if stack: raise ValueError("unbalanced native delimiters")
    return tokens, offsets, pairs


def _end(tokens, pairs, start):
    if tokens[start] == "{": return pairs[start]
    if tokens[start] in {"for", "if", "while"} and tokens[start+1] == "(":
        return _end(tokens, pairs, pairs[start+1]+1)
    for i in range(start, len(tokens)):
        if tokens[i] == ";": return i
    raise ValueError("unterminated native statement")


def _extent(header):
    parts = " ".join(header).split(";")
    if len(parts) != 3: return None
    init = re.search(r"\b(\w+)\s*=\s*(\d+)\s*$", parts[0])
    if not init: return None
    var, start = init.groups()
    step = re.sub(r"\s", "", parts[2])
    if step not in {"++"+var, var+"++", var+"+=1"}: return None
    bound = re.fullmatch(r"\s*"+re.escape(var)+r"\s*(<|<=)\s*(\w+)\s*", parts[1])
    if not bound: return None
    op, value = bound.groups()
    return max(0, int(value)-int(start)+(op == "<=")) if value.isdecimal() else "unknown"


def analyze_native(text, path):
    try:
        tokens, offsets, pairs = _tokens(text)
        findings, kernels = [], []
        for at, token in enumerate(tokens):
            if token != "__global__": continue
            # Explicit void kernels only; declarations stop at ';', not a later body.
            j = at + 1
            while j < len(tokens) and tokens[j] not in {"{", ";"}: j += 1
            if j == len(tokens) or tokens[j] != "{": continue
            signature = tokens[at:j]
            if "void" not in signature: continue
            void = at + signature.index("void")
            if tokens[void+2] != "(": continue
            name, finish = tokens[void+1], pairs[j]
            kernels.append(name)
            body = tokens[j+1:finish]
            uses_index = any(t in {"threadIdx", "blockIdx"} for t in body)
            aliases = {"threadIdx.x"}
            # Only simple aliases derived from threadIdx.x, never a variable just
            # named 'lane'. Other aliases/early-return gates remain unknown.
            prefix = " ".join(body)
            for match in re.finditer(r"\b(?:int|unsigned|int32_t)\s+(\w+)\s*=\s*threadIdx\s*\.\s*x(?:\s*&\s*\d+)?\s*;", prefix):
                aliases.add(match[1])
            guards = []
            for i in range(j+1, finish):
                if tokens[i] == "if" and tokens[i+1] == "(":
                    close = pairs[i+1]
                    condition = "".join(tokens[i+2:close])
                    if any(condition in {a+"==0", "0=="+a} for a in aliases):
                        guards.append((i, _end(tokens, pairs, close+1), condition))
            for i in range(j+1, finish):
                if tokens[i] != "for" or tokens[i+1] != "(": continue
                close = pairs[i+1]
                extent = _extent(tokens[i+2:close])
                if extent is None or (isinstance(extent, int) and extent <= SMALL_LOOP_LIMIT): continue
                end = _end(tokens, pairs, close+1)
                gates = [g for g in guards if g[0] < i < g[1]]
                if not gates and uses_index: continue
                loop = tokens[close+1:end+1]
                if any(t in {"threadIdx", "blockIdx", "for", "while"} or t in aliases for t in loop): continue
                reduction = "+=" in loop or "fmaxf" in loop or "fminf" in loop
                rule = "PERF002" if gates and reduction else "PERF001"
                line = text.count("\n", 0, offsets[i]) + 1
                evidence = {"source_only": True, "extent": extent, "guard": gates[-1][2] if gates else None,
                            "literal_trip_count_noise_limit": SMALL_LOOP_LIMIT}
                item = finding(rule, "Serial loop under a lane/thread-zero guard; check cooperation and the required arithmetic order." if gates else
                               "Kernel has a long serial loop without visible grid/thread indexing; check independent axes and actual launch geometry.",
                               [evidence], confidence="heuristic", location={"path": path, "line": line, "symbol": name})
                item["source_span"] = [line, text.count("\n", 0, offsets[end])+1]
                identity = (rule, name, tokens[i:end+1], evidence["guard"])
                item["fingerprint"] = hashlib.sha256(repr(identity).encode()).hexdigest()
                findings.append(item)
        return {"status": "partial", "findings": findings, "kernels": kernels,
                "reason": "Lexical explicit-global kernels only; macros, templates, launch shape, dependencies and arithmetic contracts are not resolved."}
    except (ValueError, IndexError, RecursionError) as exc:
        return {"status": "error", "findings": [], "reason": str(exc)}
