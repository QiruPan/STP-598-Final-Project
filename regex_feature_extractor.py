# regex_feature_extractor.py
# -*- coding: utf-8 -*-
"""
正则/启发式版本的代码特征提取 —— 用于 Joern 不可用或解析失败时 fallback。
保持与上一版代码的输出结构完全兼容：
{
    "control_flow": {...},
    "data_flow": {...},
    "code_attributes": {...},
    "snippet": "...",
    "feature_summary": "..."
}
"""

import re
from typing import Dict, Any, List, Optional

# === 语言特定危险 API / 函数 ===

DANGEROUS_C_FUNCS = [
    "strcpy", "strcat", "sprintf", "vsprintf", "gets",
    "scanf", "sscanf",
    "memcpy", "memmove",
    "strncpy", "snprintf",
    "system", "popen", "execve", "execl", "execvp"
]

MEMORY_C_FUNCS = [
    "malloc", "calloc", "realloc", "free",
    "new", "delete", "memset", "memcpy", "memmove"
]

TAINT_SOURCES_C = [
    "gets", "fgets", "scanf", "sscanf",
    "read", "recv", "getline",
    "getenv"
]

TAINT_SINKS_C = [
    "system", "popen", "execve", "execl", "execvp",
    "fprintf", "sprintf", "snprintf", "vsprintf",
    "write", "send", "sendto"
]

# Python
PY_TAINT_SOURCES = [
    "input", "request.args.get", "request.form.get",
    "request.GET.get", "request.POST.get",
    "flask.request.args.get", "flask.request.form.get"
]

PY_TAINT_SINKS = [
    "eval", "exec",
    "os.system", "subprocess.call", "subprocess.Popen", 
    "subprocess.run",
    "cursor.execute", "cursor.executemany",
    "pickle.loads", "yaml.load"
]

# Java
JAVA_SOURCES = ["getParameter", "getHeader", "getCookies", "getInputStream", "getReader"]
JAVA_SINKS   = ["Runtime.getRuntime().exec", "executeQuery", "executeUpdate", "execute"]

# JS
JS_SOURCES = ["location.href", "location.search", "document.cookie"]
JS_SINKS   = ["eval", "Function", "innerHTML", "document.write"]


# === 工具函数 ===

def strip_blank(code: str) -> List[str]:
    lines = []
    for line in code.splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#"):
            continue
        lines.append(line)
    return lines


def match_calls(code: str, keywords: List[str]) -> List[str]:
    found = set()
    for k in keywords:
        if re.search(r"\b" + re.escape(k) + r"\s*\(", code):
            found.add(k)
    return sorted(found)


def extract_snippet(code: str, keywords: List[str], max_lines: int = 8) -> str:
    lines = code.splitlines()
    result = []
    for line in lines:
        if any(k in line for k in keywords):
            result.append(line.rstrip())
        if len(result) >= max_lines:
            break
    if not result:
        result = lines[:max_lines]
    snippet = "\n".join(result)
    if len(snippet) > 500:
        snippet = snippet[:480] + " ..."
    return snippet


# === 控制流特征（通用） ===

def control_flow_features(code: str) -> Dict[str, Any]:
    lines = strip_blank(code)
    loc = max(len(lines), 1)

    control_keywords = re.findall(
        r"\b(if|for|while|switch|case|catch|else|elif|try|except)\b",
        code
    )
    logical_ops = code.count("&&") + code.count("||") + code.count("?") \
                  + code.count(" and ") + code.count(" or ")

    cyclomatic = 1 + len(control_keywords) + logical_ops

    summary = (
        f"圈复杂度≈{cyclomatic}；"
        f"控制结构数={len(control_keywords)}；"
        f"逻辑运算≈{logical_ops}；"
        f"LOC≈{loc}；"
        f"分支密度≈{(len(control_keywords)+logical_ops)/loc:.3f}。"
    )

    return {
        "cyclomatic_complexity": cyclomatic,
        "branch_count": len(control_keywords) + logical_ops,
        "loc": loc,
        "branch_density": (len(control_keywords) + logical_ops) / loc,
        "control_keywords": list(set(control_keywords)),
        "summary": summary,
    }


# === 数据流特征（按语言规则） ===

def data_flow_features(code: str, lang: str) -> Dict[str, Any]:
    if lang == "c_cpp":
        sources_list, sinks_list = TAINT_SOURCES_C, TAINT_SINKS_C
    elif lang == "python":
        sources_list, sinks_list = PY_TAINT_SOURCES, PY_TAINT_SINKS
    elif lang == "java":
        sources_list, sinks_list = JAVA_SOURCES, JAVA_SINKS
    elif lang == "javascript":
        sources_list, sinks_list = JS_SOURCES, JS_SINKS
    else:
        sources_list, sinks_list = [], []

    sources = match_calls(code, sources_list)
    sinks   = match_calls(code, sinks_list)

    source_examples = [l.strip() for l in code.splitlines() if any(s in l for s in sources)][:3]
    sink_examples   = [l.strip() for l in code.splitlines() if any(s in l for s in sinks)][:3]

    has_flow = bool(sources and sinks)

    if has_flow:
        summary = (
            f"检测到污点源 ({', '.join(sources)}) 与敏感汇 ({', '.join(sinks)})，"
            f"存在潜在数据流关系（启发式检测）。"
        )
    elif sources:
        summary = f"检测到污点源 {sources}，未检测到敏感汇。"
    elif sinks:
        summary = f"检测到敏感汇 {sinks}，未检测到污点源。"
    else:
        summary = "未检测到典型污点源或敏感汇。"

    return {
        "sources": sources,
        "sinks": sinks,
        "has_taint_flow": has_flow,
        "source_examples": source_examples,
        "sink_examples": sink_examples,
        "summary": summary,
    }


# === 代码属性特征 ===

def code_attribute_features(code: str, lang: str) -> Dict[str, Any]:
    if lang == "c_cpp":
        dangerous = match_calls(code, DANGEROUS_C_FUNCS)
        mem_funcs = match_calls(code, MEMORY_C_FUNCS)
        ptr_ops = code.count("*")
        arr_ops = code.count("[")
    elif lang == "python":
        dangerous = match_calls(code, ["eval", "exec", "os.system", "pickle.loads", "yaml.load"])
        mem_funcs, ptr_ops, arr_ops = [], 0, 0
    elif lang == "java":
        dangerous = match_calls(code, ["Runtime.getRuntime().exec", "ObjectInputStream.readObject"])
        mem_funcs, ptr_ops, arr_ops = [], 0, 0
    elif lang == "javascript":
        dangerous = match_calls(code, ["eval", "Function", "innerHTML", "document.write"])
        mem_funcs, ptr_ops, arr_ops = [], 0, 0
    else:
        dangerous, mem_funcs, ptr_ops, arr_ops = [], [], 0, 0

    summary = []
    if dangerous:
        summary.append("危险 API: " + ", ".join(dangerous))
    if mem_funcs:
        summary.append("内存操作函数: " + ", ".join(mem_funcs))
    if ptr_ops or arr_ops:
        summary.append(f"C/C++ 指针/数组操作('*'={ptr_ops}, '['={arr_ops})")

    if not summary:
        summary = ["未检测到明显危险 API / 函数"]

    return {
        "dangerous_functions": dangerous,
        "memory_functions": mem_funcs,
        "pointer_ops": ptr_ops,
        "array_index_ops": arr_ops,
        "summary": "；".join(summary),
    }


# === 主入口（用于 fallback） ===

def extract_regex_features(code: str, lang: str) -> Dict[str, Any]:
    print("Joern CPG 构建失败，开始正则/启发式特征抽取...")
    cf = control_flow_features(code)
    df = data_flow_features(code, lang)
    ca = code_attribute_features(code, lang)

    # snippet 优先含危险 API
    keywords = []
    keywords += DANGEROUS_C_FUNCS + TAINT_SINKS_C
    keywords += PY_TAINT_SINKS + JAVA_SINKS + JS_SINKS

    snippet = extract_snippet(code, keywords)

    # 新增：简单版 embed_text
    embed_parts = [
        f"CF_LOC {cf.get('loc', 0)} CF_BRANCHES {cf.get('branch_count', 0)}",
        "DF_SOURCES " + " ".join(df.get("sources", [])),
        "DF_SINKS " + " ".join(df.get("sinks", [])),
        "CA_DANGEROUS " + " ".join(ca.get("dangerous_functions", [])),
        "CA_MEMORY " + " ".join(ca.get("memory_functions", [])),
    ]
    embed_text = "\n".join(p for p in embed_parts if p.strip()) + "\n\n" + snippet

    feature_summary = (
        f"【控制流特征】{cf['summary']}\n"
        f"【数据流特征】{df['summary']}\n"
        f"【代码属性】{ca['summary']}\n"
        f"【关键代码片段】\n{snippet}"
    )

    return {
        "control_flow": cf,
        "data_flow": df,
        "code_attributes": ca,
        "snippet": snippet,
        "feature_summary": feature_summary,
        "embed_text": embed_text,   # 保持字段一致
        # regex 版没有 graph，就先不返回
    }
