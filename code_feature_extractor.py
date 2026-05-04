# code_feature_extractor.py
# -*- coding: utf-8 -*-
"""
利用 Joern 的 CPG 来提取多语言代码特征：
- 控制流特征：基于 CFG 节点 / 边数、粗略圈复杂度等
- 数据流特征：基于 REACHING_DEF / DDG 边，估计源到汇路径
- 代码属性：根据 CALL 节点的 METHOD_FULL_NAME / NAME 识别危险 API

对外 API：
    extract_semantic_features(code: str, lang: Optional[str]) -> Dict[str, Any]

返回结构保持为：
    {
        "control_flow": {...},
        "data_flow": {...},
        "code_attributes": {...},
        "snippet": "关键代码片段",
        "feature_summary": "适合向量化的摘要文本"
    }
"""

import json
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict, deque
from typing import Dict, Any, List, Optional, Tuple
from regex_feature_extractor import extract_regex_features

# ========= 一些语言通用的小工具 =========

def _strip_comments_and_blank(code: str) -> List[str]:
    """粗略去掉空行和单行注释，用于 LOC 统计兜底。"""
    lines = []
    for line in code.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("//") or s.startswith("#"):
            continue
        if s.startswith("/*") and s.endswith("*/"):
            continue
        lines.append(line)
    return lines


def _extract_key_snippet_from_nodes(
    nodes: Dict[int, Dict[str, Any]],
    suspicious_node_ids: List[int],
    max_len: int = 500
) -> str:
    """优先从可疑节点的 CODE 属性里拼 snippet, 不足再补原始 CODE。"""
    snippets: List[str] = []
    for nid in suspicious_node_ids:
        node = nodes.get(nid, {})
        code = node.get("CODE") or node.get("code") or ""
        if code:
            snippets.append(code.strip())
        if len(" \n".join(snippets)) > max_len:
            break

    snippet = "\n".join(snippets).strip()
    if len(snippet) > max_len:
        snippet = snippet[: max_len - 20] + " ..."
    return snippet


def _fallback_snippet(code: str, max_lines: int = 8) -> str:
    """当 CPG 中找不到合适 snippet 时，退回源代码前几行。"""
    lines = code.splitlines()
    snippet = "\n".join(l.rstrip() for l in lines[:max_lines])
    if len(snippet) > 500:
        snippet = snippet[:480] + " ..."
    return snippet


def _normalize_lang(lang: Optional[str]) -> str:
    if not lang:
        return "generic"
    l = lang.lower()
    if l in ("c", "cpp", "c++", "c/c++", "c_cpp"):
        return "c_cpp"
    if l in ("py", "python"):
        return "python"
    if l in ("java",):
        return "java"
    if l in ("js", "javascript", "node", "nodejs"):
        return "javascript"
    return "generic"


def _joern_lang_name(lang_norm: str) -> Optional[str]:
    """
    把我们内部的 lang 标识映射到 joern-parse 的 --language 参数。
    如果返回 None，则让 joern 自己推断（不显式传 --language）。
    """
    mapping = {
        "c_cpp": "c",
        "java": "javasrc",
        "python": "pythonsrc",
        "javascript": "jssrc",
    }
    return mapping.get(lang_norm)


# ========= Joern 后端封装 =========

class JoernBackend:
    """用 joern-parse + joern-vectors 从字符串代码构建 CPG"""

    def __init__(self) -> None:
        self.joern_parse = shutil.which("joern-parse")
        print("[JoernBackend] joern-parse =", self.joern_parse)
        self.joern_vectors = shutil.which("joern-vectors")
        print("[JoernBackend] joern-vectors =", self.joern_vectors)
        self.enabled = bool(self.joern_parse and self.joern_vectors)
        print("_joern_backend.enabled:",self.enabled)

    def build_cpg(self, code: str, lang_norm: str) -> Optional[Dict[str, Any]]:
        """
        把 code 写入临时源码文件，调用 joern-parse + joern-vectors，
        返回 { "nodes": {id: {...}}, "edges": [ {...}, ... ] } 结构。
        任何失败/超时都返回 None，让上层走降级路径（regex features）。
        """
        if not self.enabled:
            return None

        tempdir = tempfile.mkdtemp(prefix="joern_cpg_")
        source_ext = {
            "c_cpp": ".c",
            "java": ".java",
            "python": ".py",
            "javascript": ".js",
        }.get(lang_norm, ".txt")

        src_path = os.path.join(tempdir, f"snippet{source_ext}")
        cpg_path = os.path.join(tempdir, "snippet.cpg.bin")

        with open(src_path, "w", encoding="utf-8") as f:
            f.write(code)

        parse_proc = None
        vectors_proc = None

        try:
            # 1) joern-parse：生成 cpg.bin
            cmd = [self.joern_parse, src_path, "-o", cpg_path]
            lang_for_joern = _joern_lang_name(lang_norm)
            if lang_for_joern is not None:
                cmd.extend(["--language", lang_for_joern])

            parse_proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60,
            )

            if parse_proc.returncode != 0 or (not os.path.exists(cpg_path)):
                print("[JoernBackend] joern-parse failed rc=", parse_proc.returncode)
                if parse_proc.stderr:
                    print("[JoernBackend] joern-parse stderr:\n", parse_proc.stderr[:2000])
                return None

            # 2) joern-vectors：导出 JSON
            vectors_proc = subprocess.run(
                [self.joern_vectors, cpg_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60,
            )

            if vectors_proc.returncode != 0:
                print("[JoernBackend] joern-vectors failed rc=", vectors_proc.returncode)
                if vectors_proc.stderr:
                    print("[JoernBackend] joern-vectors stderr:\n", vectors_proc.stderr[:2000])
                return None

            out = (vectors_proc.stdout or "").strip()
            if not out:
                print("[JoernBackend] joern-vectors empty stdout")
                return None

            try:
                data = json.loads(out)
            except Exception as e:
                print("[JoernBackend] json.loads failed:", repr(e))
                print("[JoernBackend] stdout head:\n", out[:2000])
                return None

            # 3) 规整 nodes / edges
            raw_nodes = data.get("vectors", []) or []
            raw_edges = data.get("edges", []) or []

            nodes: Dict[int, Dict[str, Any]] = {}
            for n in raw_nodes:
                try:
                    nid = int(n.get("id"))
                except Exception:
                    continue
                nodes[nid] = n

            edges: List[Dict[str, Any]] = []
            for e in raw_edges:
                try:
                    src = int(e.get("src"))
                    dst = int(e.get("dst"))
                except Exception:
                    continue
                label = e.get("label") or e.get("LABEL") or ""
                edges.append({"src": src, "dst": dst, "label": label})

            return {"nodes": nodes, "edges": edges}

        except subprocess.TimeoutExpired as e:
            print("[JoernBackend] timeout:", e)
            return None
        except Exception as e:
            print("[JoernBackend] exception:", repr(e))
            if parse_proc is not None:
                print("[JoernBackend] parse rc:", parse_proc.returncode)
                if parse_proc.stderr:
                    print("[JoernBackend] parse stderr:\n", parse_proc.stderr[:2000])
            if vectors_proc is not None:
                print("[JoernBackend] vectors rc:", vectors_proc.returncode)
                if vectors_proc.stderr:
                    print("[JoernBackend] vectors stderr:\n", vectors_proc.stderr[:2000])
            return None
        finally:
            try:
                shutil.rmtree(tempdir, ignore_errors=True)
            except Exception:
                pass


# ========= 语言特定的 Source / Sink / 危险 API 列表 =========

DANGEROUS_C_FUNCS = [
    "strcpy", "strcat", "sprintf", "vsprintf", "gets",
    "scanf", "sscanf",
    "memcpy", "memmove",
    "strncpy", "snprintf",
    "system", "popen", "execve", "execl", "execvp",
]

MEMORY_C_FUNCS = [
    "malloc", "calloc", "realloc", "free",
    "new", "delete", "memset", "memcpy", "memmove",
]

TAINT_SOURCES_C = [
    "gets", "fgets", "scanf", "sscanf",
    "read", "recv", "getline",
    "getenv",
]

TAINT_SINKS_C = [
    "system", "popen", "execve", "execl", "execvp",
    "fprintf", "sprintf", "snprintf", "vsprintf",
    "write", "send", "sendto",
]

PY_TAINT_SOURCES = [
    "input",
    "request.args.get", "request.form.get", "request.GET.get", "request.POST.get",
    "flask.request.args.get", "flask.request.form.get",
]

PY_TAINT_SINKS = [
    "eval", "exec",
    "os.system", "subprocess.call", "subprocess.Popen", "subprocess.run",
    "cursor.execute", "cursor.executemany",
    "pickle.loads", "yaml.load",
]

JAVA_SOURCES = [
    "getParameter", "getHeader", "getCookies",
    "getInputStream", "getReader",
]

JAVA_SINKS = [
    "Runtime.getRuntime().exec",
    "executeQuery", "executeUpdate", "execute",
]

JS_SOURCES = [
    "location.href", "location.search", "document.cookie",
    "localStorage.getItem", "sessionStorage.getItem",
]

JS_SINKS = [
    "eval", "Function", "setTimeout", "setInterval",
    "innerHTML", "outerHTML", "document.write",
]


# ========= CPG 级特征抽取 =========

def _extract_control_flow_from_cpg(nodes: Dict[int, Dict[str, Any]],
                                   edges: List[Dict[str, Any]],
                                   code: str) -> Dict[str, Any]:
    # CFG 节点 / 边
    cfg_nodes = set()
    cfg_edges = []
    for e in edges:
        if e.get("label") == "CFG":
            cfg_edges.append((e["src"], e["dst"]))
            cfg_nodes.add(e["src"])
            cfg_nodes.add(e["dst"])

    N_cfg = max(len(cfg_nodes), 1)
    E_cfg = len(cfg_edges)

    # McCabe 圈复杂度粗略：M = E - N + 2P，单函数近似 P=1
    cyclomatic = E_cfg - N_cfg + 2

    # LOC（用 CPG 的 CODE 可能不可靠，这里兜底用源代码）
    loc = max(len(_strip_comments_and_blank(code)), 1)
    branch_density = E_cfg / float(loc)

    # 粗略统计控制结构节点：label=CONTROL_STRUCTURE
    control_keywords = []
    for n in nodes.values():
        if n.get("label") in ("CONTROL_STRUCTURE", "ControlStructure"):
            kind = n.get("CONTROL_STRUCTURE_TYPE") or n.get("CONTROL_STRUCTURE_KIND") or ""
            if kind:
                control_keywords.append(str(kind))

    summary = (
        f"基于 CPG/CFG 估计圈复杂度约为 {cyclomatic}，"
        f"CFG 节点数 {N_cfg}，CFG 边数 {E_cfg}，"
        f"按源代码统计 LOC≈{loc}，分支密度约为 {branch_density:.3f}。"
    )

    return {
        "cyclomatic_complexity": cyclomatic,
        "cfg_nodes": N_cfg,
        "cfg_edges": E_cfg,
        "loc": loc,
        "branch_density": branch_density,
        "control_keywords": sorted(set(control_keywords)),
        "summary": summary,
    }


def _extract_data_flow_from_cpg(
    nodes: Dict[int, Dict[str, Any]],
    edges: List[Dict[str, Any]],
    lang_norm: str,
) -> Dict[str, Any]:
    # 1) 基于语言选择 source / sink 名单
    if lang_norm == "c_cpp":
        sources_list = TAINT_SOURCES_C
        sinks_list = TAINT_SINKS_C
    elif lang_norm == "python":
        sources_list = PY_TAINT_SOURCES
        sinks_list = PY_TAINT_SINKS
    elif lang_norm == "java":
        sources_list = JAVA_SOURCES
        sinks_list = JAVA_SINKS
    elif lang_norm == "javascript":
        sources_list = JS_SOURCES
        sinks_list = JS_SINKS
    else:
        sources_list = []
        sinks_list = []

    if not sources_list and not sinks_list:
        return {
            "sources": [],
            "sinks": [],
            "has_taint_flow": False,
            "source_examples": [],
            "sink_examples": [],
            "summary": "未指定语言或无 Source/Sink 列表，数据流分析仅做占位。",
        }

    # 2) 找出 CPG 中的 CALL 节点及其名称
    source_nodes: List[int] = []
    sink_nodes: List[int] = []
    source_examples: List[str] = []
    sink_examples: List[str] = []

    def node_call_name(n: Dict[str, Any]) -> str:
        # Joern 通常有 NAME / METHOD_FULL_NAME / CODE 等字段
        return (
            n.get("METHOD_FULL_NAME")
            or n.get("NAME")
            or n.get("name")
            or ""
        )

    for nid, n in nodes.items():
        if n.get("label") not in ("CALL", "Call"):
            continue
        name = node_call_name(n)
        if not name:
            continue

        for s in sources_list:
            if s in name:
                source_nodes.append(nid)
                code = n.get("CODE") or n.get("code") or ""
                if code and len(source_examples) < 3:
                    source_examples.append(code.strip())
                break

        for k in sinks_list:
            if k in name:
                sink_nodes.append(nid)
                code = n.get("CODE") or n.get("code") or ""
                if code and len(sink_examples) < 3:
                    sink_examples.append(code.strip())
                break

    # 3) 基于 REACHING_DEF / DDG 边做一个简单的 source->sink 可达分析
    adj: Dict[int, List[int]] = defaultdict(list)
    for e in edges:
        if e.get("label") in ("REACHING_DEF", "DDG", "DATA_CFG"):
            adj[e["src"]].append(e["dst"])

    has_taint_flow = False
    if source_nodes and sink_nodes and adj:
        sink_set = set(sink_nodes)
        visited = set()
        dq: deque[int] = deque(source_nodes)
        visited.update(source_nodes)

        while dq and not has_taint_flow:
            cur = dq.popleft()
            if cur in sink_set:
                has_taint_flow = True
                break
            for nxt in adj.get(cur, []):
                if nxt not in visited:
                    visited.add(nxt)
                    dq.append(nxt)

    # 4) 文本描述
    src_names = sorted(set(sources_list)) if source_nodes else []
    sink_names = sorted(set(sinks_list)) if sink_nodes else []

    if has_taint_flow:
        summary = (
            f"在 CPG 数据流图中检测到从污点源 ({', '.join(src_names)}) "
            f"到敏感汇 ({', '.join(sink_names)}) 的可达路径。"
        )
    elif source_nodes and sink_nodes:
        summary = (
            f"同时检测到污点源 ({', '.join(src_names)}) 和敏感汇 ({', '.join(sink_names)}), "
            f"但在当前 REACHING_DEF/DDG 图中未发现直接可达路径（可能存在更复杂路径或分析限制）。"
        )
    elif source_nodes:
        summary = f"检测到污点源调用 ({', '.join(src_names)}), 但未检测到敏感汇。"
    elif sink_nodes:
        summary = f"检测到敏感汇调用 ({', '.join(sink_names)}), 但未检测到污点源。"
    else:
        summary = "未在 CPG 中检测到预设的污点源或敏感汇调用。"

    return {
        "sources": src_names,
        "sinks": sink_names,
        "has_taint_flow": has_taint_flow,
        "source_examples": source_examples,
        "sink_examples": sink_examples,
        "summary": summary,
    }


def _extract_code_attributes_from_cpg(
    nodes: Dict[int, Dict[str, Any]],
    edges: List[Dict[str, Any]],
    lang_norm: str,
) -> Dict[str, Any]:
    """根据 CALL 节点 & 语言特定危险 API 统计代码属性特征。"""

    dangerous_funcs: List[str] = []
    memory_funcs: List[str] = []

    if lang_norm == "c_cpp":
        danger_list = DANGEROUS_C_FUNCS
        mem_list = MEMORY_C_FUNCS
    elif lang_norm == "python":
        danger_list = ["eval", "exec", "os.system", "subprocess.", "pickle.loads", "yaml.load"]
        mem_list = []
    elif lang_norm == "java":
        danger_list = ["Runtime.getRuntime().exec", "ObjectInputStream.readObject"]
        mem_list = []
    elif lang_norm == "javascript":
        danger_list = ["eval", "Function", "innerHTML", "document.write"]
        mem_list = []
    else:
        danger_list = []
        mem_list = []

    def node_call_name(n: Dict[str, Any]) -> str:
        return (
            n.get("METHOD_FULL_NAME")
            or n.get("NAME")
            or n.get("name")
            or ""
        )

    for n in nodes.values():
        if n.get("label") not in ("CALL", "Call"):
            continue
        name = node_call_name(n)
        if not name:
            continue

        for d in danger_list:
            if d in name:
                dangerous_funcs.append(d)
        for m in mem_list:
            if m in name:
                memory_funcs.append(m)

    dangerous_funcs = sorted(set(dangerous_funcs))
    memory_funcs = sorted(set(memory_funcs))

    summary_parts = []
    if dangerous_funcs:
        summary_parts.append(f"检测到潜在危险函数/方法调用: {', '.join(dangerous_funcs)}")
    if memory_funcs:
        summary_parts.append(f"检测到内存操作函数: {', '.join(memory_funcs)}")

    # 辅助：统计指针/数组访问（仅 C/C++ 下大致估计）
    pointer_ops = 0
    array_index_ops = 0
    if lang_norm == "c_cpp":
        for n in nodes.values():
            code = (n.get("CODE") or "") if isinstance(n.get("CODE"), str) else ""
            pointer_ops += code.count("*")
            array_index_ops += code.count("[")

        summary_parts.append(
            f"指针/数组操作粗略统计：'*' {pointer_ops} 次，'[' {array_index_ops} 次"
        )

    if summary_parts:
        summary = "；".join(summary_parts) + "。"
    else:
        summary = "未在 CPG 中检测到预设的危险函数或明显可疑调用模式。"

    return {
        "dangerous_functions": dangerous_funcs,
        "memory_functions": memory_funcs,
        "pointer_ops": pointer_ops,
        "array_index_ops": array_index_ops,
        "summary": summary,
    }

# ========= 对外统一入口 =========

_joern_backend = JoernBackend()


def extract_semantic_features(code: str, lang: str, require_cpg: bool = False) -> Dict[str, Any]:
    """
    对外统一调用：
      code: 单个函数或 PoC 片段的源码字符串
      lang: "c_cpp" / "python" / "java" / "javascript" / None

    require_cpg:
      - False（默认）：Joern 失败时自动退回到 regex_feature_extractor，和原逻辑兼容；
      - True：Joern 失败时抛异常，上层可以选择跳过该样本（用于 POC 索引构建等场景）。
    """
    lang_norm = _normalize_lang(lang)

    cpg = None
    if _joern_backend.enabled:
        cpg = _joern_backend.build_cpg(code, lang_norm)

    if not cpg:
        if require_cpg:
            # 给调用方一个明确信号：当前样本没有可靠 CPG，不能用于图编码
            raise RuntimeError("Joern CPG 构建失败（require_cpg=True）")
        # Joern 不可用/失败时，退回正则/启发式版本
        return extract_regex_features(code, lang_norm)

    nodes = cpg["nodes"]
    edges = cpg["edges"]

    cf = _extract_control_flow_from_cpg(nodes, edges, code)
    df = _extract_data_flow_from_cpg(nodes, edges, lang_norm)
    ca = _extract_code_attributes_from_cpg(nodes, edges, lang_norm)

    # 从危险函数 / sink 节点优先抽 snippet
    suspicious_ids: List[int] = []
    for nid, n in nodes.items():
        if n.get("label") not in ("CALL", "Call"):
            continue
        name = (
            n.get("METHOD_FULL_NAME")
            or n.get("NAME")
            or n.get("name")
            or ""
        )
        suspicious_keywords = (
            DANGEROUS_C_FUNCS + TAINT_SINKS_C +
            PY_TAINT_SINKS + JAVA_SINKS + JS_SINKS
        )
        if any(k in name for k in suspicious_keywords):
            suspicious_ids.append(nid)

    snippet = _extract_key_snippet_from_nodes(nodes, suspicious_ids) or _fallback_snippet(code)

    # ====== 结构化的 embed_text：给 CodeBERT / UniXcoder 用 ======
    embed_parts = []

    # 控制流粗略统计
    embed_parts.append(
        f"CF N={cf.get('cfg_nodes', 0)} "
        f"E={cf.get('cfg_edges', 0)} "
        f"LOC={cf.get('loc', 0)} "
        f"BRANCH_DENSITY={cf.get('branch_density', 0.0):.3f}"
    )

    # 控制流关键词（if/for/while 等）
    cf_kw = cf.get("control_keywords") or []
    if cf_kw:
        embed_parts.append("CF_KEYWORDS " + " ".join(sorted(set(cf_kw))))

    # 数据流：source / sink / 是否存在污点流
    df_sources = df.get("sources") or []
    df_sinks = df.get("sinks") or []
    has_taint = df.get("has_taint_flow", False)

    embed_parts.append(
        "DF_SOURCES " + (" ".join(df_sources) if df_sources else "NONE")
    )
    embed_parts.append(
        "DF_SINKS " + (" ".join(df_sinks) if df_sinks else "NONE")
    )
    embed_parts.append("DF_HAS_TAINT " + ("YES" if has_taint else "NO"))

    # 代码属性：危险函数 / 内存操作 / 指针操作统计
    ca_danger = ca.get("dangerous_functions") or []
    ca_mem = ca.get("memory_functions") or []
    ptr_ops = ca.get("pointer_ops", 0)
    arr_ops = ca.get("array_index_ops", 0)

    if ca_danger:
        embed_parts.append("CA_DANGEROUS " + " ".join(sorted(set(ca_danger))))
    if ca_mem:
        embed_parts.append("CA_MEMORY " + " ".join(sorted(set(ca_mem))))

    embed_parts.append(f"CA_PTR_OPS {ptr_ops} CA_ARR_IDX_OPS {arr_ops}")

    # 最后把关键代码片段拼在后面
    embed_text = "\n".join(embed_parts) + "\n\n" + snippet

    # ====== 暴露 CPG 图结构，供后续图编码器使用 ======
    # nodes: JoernBackend 已经把 key 处理成 int，这里整理成 JSON 友好的结构
    graph_nodes = []
    for nid, n in nodes.items():
        node_entry = {
            "id": int(nid),
            "label": n.get("label") or n.get("LABEL") or "",
            "code": n.get("CODE") or "",
            "type": (
                n.get("TYPE_FULL_NAME")
                or n.get("typeFullName")
                or ""
            ),
            "name": (
                n.get("METHOD_FULL_NAME")
                or n.get("NAME")
                or n.get("name")
                or ""
            ),
        }
        graph_nodes.append(node_entry)

    graph_edges = []
    for e in edges:
        try:
            src = int(e.get("src"))
            dst = int(e.get("dst"))
        except Exception:
            continue
        graph_edges.append({
            "src": src,
            "dst": dst,
            "etype": e.get("label") or e.get("LABEL") or "",
        })

    graph = {
        "nodes": graph_nodes,
        "edges": graph_edges,
    }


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
        "embed_text": embed_text,   # 新增：给文本 encoder 用
        "graph": graph,             # 新增：给图 encoder 用
    }
