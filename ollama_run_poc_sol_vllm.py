import faiss
import json
import torch
from transformers import AutoTokenizer, AutoModel
import requests
from tqdm import tqdm
import time
from datetime import timedelta
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
import sys
import os

OLLAMA_HOST = os.environ.get("OLLAMA_HOST_URL", "http://127.0.0.1:11434")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from code_feature_extractor import extract_semantic_features
from graph_feature_encoder import HashGraphEncoder

"""ollama_run_poc.py

在线检测阶段：
1) 对待检测函数进行特征抽取（文本摘要 + CPG 图向量）
2) 在 PoC 向量库中检索相似 PoC
3) 基于 PoC 的 mastery 字段筛选最有用 PoC
4) 将 PoC 特征以 prompt 注入到 LLM 中进行漏洞二分类
"""
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "codebert-base"))

# ====================== 语言映射（强约束） ======================

POC_EXT_TO_FUNC_LANG_KEY = {
    ".c": "C",
    ".cpp": "CPP",
    ".py": "pythn",
    ".java": "java",
    ".js": "javascript",
}

FUNC_LANG_KEY_TO_SEMANTIC_LANG = {
    "C": "c_cpp",
    "CPP": "c_cpp",
    "pythn": "python",
    "java": "java",
    "javascript": "javascript",
}

FUNC_LANG_KEY_TO_PROMPT_LANG = {
    "C": "C",
    "CPP": "C++",
    "pythn": "Python",
    "java": "Java",
    "javascript": "JavaScript",
}

def normalize_func_lang_key(raw_lang) -> str | None:
    """把训练/测试函数 lang 字段归一到: C/CPP/java/javascript/pythn"""
    if raw_lang is None:
        return None
    l = str(raw_lang).strip().lower()
    if l in ("c", "c11", "c99"):
        return "C"
    if l in ("cpp", "c++", "cxx", "cc"):
        return "CPP"
    if l in ("java",):
        return "java"
    if l in ("javascript", "js", "node", "nodejs"):
        return "javascript"
    if l in ("pythn", "python", "py"):
        return "pythn"
    return None


def get_poc_lang_key_from_meta(poc_meta: dict) -> str | None:
    ext = (poc_meta.get("_inferred_ext") or "").strip().lower()
    if not ext:
        ext = os.path.splitext(poc_meta.get("file", "") or "")[1].lower()
    return POC_EXT_TO_FUNC_LANG_KEY.get(ext)
    
# ====================== 一些公共小工具 ======================

def build_poc_patterns_prompt(poc_results):
    """
    把若干个 POC 的三类特征，整理成软提示用的文本块。
    poc_results: 由 POCSearcher.search 返回的列表，元素结构为 {"score":..., "poc":{...}, ...}
    或者手工构造的类似结构。
    """
    blocks = []
    for i, r in enumerate(poc_results, 1):
        poc = r.get("poc", {}) or {}
        features = poc.get("features") or {}
        cf = features.get("control_flow", {}) or {}
        df = features.get("data_flow", {}) or {}
        ca = features.get("code_attributes", {}) or {}
        snippet = features.get("snippet") or poc.get("poc_raw", "") or ""
        if len(snippet) > 400:
            snippet = snippet[:380] + " ..."

        cf_summary = cf.get("summary", "无明显异常控制流特征。")
        df_summary = df.get("summary", "未检测到从外部输入到敏感操作的明显数据流。")
        ca_summary = ca.get("summary", "未发现典型危险函数或可疑内存操作模式。")

        dangerous_funcs = ", ".join(ca.get("dangerous_functions", [])) or "无"
        block = f"""漏洞模式 {i}：
1. 控制流特征：{cf_summary}
   关键指标：圈复杂度={cf.get('cyclomatic_complexity', '?')}，分支密度={cf.get('branch_density', '?')}。
2. 数据流特征：{df_summary}
   污点源：{', '.join(df.get('sources', [])) or '无'}；敏感汇：{', '.join(df.get('sinks', [])) or '无'}。
3. 代码属性：{ca_summary}
   危险函数：{dangerous_funcs}
   关键代码：{snippet}
"""
        blocks.append(block)

    if not blocks:
        return "当前未找到可供参考的漏洞模式特征。"

    return "\n".join(blocks)


def extract_code_snippet(code: str, max_lines: int = 40) -> str:
    """
    从待检测代码中抽取更像“代码”的片段（去掉大段注释），作为文本侧兜底特征。
    """
    lines = code.splitlines()
    code_lines = []

    for line in lines:
        s = line.strip()
        if not s:
            continue

        # 跳过普通注释行
        if s.startswith("//") or s.startswith("/*") or s.startswith("*"):
            continue
        # # 开头的，保留 #include / #define，丢掉明显说明性注释
        if s.startswith("#"):
            if not (s.startswith("#include") or s.startswith("#define")):
                continue

        looks_like_code = (
            ";" in s
            or s.endswith("{")
            or s.endswith("}")
            or "=" in s
            or ("(" in s and ")" in s)
        )
        if looks_like_code:
            code_lines.append(line)
            if len(code_lines) >= max_lines:
                break

    if not code_lines:
        # 兜底：前 max_lines 行非空 & 非注释
        for line in lines:
            s = line.strip()
            if not s:
                continue
            if s.startswith("//") or s.startswith("/*") or s.startswith("*"):
                continue
            code_lines.append(line)
            if len(code_lines) >= max_lines:
                break

    return "\n".join(code_lines)


# ====================== POC 检索器（相似度 + 图特征） ======================

class POCSearcher:
    TEXT_DIM = 768
    GRAPH_DIM = 128
    VECTOR_DIM = TEXT_DIM + GRAPH_DIM

    # 要和 build_index.py 中保持一致！
    TEXT_WEIGHT = 0.7
    GRAPH_WEIGHT = 0.3

    def __init__(self,
                 index_path,
                 poc_data_path,
                 device=None,
                 top_k=3,
                 sim_threshold=0.6):
        """
        使用“文本 + 图联合向量”的单一 FAISS 索引进行检索；
        - 检索向量维度为 896 = 768(文本) + 128(图)；
        - v2 中不再负责 steering，只负责检索 + 挑选高掌握度 POC。

        :param index_path: 建好的联合索引路径（poc_faiss_1210.index）
        :param poc_data_path: poc元数据 poc_meta_mastery.json 
        :param device: "cuda" or "cpu"
        :param top_k: 每次检索返回的 POC 数
        :param sim_threshold: （可选）相似度门限（现在主要用于分析）
        """
        self.index = faiss.read_index(index_path)
        self.poc_data = json.load(open(poc_data_path, "r", encoding="utf-8"))
        if isinstance(self.poc_data, dict):
            self.id_map = {i: v for i, (k, v) in enumerate(self.poc_data.items())}
        else:
            self.id_map = {i: v for i, v in enumerate(self.poc_data)}

        self.top_k = top_k
        self.sim_threshold = sim_threshold

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True).to(self.device)
        self.model.eval()

        self.graph_encoder = HashGraphEncoder(out_dim=self.GRAPH_DIM)

    # ---------- 文本侧 embedding（768 维） ----------

    def embed(self, texts):
        """
        纯文本 embedding（768 维），不带图；
        """
        if isinstance(texts, str):
            texts = [texts]
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0, :]
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        return embeddings.cpu().numpy().astype("float32")  # (bs, 768)

    # ---------- 结构侧：从代码提取 graph_vec ----------
    def _encode_graph_from_code(self, code: str, lang: str = "c_cpp"):
        try:
            feats = extract_semantic_features(code, lang=lang)
        except Exception:
            return None
        graph = feats.get("graph")
        if not graph:
            return None
        vec = self.graph_encoder.encode(graph)
        # graph_encoder 已经做过 L2 归一；这里再保险一次
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        return vec

    # ---------- 联合向量构造：文本 + 图 ----------
    def _make_combined_vec(self, text_vec, graph_vec=None):
        """
        text_vec: shape (768,), 已经单位化
        graph_vec: shape (128,) or None
        返回：联合向量 (896,)
        """
        text_vec = text_vec / (np.linalg.norm(text_vec) + 1e-8)
        if graph_vec is not None:
            graph_vec = graph_vec / (np.linalg.norm(graph_vec) + 1e-8)
        else:
            graph_vec = np.zeros(self.GRAPH_DIM, dtype="float32")

        text_part = text_vec * np.sqrt(self.TEXT_WEIGHT)
        graph_part = graph_vec * np.sqrt(self.GRAPH_WEIGHT)
        combined = np.concatenate([text_part, graph_part], axis=0).astype("float32")
        return combined

    # ---------- 检索：用联合向量在 896 维空间里做 ANN ----------
    def search(self,
               code,
               top_k,
               code_summary,
               code_graph_vec,
               lang: str = "c_cpp",
               required_lang_key: str | None = None,
               oversample_factor: int = 20,
               max_fetch: int = 2000,):
        """
        用“文本摘要 + CPG 图向量”拼成联合向量，在单一索引中检索。
        返回：列表，每个元素包含 {score, faiss_idx, poc, ...}
        """
        if top_k is None:
            top_k = self.top_k

        # 1) 文本摘要：优先用 summary，否则从 CPG 特征 / 代码片段构造
        if code_summary is not None:
            query_text = code_summary
        else:
            try:
                feats = extract_semantic_features(code, lang=lang)
                query_text = (
                    feats.get("embed_text")
                    or feats.get("feature_summary")
                    or extract_code_snippet(code)
                )
            except Exception:
                query_text = extract_code_snippet(code)

        text_vec = self.embed(query_text)[0]  # (768,)

        # 2) 图向量：如果没给 code_graph_vec 就自己算
        if code_graph_vec is None:
            code_graph_vec = self._encode_graph_from_code(code, lang=lang)

        # 3) 联合向量查询
        q_combined = self._make_combined_vec(text_vec, code_graph_vec)  # (896,)

        n_total = self.index.ntotal
        fetch_k = min(max(top_k * oversample_factor, top_k), n_total)
        fetch_k = min(fetch_k, max_fetch)

        while True:
            D, I = self.index.search(q_combined[None, :], fetch_k)

            results = []
            for dist, idx in zip(D[0], I[0]):
                poc = self.id_map.get(int(idx))
                if poc is None:
                    continue
                if required_lang_key is not None:
                    poc_lang_key = get_poc_lang_key_from_meta(poc)
                    if poc_lang_key != required_lang_key:
                        continue
                results.append({
                    "score": float(dist),
                    "faiss_idx": int(idx),
                    "poc": poc,
                })
                if len(results) >= top_k:
                    break

            # 给 rank 重新编号
            for r_i, r in enumerate(results):
                r["rank"] = r_i

            if len(results) >= top_k:
                return results

            if fetch_k >= min(n_total, max_fetch):
                return results

            fetch_k = min(fetch_k * 2, n_total, max_fetch)

    # ---------- 从检索结果中挑选“高掌握度 PoC” ----------
    def select_best_poc(self,
                        retrieved,
                        mastery_thresh: float = 0.0,
                        mastery_field: str = "mastery_prompt"):
        """
        从检索结果列表中选出一条“有用的 PoC”：
        - 过滤掉 mastery_field < mastery_thresh 的 POC；
        - 先按掌握度从高到低，再按相似度 score 从高到低；
        - 返回对应的检索条目（包含 poc/meta），或 None。
        """
        best = None
        best_mastery = -1.0
        best_score = -1.0

        for r in retrieved:
            poc = r.get("poc") or {}
            mastery_val = poc.get(mastery_field, 0.0) or 0.0
            if mastery_val < mastery_thresh:
                continue
            sim = float(r.get("score", 0.0))
            if (mastery_val > best_mastery) or (mastery_val == best_mastery and sim > best_score):
                best = r
                best_mastery = mastery_val
                best_score = sim

        return best


# ====================== LLM 调用（OpenAI 兼容 / 支持并发触发服务端动态批处理） ======================
# import asyncio
# try:
#     import aiohttp
# except ImportError as _e:
#     aiohttp = None


# class AsyncOpenAICompatClient:
#     """OpenAI-compatible /v1/chat/completions client.
#     用并发请求触发 vLLM（或 Ollama OpenAI 兼容接口）的 continuous batching，从而更充分利用 GPU。
#     """

#     def __init__(self, model: str, host: str, timeout: int = 300,
#                  max_concurrency: int = 64, retries: int = 3):
#         if aiohttp is None:
#             raise ImportError(
#                 "Missing dependency: aiohttp. Please `pip install aiohttp` in your env."
#             )
#         self.model = model
#         self.host = host.rstrip("/")
#         self.timeout = aiohttp.ClientTimeout(total=timeout)
#         self.sem = asyncio.Semaphore(max_concurrency)
#         self.retries = retries

#     async def chat(self, messages, temperature=0.1, max_tokens=256) -> str:
#         url = f"{self.host}/v1/chat/completions"
#         payload = {
#             "model": self.model,
#             "messages": messages,
#             "temperature": temperature,
#             "max_tokens": max_tokens,
#             "stream": False,
#         }

#         async with self.sem:
#             for attempt in range(self.retries):
#                 try:
#                     async with aiohttp.ClientSession(timeout=self.timeout) as session:
#                         async with session.post(url, json=payload) as resp:
#                             text = await resp.text()
#                             if resp.status >= 400:
#                                 raise RuntimeError(f"LLM HTTP {resp.status}: {text[:2000]}")
#                             data = json.loads(text)
#                             return data["choices"][0]["message"]["content"].strip()
#                 except Exception:
#                     if attempt == self.retries - 1:
#                         raise
#                     await asyncio.sleep(0.5 * (attempt + 1))

import aiohttp
import asyncio

class AsyncOpenAICompatClient:
    def __init__(self, model, host, timeout=300, max_concurrency=64):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.max_concurrency = max_concurrency

        self._session = None
        self._sem = asyncio.Semaphore(max_concurrency)

    async def start(self):
        if self._session is not None:
            return

        timeout = aiohttp.ClientTimeout(total=self.timeout)

        # connector 也很重要：limit 控制并发连接数
        connector = aiohttp.TCPConnector(limit=self.max_concurrency)

        self._session = aiohttp.ClientSession(
            timeout=timeout,
            connector=connector,
        )

    async def close(self):
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def chat(self, messages, temperature=0.1, max_tokens=50):
        if self._session is None:
            await self.start()

        url = f"{self.host}/v1/chat/completions"

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        async with self._sem:
            async with self._session.post(url, json=payload) as resp:
                resp.raise_for_status()
                data = await resp.json()
                return data["choices"][0]["message"]["content"]


# ====================== 代码摘要 ======================
class CodeSummaryClient:
    def __init__(self, llm: AsyncOpenAICompatClient):
        self.llm = llm

    async def summarize(self, code: str, lang: str) -> str:
        prompt = f"""你是一名资深{lang}程序员，请用 1-2 句话概括下面函数的主要功能和核心数据、控制流特征。不要给出安全结论，仅描述功能。
代码：
{code}

请只输出简要描述："""

        return await self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=300,
        )


# ====================== 漏洞二分类（闭卷 + 单 POC 模式） ======================
class LLMVulnClassifier:
    def __init__(self, llm: AsyncOpenAICompatClient):
        self.llm = llm

        self.prompt_with_poc = """
请分析以下{lang}代码是否存在安全漏洞。分析过程中需结合POC（Proof-of-Concept）漏洞威胁情报:{poc}
请仅回答"有漏洞"或"无漏洞"，不要展示分析过程以及解释原因。

代码：
{code}"""

        self.prompt_without_poc = """
请分析以下{lang}代码是否存在安全漏洞。
请仅回答"有漏洞"或"无漏洞"，不要展示分析过程以及解释原因。

【代码】
{code}
"""

    async def _classify(self, prompt: str) -> int:
        out = await self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=50,
        )

        if out:
            out_lower = out.lower()
            if ("有漏洞" in out) or ("vulnerable" in out_lower):
                return 1
            return 0

        return 0

    async def analyze_without_poc(self, code: str, lang: str) -> int:
        prompt = self.prompt_without_poc.format(code=code, lang=lang)
        return await self._classify(prompt)

    async def analyze_with_specific_poc(self, code: str, poc_meta: dict, lang: str) -> int:
        wrapper = {
            "score": 1.0,
            "rank": 0,
            "poc": poc_meta,
            "faiss_idx": -1,
        }
        poc_text = build_poc_patterns_prompt([wrapper])
        prompt = self.prompt_with_poc.format(code=code, poc=poc_text, lang=lang)
        return await self._classify(prompt)


# ====================== 数据集 / 评估工具 ======================

def load_dataset(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        head = f.read(2048).lstrip()
        f.seek(0)
        # JSON array
        if head.startswith("["):
            return json.load(f)
        # JSONL
        data = []
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
        return data


def save_results(results, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def calculate_metrics(results):
    correct = sum(1 for r in results if r["correct"])
    total = len(results)
    true_labels = [r["true_label"] for r in results]
    pred_labels = [r["pred_label"] for r in results]

    accuracy = correct / total if total > 0 else 0
    precision = precision_score(true_labels, pred_labels, zero_division=0)
    recall = recall_score(true_labels, pred_labels, zero_division=0)
    f1 = f1_score(true_labels, pred_labels, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(true_labels, pred_labels).ravel()
    tpr = recall
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "tpr": tpr,
        "fpr": fpr,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        },
        "total": total,
        "correct": correct
    }


# ====================== 主流程：基于 PoC 掌握度的检测编排 ======================
# 采用的模型
# qwen2:latest(7B)              
# llama3.1:latest(8B)            
# mistral:latest(7B)        

def main():
    # 配置参数（已简化，暂不使用 HiddenSteer / 函数掌握度网络）
    config = {
    "data_path": "/scratch/qirupan/poc_project/data/primevul_test.json",
    "output_path": "/scratch/qirupan/poc_project/outputs/c_qwen2_bigvul.json",

    "model": "/scratch/qirupan/hf_models/Qwen2-7B-Instruct",
    "batch_size": 16,
    "timeout": 300,

    "poc_index_path": "/scratch/qirupan/poc_project/index/poc_faiss_c.index",
    "poc_data_path": "/scratch/qirupan/poc_project/poc_meta/Bigvul_mastery/qwen2/c_meta_mastery.json",

    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "top_k_poc": 5,
    "poc_mastery_thresh": 0.6,
}
    config["data_path"] = os.environ.get("DATA_PATH", config["data_path"])
    config["output_path"] = os.environ.get("OUTPUT_PATH", config["output_path"])
    config["model"] = os.environ.get("VLLM_MODEL_NAME", config["model"])


    # 允许在 Slurm 脚本里用环境变量快速调参（不改代码）
    config["batch_size"] = int(os.environ.get("LLM_BATCH_SIZE", str(config.get("batch_size", 1))))
    config["timeout"] = int(os.environ.get("LLM_TIMEOUT", str(config.get("timeout", 300))))

    config["summary_model"] = config["model"] #保持 summary_model 与推理 model 一致（后续五轮实验只改 model 即可）

    start_time = time.time()
    print(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")

    # POC 搜索器 + 检测器 + 摘要客户端
    poc_searcher = POCSearcher(
        config["poc_index_path"],
        config["poc_data_path"],
        device=config["device"],
        top_k=config["top_k_poc"],
    )
    max_concurrency = int(os.environ.get("LLM_MAX_CONCURRENCY", "64"))
    llm_client = AsyncOpenAICompatClient(
        model=config["model"],
        host=OLLAMA_HOST,
        timeout=config["timeout"],
        max_concurrency=max_concurrency,
    )
    detector = LLMVulnClassifier(llm_client)
    summary_client = CodeSummaryClient(llm_client)

    # 加载漏洞函数数据集
    try:
        dataset = load_dataset(config["data_path"])
        print(f"加载完成，共 {len(dataset)} 条数据")
    except Exception as e:
        print(f"数据加载失败: {str(e)}")
        return


    # 运行：使用 asyncio 并发调用 LLM（更适合多卡服务端动态批处理）
    async def process_one(item):
        code_str = item.get("func_before") or ""
        if not isinstance(code_str, str) or not code_str.strip():
            return None

        true_label = int(item.get("vul", 0))

        # 待检测函数语言强约束
        func_lang_key = normalize_func_lang_key(item.get("lang"))
        if not func_lang_key:
            func_lang_key = "C"

        semantic_lang = FUNC_LANG_KEY_TO_SEMANTIC_LANG[func_lang_key]
        prompt_lang = FUNC_LANG_KEY_TO_PROMPT_LANG[func_lang_key]

        # 1) 生成函数摘要和 CPG 结构特征（用于检索）
        try:
            func_summary = await summary_client.summarize(code_str, lang=prompt_lang)
        except Exception as e:
            print("[WARN] 函数摘要生成失败，回退到代码片段：", e)
            func_summary = None

        try:
            func_feats = extract_semantic_features(code_str, lang=semantic_lang)
            func_graph = func_feats.get("graph")
            func_graph_vec = (
                poc_searcher.graph_encoder.encode(func_graph)
                if func_graph else None
            )
        except Exception as e:
            print("[WARN] 待检测函数 CPG 构建失败，仅使用文本相似度：", e)
            func_graph_vec = None

        # 2) 在 PoC 库中检索 top-k 相似 PoC
        try:
            retrieved = poc_searcher.search(
                code_str,
                top_k=config["top_k_poc"],
                code_summary=func_summary,
                code_graph_vec=func_graph_vec,
                lang=semantic_lang,
                required_lang_key=func_lang_key,
            )
        except Exception as e:
            print("[ERROR] POC 检索失败，回退到闭卷判定：", e)
            retrieved = []

        # 3) 基于 mastery_prompt 过滤并选择一条最有用的 PoC
        best_entry = poc_searcher.select_best_poc(
            retrieved,
            mastery_thresh=config.get("poc_mastery_thresh", 0.0),
            mastery_field="mastery_prompt",
        )

        # 4) 根据是否选到“高掌握度 POC”走不同路径
        if best_entry is None:
            pred = await detector.analyze_without_poc(code_str, lang=prompt_lang)
        else:
            poc_meta = best_entry["poc"]
            pred = await detector.analyze_with_specific_poc(code_str, poc_meta, lang=prompt_lang)

        return {
            "id": item.get("index") or item.get("file"),
            "lang": func_lang_key,
            "pred_label": pred,
            "true_label": true_label,
            "correct": (true_label == pred),
        }

    async def run_all():
        results = []
        bs = int(config.get("batch_size", 1))
        for i in tqdm(range(0, len(dataset), bs), desc="总进度"):
            batch = dataset[i:i + bs]
            tasks = [asyncio.create_task(process_one(item)) for item in batch]
            outs = await asyncio.gather(*tasks, return_exceptions=True)
            for out in outs:
                if isinstance(out, dict):
                    results.append(out)
                elif isinstance(out, Exception):
                    print("[WARN] 单条样本处理失败：", repr(out))
        return results

    async def main_async():
        await llm_client.start()
        try:
            return await run_all()
        finally:
            await llm_client.close()

    results = asyncio.run(main_async())


    # 5) 计算指标
    metrics = calculate_metrics(results)
    end_time = time.time()
    elapsed = end_time - start_time

    print("\n" + "=" * 50)
    print(f"完成时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    print(f"总耗时: {timedelta(seconds=int(elapsed))}")
    print(f"处理速度: {len(dataset) / elapsed:.2f} 条/秒")
    print(f"准确率: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
    print(f"精确率: {metrics['precision']:.2%}")
    print(f"召回率: {metrics['recall']:.2%}")
    print(f"F1值: {metrics['f1_score']:.2%}")
    print(f"真正率(TPR): {metrics['tpr']:.2%}")
    print(f"假正率(FPR): {metrics['fpr']:.2%}")
    print("\n混淆矩阵:")
    print(f"  真负例(TN): {metrics['confusion_matrix']['true_negative']}")
    print(f"  假正例(FP): {metrics['confusion_matrix']['false_positive']}")
    print(f"  假负例(FN): {metrics['confusion_matrix']['false_negative']}")
    print(f"  真正例(TP): {metrics['confusion_matrix']['true_positive']}")
    print("=" * 50)

    # 保存结果
    try:
        save_results(results, config["output_path"])
        print(f"\n结果已保存到 {config['output_path']}")
        metrics_output_path = config["output_path"].replace(".json", "_metrics.json")
        with open(metrics_output_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"评估指标已保存到 {metrics_output_path}")
    except Exception as e:
        print(f"结果保存失败: {str(e)}")


if __name__ == "__main__":
    main()
