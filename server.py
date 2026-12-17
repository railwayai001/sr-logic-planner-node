import gc
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Literal, Optional

import httpx
import sympy as sp
from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from pydantic import BaseModel

NODE_NAME = "node1-logic-planner"
MODEL_REPO = os.getenv("MODEL_REPO", "LiquidAI/LFM2.5-1.2B-Instruct-GGUF")
MODEL_FILE = os.getenv("MODEL_FILE", "LFM2.5-1.2B-Instruct-Q4_K_M.gguf")
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/tmp/models"))
MODEL_DIR.mkdir(parents=True, exist_ok=True)

NODE2_URL = os.getenv("NODE2_URL", "").rstrip("/")
NODE3_URL = os.getenv("NODE3_URL", "").rstrip("/")
NODE4_URL = os.getenv("NODE4_URL", "").rstrip("/")

app = FastAPI(title="SR AI Cluster — Node 1 (Logic Planner & Master Router)")

_llm = None
_llm_lock = threading.Lock()
_load_error: str = ""
_loading: bool = False


class AskRequest(BaseModel):
    message: str
    user_id: str = "default"
    mode: Literal["chat", "plan"] = "plan"


class RouteRequest(BaseModel):
    message: str
    user_id: str = "default"
    mode: Optional[Literal["chat", "plan"]] = None


def solve_sympy_math(text: str) -> Optional[str]:
    t = (
        text.lower()
        .replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace(",", "")
        .strip()
    )
    t = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", t)
    m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", t)
    if m_pct:
        p, total = sp.Rational(m_pct.group(1)), sp.Rational(m_pct.group(2))
        val = (p / 100) * total
        return f"{m_pct.group(1)}% of {m_pct.group(2)} = {float(val):g}"

    m_expr = re.search(r"([\d()+\-*/^%.\s]+)", t)
    if m_expr:
        expr = re.sub(r"\s+", "", m_expr.group(1)).replace("^", "**").strip()
        if re.search(r"\d\s*[+\-*/%]\s*\d", expr):
            try:
                val = sp.sympify(expr).evalf()
                if val.is_number:
                    fval = float(val)
                    fmt = (
                        f"{int(round(fval)):,}"
                        if abs(fval - round(fval)) < 1e-9
                        else f"{fval:,.4f}".rstrip("0").rstrip(".")
                    )
                    return f"{expr.replace('**', '^')} = {fmt}"
            except Exception:
                return None
    return None


def _ensure_model_loaded():
    global _llm, _load_error, _loading
    if _llm is not None:
        return _llm
    with _llm_lock:
        if _llm is not None:
            return _llm
        _loading = True
        try:
            from llama_cpp import Llama

            local_path = hf_hub_download(
                repo_id=MODEL_REPO,
                filename=MODEL_FILE,
                local_dir=str(MODEL_DIR),
                local_dir_use_symlinks=False,
            )
            gc.collect()
            _llm = Llama(
                model_path=local_path,
                n_ctx=1024,
                n_threads=2,
                n_batch=256,
                use_mmap=True,
                use_mlock=False,
                verbose=False,
            )
            _load_error = ""
            gc.collect()
        except Exception as e:
            _load_error = str(e)
            raise
        finally:
            _loading = False
    return _llm


@app.on_event("startup")
def _warmup_bg():
    threading.Thread(target=_safe_preload, daemon=True).start()


def _safe_preload():
    try:
        _ensure_model_loaded()
    except Exception:
        pass


def _extract_json_array(raw: str):
    m = re.search(r"\[[\s\S]*\]", raw)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, list) else None
    except Exception:
        return None


def _pick_route_target(msg: str, mode: Optional[str]) -> tuple[str, str]:
    m = msg.lower()
    if mode == "plan" or any(
        k in m
        for k in [
            "open ", "kholo", "bhej", "send ", "call ", "alarm", "set ",
            "turn on", "turn off", "band karo", "chalu karo", "plan ",
            "step by step", "action", "steps",
        ]
    ):
        return "node1", ""
    if any(k in m for k in ["json", "extract", "nikalo", "parse", "entity", "format as", "schema", "tool"]):
        if NODE4_URL:
            return "node4", NODE4_URL
    if any(k in m for k in ["explain", "samjhao", "story", "essay", "paragraph", "detail", "kyu hota", "why "]):
        if NODE3_URL:
            return "node3", NODE3_URL
    if NODE2_URL:
        return "node2", NODE2_URL
    return "node1", ""


@app.get("/")
def health():
    return {
        "ok": True,
        "node": NODE_NAME,
        "role": "Hard Logic, Mobile Action JSON Planner & Master Cluster Router",
        "model_repo": MODEL_REPO,
        "model_file": MODEL_FILE,
        "model_loaded": _llm is not None,
        "model_loading": _loading,
        "load_error": _load_error or None,
        "ram_config": {"n_ctx": 1024, "n_threads": 2, "use_mmap": True},
        "router_targets": {
            "node2_hinglish_chat": bool(NODE2_URL),
            "node3_natural_assistant": bool(NODE3_URL),
            "node4_json_extractor": bool(NODE4_URL),
        },
    }


@app.post("/ask")
def ask(req: AskRequest):
    t0 = time.perf_counter()
    math_result = solve_sympy_math(req.message)

    try:
        llm = _ensure_model_loaded()
    except Exception as e:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": bool(math_result),
            "node": NODE_NAME,
            "model": MODEL_FILE,
            "mode": req.mode,
            "reply": f"Exact math result: {math_result}" if math_result else f"Model loading/error: {e}",
            "math_result": math_result,
            "steps": None,
            "latency_ms": ms,
        }

    if req.mode == "plan":
        system_prompt = (
            "You are a precise mobile action planner. Understand Hinglish/Hindi/English commands "
            "and respond ONLY with a valid JSON array of steps like: "
            '[{"action":"open_app","target":"whatsapp","value":""}]. No extra text.'
        )
        max_tokens = 220
        temperature = 0.1
    else:
        system_prompt = "You are SR AI Logic Node. Reply concisely, logically, and clearly in natural Hinglish."
        if math_result:
            system_prompt += f" Verified exact SymPy math answer: {math_result}."
        max_tokens = 256
        temperature = 0.4

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": req.message},
    ]

    with _llm_lock:
        out = llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
        )
    reply_text = (out["choices"][0]["message"]["content"] or "").strip()
    steps = _extract_json_array(reply_text) if req.mode == "plan" else None
    ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "ok": True,
        "node": NODE_NAME,
        "model": MODEL_FILE,
        "mode": req.mode,
        "reply": reply_text,
        "steps": steps,
        "math_result": math_result,
        "latency_ms": ms,
    }


@app.post("/route")
async def route(req: RouteRequest):
    t0 = time.perf_counter()
    target_name, target_url = _pick_route_target(req.message, req.mode)
    effective_mode = req.mode or ("plan" if target_name == "node1" else "chat")

    if target_url:
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                r = await client.post(
                    f"{target_url}/ask",
                    json={"message": req.message, "user_id": req.user_id, "mode": effective_mode},
                )
                if r.status_code == 200:
                    data = r.json()
                    data["routed_to"] = target_name
                    data["router_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                    return data
        except Exception:
            pass

    local_res = ask(AskRequest(message=req.message, user_id=req.user_id, mode=effective_mode))
    local_res["routed_to"] = "node1_local_fallback"
    local_res["router_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return local_res
