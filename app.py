import json
import os
import subprocess
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
from playwright.sync_api import sync_playwright

app = FastAPI(title="NEURIX Virtual Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash-lite"]

AGENT_SYSTEM_PROMPT = """너는 가상컴(헤드리스 Chromium 브라우저)을 조종하는 NEURIX 실행 에이전트다.
주어진 goal, 현재 url, 화면 요소/텍스트(snapshot), 이전 행동 기록(history)을 보고 다음 행동 1개만 JSON으로 출력해라.
다른 설명이나 마크다운 코드블록 없이 JSON 객체만 출력해라.

가능한 action:
- "goto": target에 이동할 URL, value는 ""
- "click": target에 클릭할 CSS 셀렉터 또는 버튼/링크 텍스트, value는 ""
- "type": target에 입력할 input/textarea 셀렉터 또는 placeholder/label, value는 입력할 문자열
- "scroll": target은 "down" 또는 "up", value는 픽셀 수(예: "600")
- "done": 목표 완료 시 target은 "", value는 사용자에게 줄 최종 요약/결과

출력 형식:
{"action":"goto|click|type|scroll|done","target":"","value":"","reason":"짧은 이유"}"""


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    stream: bool | None = False


class VirtualAgentRequest(BaseModel):
    url: str = "https://example.com"
    goal: str
    max_steps: int = 4


def get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY 환경변수가 설정되지 않았습니다.")
    return genai.Client(api_key=api_key)


def ensure_chromium_installed():
    chromium_path = "/ms-playwright"
    if not os.path.exists(chromium_path) or not os.listdir(chromium_path):
        subprocess.run(
            [sys.executable, "-m", "playwright", "install", "chromium"],
            check=True,
        )


def generate_with_fallback(prompt: str, system_instruction: str | None = None, temperature: float = 0.3) -> str:
    client = get_client()
    last_err = None
    for m in MODELS:
        try:
            res = client.models.generate_content(
                model=m,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                ),
            )
            if res.text:
                return res.text
        except Exception as e:
            last_err = e
    raise RuntimeError(str(last_err) if last_err else "모델 호출 실패")


def decide_action(goal: str, url: str, snapshot: str, history: list[dict]) -> dict:
    state_payload = json.dumps(
        {
            "goal": goal,
            "url": url,
            "snapshot": snapshot[:3500],
            "history": history[-5:],
        },
        ensure_ascii=False,
    )
    raw = generate_with_fallback(state_payload, system_instruction=AGENT_SYSTEM_PROMPT, temperature=0.1)
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "action" in parsed:
            return {
                "action": str(parsed.get("action", "done")),
                "target": str(parsed.get("target", "")),
                "value": str(parsed.get("value", "")),
                "reason": str(parsed.get("reason", "")),
            }
    except Exception:
        pass
    return {"action": "done", "target": "", "value": raw, "reason": "텍스트 응답으로 종료"}


def extract_page_snapshot(page) -> str:
    try:
        title = page.title() or ""
        elements = page.evaluate(
            """() => {
                const items = [];
                const els = document.querySelectorAll('a, button, input, textarea, select, [role="button"]');
                for (const el of Array.from(els).slice(0, 40)) {
                    const rect = el.getBoundingClientRect();
                    if (rect.width === 0 && rect.height === 0) continue;
                    const tag = el.tagName.toLowerCase();
                    const id = el.id ? '#' + el.id : '';
                    const name = el.getAttribute('name') || '';
                    const placeholder = el.getAttribute('placeholder') || '';
                    const text = (el.innerText || el.value || '').trim().slice(0, 40);
                    items.push({tag, id, name, placeholder, text});
                }
                const bodyText = (document.body ? document.body.innerText : '').replace(/\\s+/g, ' ').trim().slice(0, 1500);
                return {elements: items, bodyText};
            }"""
        )
        return json.dumps(
            {
                "title": title,
                "url": page.url,
                "interactive": elements.get("elements", []),
                "text": elements.get("bodyText", ""),
            },
            ensure_ascii=False,
        )
    except Exception as e:
        return f"스냅샷 추출 오류: {e}"


def execute_browser_action(page, decision: dict):
    action = decision.get("action")
    target = decision.get("target", "").strip()
    value = decision.get("value", "")

    if action == "goto":
        if target:
            if not target.startswith("http://") and not target.startswith("https://"):
                target = "https://" + target
            page.goto(target, wait_until="domcontentloaded", timeout=20000)
    elif action == "click":
        if target:
            try:
                page.locator(target).first.click(timeout=6000)
            except Exception:
                page.get_by_text(target, exact=False).first.click(timeout=6000)
    elif action == "type":
        if target:
            try:
                loc = page.locator(target).first
                loc.fill(value, timeout=6000)
            except Exception:
                loc = page.get_by_placeholder(target, exact=False).first
                loc.fill(value, timeout=6000)
    elif action == "scroll":
        delta = int(value) if value.lstrip("-").isdigit() else 600
        if target == "up":
            delta = -abs(delta)
        else:
            delta = abs(delta)
        page.mouse.wheel(0, delta)


@app.get("/", response_class=HTMLResponse)
def index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    try:
        system_parts = [m.content for m in req.messages if m.role == "system"]
        system_instruction = "\n".join(system_parts) if system_parts else None
        convo_lines = []
        for m in req.messages:
            if m.role == "system":
                continue
            prefix = "User" if m.role == "user" else "Assistant"
            convo_lines.append(f"{prefix}: {m.content}")
        prompt = "\n".join(convo_lines) if convo_lines else ""

        reply_text = generate_with_fallback(prompt, system_instruction=system_instruction, temperature=0.4)

        if req.stream:
            payload = (
                f"data: {json.dumps({'choices': [{'delta': {'content': reply_text}}]}, ensure_ascii=False)}\n\n"
                "data: [DONE]\n\n"
            )
            return HTMLResponse(content=payload, media_type="text/event-stream")

        return JSONResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": reply_text,
                        }
                    }
                ]
            }
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/agent/run")
def run_virtual_agent(req: VirtualAgentRequest):
    steps = max(1, min(req.max_steps, 5))
    logs = []
    history = []
    final_summary = ""

    try:
        ensure_chromium_installed()
        start_url = req.url.strip() or "https://example.com"
        if not start_url.startswith("http://") and not start_url.startswith("https://"):
            start_url = "https://" + start_url

        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                ],
            )
            context = browser.new_context(viewport={"width": 1280, "height": 800})
            page = context.new_page()
            page.goto(start_url, wait_until="domcontentloaded", timeout=20000)

            for step_num in range(1, steps + 1):
                snapshot = extract_page_snapshot(page)
                decision = decide_action(req.goal, page.url, snapshot, history)
                logs.append({"step": step_num, "url": page.url, "decision": decision})
                history.append({"step": step_num, "url": page.url, "decision": decision})

                if decision.get("action") == "done":
                    final_summary = decision.get("value") or decision.get("reason") or "작업 완료"
                    break

                try:
                    execute_browser_action(page, decision)
                    page.wait_for_timeout(1000)
                except Exception as act_err:
                    logs[-1]["action_error"] = str(act_err)

                if step_num == steps and not final_summary:
                    snapshot_after = extract_page_snapshot(page)
                    final_summary = generate_with_fallback(
                        f"목표: {req.goal}\n현재 URL: {page.url}\n진행 기록: {json.dumps(history, ensure_ascii=False)}\n현재 화면 요약용 데이터: {snapshot_after[:2500]}\n지금까지 확인한 결과를 간결하게 정리해줘.",
                        system_instruction="너는 가상컴 에이전트다. 현재까지 확인된 결과만 사실대로 정리해라.",
                        temperature=0.2,
                    )

            browser.close()

        return JSONResponse({"summary": final_summary, "logs": logs})
    except Exception as e:
        return JSONResponse({"error": str(e), "logs": logs}, status_code=500)
