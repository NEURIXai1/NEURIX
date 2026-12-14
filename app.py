import json
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="NEURIX API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash-lite"]


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    stream: bool | None = False


class AgentRunRequest(BaseModel):
    url: str = ""
    goal: str
    max_steps: int = 6


def get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY 환경변수가 설정되지 않았습니다.")
    return genai.Client(api_key=api_key)


def generate_with_fallback(prompt: str, system_instruction: str | None = None) -> str:
    client = get_client()
    last_err = None
    for m in MODELS:
        try:
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.4,
            )
            res = client.models.generate_content(
                model=m,
                contents=prompt,
                config=config,
            )
            if res.text:
                return res.text
        except Exception as e:
            last_err = e
    raise RuntimeError(str(last_err) if last_err else "모델 호출 실패")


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

        reply_text = generate_with_fallback(prompt, system_instruction=system_instruction)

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


@app.post("/api/run")
def run_agent(req: AgentRunRequest):
    try:
        prompt = (
            f"대상 URL: {req.url or '지정 없음'}\n"
            f"요청 목표: {req.goal}\n"
            "요청 목표를 명확하고 간결하게 수행해 답변해줘."
        )
        summary = generate_with_fallback(
            prompt,
            system_instruction="너는 NEURIX AI다. 사용자의 질문과 웹 관련 요청을 명확하고 직접적으로 정리해 답하라.",
        )
        return JSONResponse(
            {
                "summary": summary,
                "logs": [
                    {
                        "step": 1,
                        "decision": {
                            "action": "done",
                            "reason": "클라우드 백엔드 응답 완료",
                        },
                    }
                ],
            }
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
