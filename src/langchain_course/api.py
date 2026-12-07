import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated

import openai
from fastapi import Depends, FastAPI, Header, HTTPException, Path, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, ConfigDict, Field

from langchain_course.profiles import PROFILES, Profile
from langchain_course.rag import build_graphs

logger = logging.getLogger(__name__)

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"
MAX_MESSAGE_LENGTH = 500


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("Не задана переменная окружения OPENROUTER_API_KEY")
    app.state.checkpointer = MemorySaver()         
    app.state.graphs = build_graphs(app.state.checkpointer)
    yield


app = FastAPI(title="КитGPT API", version="1.0.0", lifespan=lifespan)


def get_profile(x_site_key: Annotated[str | None, Header()] = None) -> Profile:
    profile = PROFILES.get(x_site_key or "")
    if profile is None:
        raise HTTPException(
            status_code=401,
            detail="Неизвестный или отсутствующий ключ сайта (заголовок X-Site-Key)",
        )
    return profile


CurrentProfile = Annotated[Profile, Depends(get_profile)]


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)
    session_id: str = Field(pattern=SESSION_ID_PATTERN)


def sse(event: str, data: dict) -> str:
    """Формат Server-Sent Events: JSON в одной строке, поэтому переносы строк не ломают поток. эту функцию сделал клод"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_answer(graph, profile: Profile, thread_id: str, message: str):
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [HumanMessage(content=message)]}
    streamed = False
    try:
        async for chunk, meta in graph.astream(inputs, config, stream_mode="messages"):
            if (
                isinstance(chunk, AIMessageChunk)
                and meta.get("langgraph_node") == "generate"
                and isinstance(chunk.content, str)
                and chunk.content
            ):
                streamed = True
                yield sse("token", {"text": chunk.content})

        if not streamed:  
            state = await graph.aget_state(config)
            yield sse("token", {"text": state.values["messages"][-1].content})

        yield sse("done", {})
    except (
        openai.RateLimitError,
        openai.InternalServerError,
        openai.APITimeoutError,
        openai.APIConnectionError,
    ) as exc:
        logger.warning("Модель недоступна: %s", type(exc).__name__)
        yield sse("error", {
            "code": "busy",
            "message": f"Сервис сейчас перегружен. Попробуйте через минуту. {profile.contacts}",
        })
    except Exception:
        logger.exception("Ошибка при обработке вопроса")
        yield sse("error", {
            "code": "internal",
            "message": f"Не удалось получить ответ. {profile.contacts}",
        })


@app.get("/api/v1/health")
async def health():
    return {"status": "ok", "profiles": list(PROFILES)}


@app.get("/api/v1/profile")
async def profile_info(profile: CurrentProfile):
    return {
        "name": profile.name,
        "greeting": profile.greeting,
        "suggestions": list(profile.suggestions),
        "max_message_length": MAX_MESSAGE_LENGTH,
    }


@app.post("/api/v1/chat")
async def chat(body: ChatRequest, request: Request, profile: CurrentProfile):
    graph = request.app.state.graphs[profile.key]
    thread_id = f"{profile.key}:{body.session_id}"   
    return StreamingResponse(
        stream_answer(graph, profile, thread_id, body.message),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.delete("/api/v1/sessions/{session_id}", status_code=204)
async def delete_session(
    session_id: Annotated[str, Path(pattern=SESSION_ID_PATTERN)],
    request: Request,
    profile: CurrentProfile,
):
    request.app.state.checkpointer.delete_thread(f"{profile.key}:{session_id}")