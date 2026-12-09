import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated

import openai
from fastapi import Depends, FastAPI, Header, HTTPException, Path, Query, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError

from langchain_course.config import (
    REDIS_URL,
    SESSION_MAX_MESSAGES,
    SESSION_TTL_SECONDS,
    get_api_key,
)
from langchain_course.profiles import PROFILES, Profile
from langchain_course.rag import build_graphs
from langchain_course.sessions import SessionBusy, SessionStore

logger = logging.getLogger(__name__)

# UUID версии 4: клиент создаёт его через crypto.randomUUID(); короткие и угадываемые ID не проходят
SESSION_ID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
MAX_MESSAGE_LENGTH = 500


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_api_key()   # без ключа сервер не стартует; интерактивного ввода на сервере нет
    redis_client = Redis.from_url(REDIS_URL, decode_responses=True)
    await redis_client.ping()   # без Redis сервер тоже не стартует
    app.state.redis = redis_client
    app.state.sessions = SessionStore(
        redis_client, ttl=SESSION_TTL_SECONDS, max_messages=SESSION_MAX_MESSAGES
    )
    app.state.graphs = build_graphs()
    try:
        yield
    finally:
        await redis_client.aclose()


app = FastAPI(title="КитGPT API", version="1.0.0", lifespan=lifespan)


def get_profile(
    x_site_key: Annotated[str | None, Header()] = None,
    site_key: Annotated[str | None, Query()] = None,   # для navigator.sendBeacon: заголовки там не задать
) -> Profile:
    profile = PROFILES.get(x_site_key or site_key or "")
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
    """Формат Server-Sent Events: JSON в одной строке, поэтому переносы строк не ломают поток."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def final_answer(state: dict | None) -> str:
    """Достаёт текст ответа из итогового состояния графа."""
    messages = (state or {}).get("messages") or []
    if not messages or not isinstance(messages[-1], AIMessage) or not isinstance(messages[-1].content, str):
        raise RuntimeError("Граф не вернул ответ")
    return messages[-1].content


async def stream_answer(graph, sessions: SessionStore, profile: Profile, session_id: str, message: str):
    try:
        async with sessions.locked(profile.key, session_id):
            history = await sessions.load(profile.key, session_id)
            inputs = {"messages": [*history, HumanMessage(content=message)]}
            streamed = False
            final_state = None
            async for mode, payload in graph.astream(inputs, stream_mode=["messages", "values"]):
                if mode == "values":
                    final_state = payload   # после последнего узла здесь полное состояние с ответом
                    continue
                chunk, meta = payload
                # только токены финального ответа: токены шага переписывания пропускаем
                if (
                    isinstance(chunk, AIMessageChunk)
                    and meta.get("langgraph_node") == "generate"
                    and isinstance(chunk.content, str)
                    and chunk.content
                ):
                    streamed = True
                    yield sse("token", {"text": chunk.content})

            answer = final_answer(final_state)
            if not streamed:   # модель не отдала токены по частям: отправляем ответ целиком
                yield sse("token", {"text": answer})
            # в историю пара попадает только после успешного ответа
            await sessions.append(profile.key, session_id, message, answer)
        yield sse("done", {})
    except SessionBusy:
        yield sse("error", {
            "code": "session_busy",
            "message": "Предыдущий вопрос ещё обрабатывается. Дождитесь ответа.",
        })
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
    except RedisError:
        logger.exception("Redis недоступен")
        yield sse("error", {
            "code": "storage",
            "message": f"Сервис временно недоступен. {profile.contacts}",
        })
    except Exception:
        logger.exception("Ошибка при обработке вопроса")
        yield sse("error", {
            "code": "internal",
            "message": f"Не удалось получить ответ. {profile.contacts}",
        })


@app.get("/api/v1/health")
async def health():
    return {"status": "ok"}


@app.get("/api/v1/health/ready")
async def ready(request: Request):
    try:
        await request.app.state.redis.ping()
    except RedisError:
        raise HTTPException(status_code=503, detail="Redis недоступен")
    return {"status": "ready"}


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
    return StreamingResponse(
        stream_answer(
            request.app.state.graphs[profile.key],
            request.app.state.sessions,
            profile,
            body.session_id,
            body.message,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# DELETE для обычного запроса (fetch, «Новый диалог»), POST /close для navigator.sendBeacon при выходе
@app.post("/api/v1/sessions/{session_id}/close", status_code=204)
@app.delete("/api/v1/sessions/{session_id}", status_code=204)
async def end_session(
    session_id: Annotated[str, Path(pattern=SESSION_ID_PATTERN)],
    request: Request,
    profile: CurrentProfile,
):
    await request.app.state.sessions.delete(profile.key, session_id)