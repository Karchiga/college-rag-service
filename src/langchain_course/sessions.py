"""История диалога в Redis: хранится только на время сеанса и удаляется через TTL бездействия."""
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from redis.asyncio import Redis

_MESSAGE_CLASSES = {"human": HumanMessage, "ai": AIMessage}


class SessionBusy(Exception):
    """В этом сеансе уже обрабатывается предыдущий вопрос."""


def _encode(role: str, text: str) -> str:
    return json.dumps({"r": role, "c": text}, ensure_ascii=False)


def _decode(raw: str | bytes) -> BaseMessage:
    item = json.loads(raw)
    return _MESSAGE_CLASSES[item["r"]](content=item["c"])


class SessionStore:
    """Сеанс это список сообщений в Redis под ключом kitgpt:{профиль}:{id сеанса}.

    Каждое обращение продлевает TTL: сеанс живёт, пока пользователь активен, и исчезает
    через ``ttl`` секунд бездействия. Хранятся только последние ``max_messages`` сообщений.
    """

    def __init__(self, client: Redis, *, ttl: int, max_messages: int, lock_timeout: int = 120):
        self._redis = client
        self._ttl = ttl
        self._max_messages = max_messages
        self._lock_timeout = lock_timeout

    @staticmethod
    def _key(profile_key: str, session_id: str) -> str:
        return f"kitgpt:{profile_key}:{session_id}"

    async def load(self, profile_key: str, session_id: str) -> list[BaseMessage]:
        """Возвращает историю и продлевает сеанс."""
        key = self._key(profile_key, session_id)
        raw = await self._redis.lrange(key, 0, -1)
        if raw:
            await self._redis.expire(key, self._ttl)
        return [_decode(item) for item in raw]

    async def append(self, profile_key: str, session_id: str, question: str, answer: str) -> None:
        """Дописывает пару «вопрос, ответ» одной транзакцией; вызывать после успешного ответа."""
        key = self._key(profile_key, session_id)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, _encode("human", question), _encode("ai", answer))
            pipe.ltrim(key, -self._max_messages, -1)
            pipe.expire(key, self._ttl)
            await pipe.execute()

    async def delete(self, profile_key: str, session_id: str) -> None:
        await self._redis.delete(self._key(profile_key, session_id))

    @asynccontextmanager
    async def locked(self, profile_key: str, session_id: str) -> AsyncIterator[None]:
        """Не даёт обрабатывать два вопроса одного сеанса одновременно."""
        lock_key = f"{self._key(profile_key, session_id)}:lock"
        token = uuid.uuid4().hex
        # NX: ключ создаётся, только если его ещё нет; EX: замок исчезнет сам, если процесс упадёт
        if not await self._redis.set(lock_key, token, nx=True, ex=self._lock_timeout):
            raise SessionBusy
        try:
            yield
        finally:
            current = await self._redis.get(lock_key)
            if isinstance(current, bytes):
                current = current.decode()
            if current == token:   # чужой замок (если наш уже истёк) не трогаем
                await self._redis.delete(lock_key)