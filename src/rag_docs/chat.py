"""Ask a chat model for a reply through an OpenAI-compatible API.

The rest of the code depends on the ChatModel protocol, not on the OpenAI SDK: the tests use
a scripted fake model without network access, and another provider needs only another class.
The answer step sends a whole conversation, not one prompt: when it asks the model to fix a
reply, the model sees its own reply and the list of problems after it.

ChatError covers what makes a reply unusable before anyone reads it: a failed request, a
reply without choices, a reply without text. What the text says is not checked here. Text
that is not valid JSON, or quotes that are not in the sources, are mistakes of the model:
the answer step finds them and can ask the model to fix them. A failed request is a mistake
of the provider, and the SDK has already retried it.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, Self

from openai import OpenAI, OpenAIError, omit

from rag_docs.core.config import Settings

logger = logging.getLogger(__name__)

type Role = Literal["system", "user", "assistant"]


class ChatError(Exception):
    """The chat model provider failed or returned a reply without text.

    The message describes the problem for the operator of the service, not for the user who
    asked: the API answers with a generic 502 and logs the message.
    """


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class Usage:
    """Tokens of one request, as the provider counted them: what the request costs."""

    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class ChatReply:
    """The text of a reply.

    usage is None when the provider did not report it: a count of 0 would be a lie.
    truncated means the model stopped at CHAT_MAX_TOKENS, not because it had finished: the
    end of the text is missing.
    """

    text: str
    usage: Usage | None
    truncated: bool


class ChatModel(Protocol):
    """Anything that continues a conversation with one reply."""

    @property
    def model(self) -> str:
        """The name of the model: reported with every answer."""
        ...

    def complete(self, messages: Sequence[ChatMessage]) -> ChatReply:
        """Return the model's reply to the messages, the oldest message first."""
        ...


class OpenAIChatModel:
    """ChatModel for any OpenAI-compatible chat completions API (DeepInfra, OpenAI, Ollama)."""

    def __init__(
        self,
        client: OpenAI,
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._json_mode = json_mode

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        # The same provider, key and limits as the embeddings (OpenAIEmbedder.from_settings).
        client = OpenAI(
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=str(settings.llm_base_url),
            timeout=settings.llm_timeout,
            # The SDK retries timeouts, connection errors, 429 and 5xx with a backoff.
            max_retries=settings.llm_max_retries,
        )
        return cls(
            client,
            model=settings.chat_model,
            temperature=settings.chat_temperature,
            max_tokens=settings.chat_max_tokens,
            json_mode=settings.chat_json_mode,
        )

    @property
    def model(self) -> str:
        return self._model

    def complete(self, messages: Sequence[ChatMessage]) -> ChatReply:
        """Send the conversation and return the first choice of the reply.

        Raises ValueError for an empty conversation (before any request), ChatError if the
        request fails or the reply has no text.
        """
        if not messages:
            msg = "the conversation has no messages"
            raise ValueError(msg)
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": message.role, "content": message.content} for message in messages
                ],
                temperature=self._temperature,
                # max_tokens, not the newer max_completion_tokens: every OpenAI-compatible
                # server knows max_tokens, not all of them know the newer name.
                max_tokens=self._max_tokens,
                # json_object makes the provider return valid JSON. omit leaves the field out
                # of the request: a server that does not know it may reject even a null.
                response_format={"type": "json_object"} if self._json_mode else omit,
            )
        except OpenAIError as error:
            msg = f"the chat request failed: {error}"
            raise ChatError(msg) from error

        if not response.choices:
            msg = f"the model {self._model} returned a reply without choices"
            raise ChatError(msg)
        choice = response.choices[0]
        text = choice.message.content
        if text is None or not text.strip():
            msg = (
                f"the model {self._model} returned an empty reply "
                f"(finish_reason: {choice.finish_reason})"
            )
            if choice.finish_reason == "length":
                # A reasoning model can spend the whole limit on its hidden reasoning.
                msg += ": CHAT_MAX_TOKENS is too small"
            raise ChatError(msg)

        usage = None
        if response.usage is not None:
            usage = Usage(response.usage.prompt_tokens, response.usage.completion_tokens)
            logger.info(
                "Chat reply from %s: %d prompt and %d completion tokens",
                self._model,
                usage.prompt_tokens,
                usage.completion_tokens,
            )
        return ChatReply(text=text, usage=usage, truncated=choice.finish_reason == "length")
