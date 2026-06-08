from dataclasses import dataclass, field
import json
from enum import Enum
import logging
import os
from typing import (
    Any,
    Awaitable,
    Callable,
    List,
    Optional,
    Iterator,
    AsyncIterator,
    Tuple,
    TypedDict,
)

from litellm import completion, acompletion, embedding
import litellm
import openai
from litellm.types.utils import ModelResponse

from helpers import dotenv
from helpers import settings, dirty_json, images
from helpers.dotenv import load_dotenv
from helpers.providers import ModelType as ProviderModelType, get_provider_config
from helpers.rate_limiter import RateLimiter
from helpers.tokens import approximate_tokens
from helpers import dirty_json
from helpers.extension import extensible  # extensible: allows plugins to intercept get_api_key()
from helpers.model_output import (
    ModelOutputStreamState,
    apply_structured_output_kwargs,
    parse_tool_requests,
)

from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.outputs.chat_generation import ChatGenerationChunk
from langchain_core.callbacks.manager import (
    CallbackManagerForLLMRun,
    AsyncCallbackManagerForLLMRun,
)
from langchain_core.messages import (
    BaseMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
)
from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer
from pydantic import ConfigDict


# keep provider logging quiet in normal operation
def turn_off_logging():
    os.environ["LITELLM_LOG"] = "ERROR"  # only errors
    litellm.suppress_debug_info = True
    # Silence **all** LiteLLM sub-loggers (utils, cost_calculator…)
    for name in logging.Logger.manager.loggerDict:
        if name.lower().startswith("litellm"):
            logging.getLogger(name).setLevel(logging.ERROR)


# init
load_dotenv()
turn_off_logging()

class ModelType(Enum):
    CHAT = "Chat"
    EMBEDDING = "Embedding"


@dataclass
class ModelConfig:
    type: ModelType
    provider: str
    name: str
    api_key: str = ""
    api_base: str = ""
    ctx_length: int = 0
    limit_requests: int = 0
    limit_input: int = 0
    limit_output: int = 0
    vision: bool = False
    kwargs: dict = field(default_factory=dict)

    def build_kwargs(self):
        kwargs = self.kwargs.copy() or {}
        if self.api_key and "api_key" not in kwargs:
            kwargs["api_key"] = self.api_key
        if self.api_base and "api_base" not in kwargs:
            kwargs["api_base"] = self.api_base
        return kwargs


class ChatChunk(TypedDict):
    """Simplified response chunk for chat models."""
    response_delta: str
    reasoning_delta: str

class ChatGenerationResult:
    """Chat generation result object.

    Public compatibility wrapper around the model-output stream state. Keeping
    this class name avoids changing existing call sites while centralizing
    reasoning/content separation in helpers.model_output.
    """

    def __init__(self, chunk: ChatChunk | None = None):
        self._state = ModelOutputStreamState()
        if chunk:
            self.add_chunk(chunk)

    @property
    def reasoning(self) -> str:
        return self._state.reasoning

    @reasoning.setter
    def reasoning(self, value: str) -> None:
        self._state.reasoning = value or ""

    @property
    def response(self) -> str:
        return self._state.response

    @response.setter
    def response(self, value: str) -> None:
        self._state.response = value or ""

    @property
    def unprocessed(self) -> str:
        return self._state.reasoning_parser.unprocessed

    def add_chunk(self, chunk: ChatChunk) -> ChatChunk:
        return self._state.add_chunk(chunk)

    def output(self) -> ChatChunk:
        return self._state.output()


rate_limiters: dict[str, RateLimiter] = {}
api_keys_round_robin: dict[str, int] = {}


@extensible
def get_api_key(service: str) -> str:
    # get api key for the service
    key = (
        dotenv.get_dotenv_value(f"API_KEY_{service.upper()}")
        or dotenv.get_dotenv_value(f"{service.upper()}_API_KEY")
        or dotenv.get_dotenv_value(f"{service.upper()}_API_TOKEN")
        or "None"
    )
    # if the key contains a comma, use round-robin
    if "," in key:
        api_keys = [k.strip() for k in key.split(",") if k.strip()]
        api_keys_round_robin[service] = api_keys_round_robin.get(service, -1) + 1
        key = api_keys[api_keys_round_robin[service] % len(api_keys)]
    return key


def get_rate_limiter(
    provider: str, name: str, requests: int, input: int, output: int
) -> RateLimiter:
    key = f"{provider}\\{name}"
    rate_limiters[key] = limiter = rate_limiters.get(key, RateLimiter(seconds=60))
    limiter.limits["requests"] = requests or 0
    limiter.limits["input"] = input or 0
    limiter.limits["output"] = output or 0
    return limiter


def _is_transient_litellm_error(exc: Exception) -> bool:
    """Uses status_code when available, else falls back to exception types"""
    # Prefer explicit status codes if present
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        if status_code in (408, 429, 500, 502, 503, 504):
            return True
        # Treat other 5xx as retriable
        if status_code >= 500:
            return True
        return False

    # Fallback to exception classes mapped by LiteLLM/OpenAI
    transient_types = (
        getattr(openai, "APITimeoutError", Exception),
        getattr(openai, "APIConnectionError", Exception),
        getattr(openai, "RateLimitError", Exception),
        getattr(openai, "APIError", Exception),
        getattr(openai, "InternalServerError", Exception),
        # Some providers map overloads to ServiceUnavailable-like errors
        getattr(openai, "APIStatusError", Exception),
    )
    return isinstance(exc, transient_types)


async def apply_rate_limiter(
    model_config: ModelConfig | None,
    input_text: str,
    rate_limiter_callback: (
        Callable[[str, str, int, int], Awaitable[bool]] | None
    ) = None,
):
    if not model_config:
        return
    limiter = get_rate_limiter(
        model_config.provider,
        model_config.name,
        model_config.limit_requests,
        model_config.limit_input,
        model_config.limit_output,
    )
    limiter.add(input=approximate_tokens(input_text))
    limiter.add(requests=1)
    await limiter.wait(rate_limiter_callback)
    return limiter


def apply_rate_limiter_sync(
    model_config: ModelConfig | None,
    input_text: str,
    rate_limiter_callback: (
        Callable[[str, str, int, int], Awaitable[bool]] | None
    ) = None,
):
    if not model_config:
        return
    import asyncio, nest_asyncio

    nest_asyncio.apply()
    return asyncio.run(
        apply_rate_limiter(model_config, input_text, rate_limiter_callback)
    )


class LiteLLMChatWrapper(SimpleChatModel):
    model_name: str
    provider: str
    kwargs: dict = {}

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="allow",
        validate_assignment=False,
    )

    def __init__(
        self,
        model: str,
        provider: str,
        model_config: Optional[ModelConfig] = None,
        **kwargs: Any,
    ):
        model_value = f"{provider}/{model}"
        super().__init__(model_name=model_value, provider=provider, kwargs=kwargs)  # type: ignore
        # Set A0 model config as instance attribute after parent init
        self.a0_model_conf = model_config

    @property
    def _llm_type(self) -> str:
        return "litellm-chat"

    def _convert_messages(self, messages: List[BaseMessage], explicit_caching: bool = False) -> List[dict]:
        result = []
        # Map LangChain message types to LiteLLM roles
        role_mapping = {
            "human": "user",
            "ai": "assistant",
            "system": "system",
            "tool": "tool",
        }
        for m in messages:
            role = role_mapping.get(m.type, m.type)
            message_dict = {"role": role, "content": images.prepare_content(m.content)}

            # Handle tool calls for AI messages
            tool_calls = getattr(m, "tool_calls", None)
            if tool_calls:
                # Convert LangChain tool calls to LiteLLM format
                new_tool_calls = []
                for tool_call in tool_calls:
                    # Ensure arguments is a JSON string
                    args = tool_call["args"]
                    if isinstance(args, dict):
                        import json

                        args_str = json.dumps(args)
                    else:
                        args_str = str(args)

                    new_tool_calls.append(
                        {
                            "id": tool_call.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": tool_call["name"],
                                "arguments": args_str,
                            },
                        }
                    )
                message_dict["tool_calls"] = new_tool_calls

            # Handle tool call ID for ToolMessage
            tool_call_id = getattr(m, "tool_call_id", None)
            if tool_call_id:
                message_dict["tool_call_id"] = tool_call_id

            # fix messages with empty content, this breaks some LLMs
            content = message_dict.get("content")
            has_content = bool(content) if not isinstance(content, list) else len(content) > 0
            if not has_content:
                message_dict["content"] = "empty"

            result.append(message_dict)

        if explicit_caching and result:
            if result[0]["role"] == "system":
                result[0]["cache_control"] = {"type": "ephemeral"}
            for i in range(len(result) - 1, -1, -1):
                if result[i]["role"] == "assistant":
                    result[i]["cache_control"] = {"type": "ephemeral"}
                    break

        return result

    def _call(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        import asyncio

        msgs = self._convert_messages(messages)

        # Apply rate limiting if configured
        apply_rate_limiter_sync(self.a0_model_conf, str(msgs))

        # Call the model
        call_kwargs = _prepare_chat_call_kwargs({**self.kwargs, **kwargs})
        resp = completion(
            model=self.model_name, messages=msgs, stop=stop, **call_kwargs
        )

        # Parse output
        parsed = _parse_chunk(resp)
        output = ChatGenerationResult(parsed).output()
        return output["response_delta"]

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        import asyncio

        msgs = self._convert_messages(messages)

        # Apply rate limiting if configured
        apply_rate_limiter_sync(self.a0_model_conf, str(msgs))

        result = ChatGenerationResult()
        call_kwargs = _prepare_chat_call_kwargs({**self.kwargs, **kwargs})

        tool_call_accumulator = _StreamingToolCallAccumulator()
        for chunk in completion(
            model=self.model_name,
            messages=msgs,
            stream=True,
            stop=stop,
            **call_kwargs,
        ):
            # parse chunk
            parsed = _parse_chunk(chunk, tool_call_accumulator) # chunk parsing
            output = result.add_chunk(parsed) # chunk processing

            # Only yield chunks with non-None content
            if output["response_delta"]:
                yield ChatGenerationChunk(
                    message=AIMessageChunk(content=output["response_delta"])
                )

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        msgs = self._convert_messages(messages)

        # Apply rate limiting if configured
        await apply_rate_limiter(self.a0_model_conf, str(msgs))

        result = ChatGenerationResult()
        call_kwargs = _prepare_chat_call_kwargs({**self.kwargs, **kwargs})

        response = await acompletion(
            model=self.model_name,
            messages=msgs,
            stream=True,
            stop=stop,
            **call_kwargs,
        )
        tool_call_accumulator = _StreamingToolCallAccumulator()
        async for chunk in response:  # type: ignore
            # parse chunk
            parsed = _parse_chunk(chunk, tool_call_accumulator) # chunk parsing
            output = result.add_chunk(parsed) # chunk processing

            # Only yield chunks with non-None content
            if output["response_delta"]:
                yield ChatGenerationChunk(
                    message=AIMessageChunk(content=output["response_delta"])
                )

    async def unified_call(
        self,
        system_message="",
        user_message="",
        messages: List[BaseMessage] | None = None,
        response_callback: Callable[[str, str], Awaitable[str | None]] | None = None,
        reasoning_callback: Callable[[str, str], Awaitable[None]] | None = None,
        tokens_callback: Callable[[str, int], Awaitable[None]] | None = None,
        rate_limiter_callback: (
            Callable[[str, str, int, int], Awaitable[bool]] | None
        ) = None,
        explicit_caching: bool = False,
        **kwargs: Any,
    ) -> Tuple[str, str]:

        turn_off_logging()

        if not messages:
            messages = []
        # construct messages
        if system_message:
            messages.insert(0, SystemMessage(content=system_message))
        if user_message:
            messages.append(HumanMessage(content=user_message))

        # convert to litellm format
        msgs_conv = self._convert_messages(messages, explicit_caching=explicit_caching)

        # Apply rate limiting if configured
        limiter = await apply_rate_limiter(
            self.a0_model_conf, str(msgs_conv), rate_limiter_callback
        )

        # Prepare call kwargs and retry config (strip A0-only params before calling LiteLLM)
        call_kwargs: dict[str, Any] = _prepare_chat_call_kwargs({**self.kwargs, **kwargs})
        max_retries: int = int(call_kwargs.pop("a0_retry_attempts", 2))
        retry_delay_s: float = float(call_kwargs.pop("a0_retry_delay_seconds", 1.5))
        stream = reasoning_callback is not None or response_callback is not None or tokens_callback is not None

        # results
        result = ChatGenerationResult()

        attempt = 0
        while True:
            got_any_chunk = False
            try:
                # call model
                _completion = await acompletion(
                    model=self.model_name,
                    messages=msgs_conv,
                    stream=stream,
                    **call_kwargs,
                )

                if stream:
                    # iterate over chunks
                    stop_response: str | None = None
                    try:
                        tool_call_accumulator = _StreamingToolCallAccumulator()
                        async for chunk in _completion:  # type: ignore
                            got_any_chunk = True
                            # parse chunk
                            parsed = _parse_chunk(chunk, tool_call_accumulator)
                            output = result.add_chunk(parsed)

                            # collect reasoning delta and call callbacks
                            if output["reasoning_delta"]:
                                if reasoning_callback:
                                    await reasoning_callback(output["reasoning_delta"], result.reasoning)
                                if tokens_callback:
                                    await tokens_callback(
                                        output["reasoning_delta"],
                                        approximate_tokens(output["reasoning_delta"]),
                                    )
                                # Add output tokens to rate limiter if configured
                                if limiter:
                                    limiter.add(output=approximate_tokens(output["reasoning_delta"]))
                            # collect response delta and call callbacks
                            if output["response_delta"]:
                                if response_callback:
                                    stop_response = await response_callback(
                                        output["response_delta"], result.response
                                    )
                                if tokens_callback:
                                    await tokens_callback(
                                        output["response_delta"],
                                        approximate_tokens(output["response_delta"]),
                                    )
                                # Add output tokens to rate limiter if configured
                                if limiter:
                                    limiter.add(output=approximate_tokens(output["response_delta"]))
                            if stop_response is not None:
                                result.response = stop_response
                                break
                    finally:
                        if stop_response is not None and hasattr(_completion, "aclose"):
                            await _completion.aclose()  # type: ignore[attr-defined]

                # non-stream response
                else:
                    parsed = _parse_chunk(_completion)
                    output = result.add_chunk(parsed)
                    if limiter:
                        if output["response_delta"]:
                            limiter.add(output=approximate_tokens(output["response_delta"]))
                        if output["reasoning_delta"]:
                            limiter.add(output=approximate_tokens(output["reasoning_delta"]))

                # Successful completion of stream
                return result.response, result.reasoning

            except Exception as e:
                import asyncio

                # Retry only if no chunks received and error is transient
                if got_any_chunk or not _is_transient_litellm_error(e) or attempt >= max_retries:
                    raise
                attempt += 1
                await asyncio.sleep(retry_delay_s)


class LiteLLMEmbeddingWrapper(Embeddings):
    model_name: str
    kwargs: dict = {}
    a0_model_conf: Optional[ModelConfig] = None

    def __init__(
        self,
        model: str,
        provider: str,
        model_config: Optional[ModelConfig] = None,
        **kwargs: Any,
    ):
        self.model_name = f"{provider}/{model}" if provider != "openai" else model
        self.kwargs = kwargs
        self.a0_model_conf = model_config

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # Apply rate limiting if configured
        apply_rate_limiter_sync(self.a0_model_conf, " ".join(texts))

        resp = embedding(model=self.model_name, input=texts, **self.kwargs)
        return [
            item.get("embedding") if isinstance(item, dict) else item.embedding  # type: ignore
            for item in resp.data  # type: ignore
        ]

    def embed_query(self, text: str) -> List[float]:
        # Apply rate limiting if configured
        apply_rate_limiter_sync(self.a0_model_conf, text)

        resp = embedding(model=self.model_name, input=[text], **self.kwargs)
        item = resp.data[0]  # type: ignore
        return item.get("embedding") if isinstance(item, dict) else item.embedding  # type: ignore


class LocalSentenceTransformerWrapper(Embeddings):
    """Local wrapper for sentence-transformers models to avoid HuggingFace API calls"""

    def __init__(
        self,
        provider: str,
        model: str,
        model_config: Optional[ModelConfig] = None,
        **kwargs: Any,
    ):
        # Clean common user-input mistakes
        model = model.strip().strip('"').strip("'")

        # Remove the "sentence-transformers/" prefix if present
        if model.startswith("sentence-transformers/"):
            model = model[len("sentence-transformers/") :]

        # Filter kwargs for SentenceTransformer only (no LiteLLM params like 'stream_timeout')
        st_allowed_keys = {
            "device",
            "cache_folder",
            "use_auth_token",
            "revision",
            "trust_remote_code",
            "model_kwargs",
        }
        st_kwargs = {k: v for k, v in (kwargs or {}).items() if k in st_allowed_keys}

        self.model = SentenceTransformer(model, **st_kwargs)
        self.model_name = model
        self.a0_model_conf = model_config

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # Apply rate limiting if configured
        apply_rate_limiter_sync(self.a0_model_conf, " ".join(texts))

        embeddings = self.model.encode(texts, convert_to_tensor=False)  # type: ignore
        return embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings  # type: ignore

    def embed_query(self, text: str) -> List[float]:
        # Apply rate limiting if configured
        apply_rate_limiter_sync(self.a0_model_conf, text)

        embedding = self.model.encode([text], convert_to_tensor=False)  # type: ignore
        result = (
            embedding[0].tolist() if hasattr(embedding[0], "tolist") else embedding[0]
        )
        return result  # type: ignore


def _get_litellm_chat(
    cls: type = LiteLLMChatWrapper,
    model_name: str = "",
    provider_name: str = "",
    model_config: Optional[ModelConfig] = None,
    **kwargs: Any,
):
    # use api key from kwargs or env
    api_key = kwargs.pop("api_key", None) or get_api_key(provider_name)

    # Only pass API key if key is not a placeholder
    if api_key and api_key not in ("None", "NA"):
        kwargs["api_key"] = api_key

    provider_name, model_name, kwargs = _adjust_call_args(
        provider_name, model_name, kwargs
    )
    return cls(
        provider=provider_name, model=model_name, model_config=model_config, **kwargs
    )


def _get_litellm_embedding(
    model_name: str,
    provider_name: str,
    model_config: Optional[ModelConfig] = None,
    **kwargs: Any,
):
    # Check if this is a local sentence-transformers model
    if provider_name == "huggingface" and model_name.startswith(
        "sentence-transformers/"
    ):
        # Use local sentence-transformers instead of LiteLLM for local models
        provider_name, model_name, kwargs = _adjust_call_args(
            provider_name, model_name, kwargs
        )
        return LocalSentenceTransformerWrapper(
            provider=provider_name,
            model=model_name,
            model_config=model_config,
            **kwargs,
        )

    # use api key from kwargs or env
    api_key = kwargs.pop("api_key", None) or get_api_key(provider_name)

    # Only pass API key if key is not a placeholder
    if api_key and api_key not in ("None", "NA"):
        kwargs["api_key"] = api_key

    provider_name, model_name, kwargs = _adjust_call_args(
        provider_name, model_name, kwargs
    )
    return LiteLLMEmbeddingWrapper(
        model=model_name, provider=provider_name, model_config=model_config, **kwargs
    )


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


class _StreamingToolCallAccumulator:
    """Accumulate provider-native streamed tool-call deltas per response stream."""

    def __init__(self) -> None:
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._emitted: set[int] = set()

    def add_tool_calls(self, tool_calls: Any) -> Any | None:
        if not isinstance(tool_calls, list) or not tool_calls:
            return None

        completed: list[dict[str, Any]] = []
        for position, tool_call in enumerate(tool_calls):
            index = _field(tool_call, "index", position)
            if not isinstance(index, int):
                index = position
            if index in self._emitted:
                continue

            state = self._tool_calls.setdefault(
                index,
                {"id": None, "type": None, "function": {"name": None, "arguments": ""}},
            )

            call_id = _field(tool_call, "id")
            if call_id:
                state["id"] = call_id
            call_type = _field(tool_call, "type")
            if call_type:
                state["type"] = call_type

            function = _field(tool_call, "function")
            if isinstance(function, dict) or function is not None:
                name = _field(function, "name")
                if name:
                    state["function"]["name"] = name

                arguments = _field(function, "arguments")
                if isinstance(arguments, dict):
                    state["function"]["arguments"] = arguments
                elif isinstance(arguments, str):
                    current = state["function"].get("arguments")
                    state["function"]["arguments"] = (
                        (current if isinstance(current, str) else "") + arguments
                    )

            completed_call = self._completed_call(state)
            if completed_call is not None:
                completed.append(completed_call)
                self._emitted.add(index)

        return completed or None

    def _completed_call(self, state: dict[str, Any]) -> dict[str, Any] | None:
        function = state.get("function") or {}
        name = function.get("name")
        if not isinstance(name, str) or not name:
            return None

        arguments = function.get("arguments", "")
        if isinstance(arguments, dict):
            args = dict(arguments)
        elif isinstance(arguments, str):
            if not arguments.strip():
                return None
            try:
                args = json.loads(arguments)
            except Exception:
                return None
            if not isinstance(args, dict):
                return None
        else:
            return None

        completed: dict[str, Any] = {"function": {"name": name, "arguments": args}}
        if state.get("id"):
            completed["id"] = state["id"]
        if state.get("type"):
            completed["type"] = state["type"]
        return completed


def _parse_chunk(
    chunk: Any, tool_call_accumulator: _StreamingToolCallAccumulator | None = None
) -> ChatChunk:
    choice = chunk["choices"][0]
    delta = _field(choice, "delta", {}) or {}
    message = _field(choice, "message", {}) or _field(_field(choice, "model_extra", {}) or {}, "message", {}) or {}

    response_delta = _field(delta, "content", "") or _field(message, "content", "") or ""
    reasoning_delta = (
        _field(delta, "reasoning_content", "")
        or _field(message, "reasoning_content", "")
        or _field(delta, "reasoning", "")
        or _field(message, "reasoning", "")
        or ""
    )

    if not response_delta:
        for candidate in (delta, message):
            tool_calls = _field(candidate, "tool_calls")
            if tool_call_accumulator is not None and tool_calls is not None:
                tool_calls = tool_call_accumulator.add_tool_calls(tool_calls)
                if tool_calls is None:
                    continue

            provider_tool_shape = {
                "tool_calls": tool_calls,
                "function_call": _field(candidate, "function_call"),
            }
            if provider_tool_shape["tool_calls"] is None:
                provider_tool_shape.pop("tool_calls")
            if provider_tool_shape["function_call"] is None:
                provider_tool_shape.pop("function_call")
            if not provider_tool_shape:
                continue
            requests = parse_tool_requests(provider_tool_shape)
            if requests:
                response_delta = "\n".join(
                    json.dumps(request.as_dict(), ensure_ascii=False)
                    for request in requests
                )
                break

    return ChatChunk(reasoning_delta=reasoning_delta, response_delta=response_delta)


def _without_stream_kwarg(kwargs: dict[str, Any]) -> dict[str, Any]:
    kwargs.pop("stream", None)
    return kwargs


def _prepare_chat_call_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Strip A0-only call options and apply neutral structured-output hints.

    `a0_structured_output` is the preferred internal key. `structured_output` is
    accepted as a convenience alias. Existing provider-native `response_format`
    still wins inside apply_structured_output_kwargs().
    """

    call_kwargs = _without_stream_kwarg(dict(kwargs))
    structured_spec = call_kwargs.pop("a0_structured_output", None)
    if structured_spec is None:
        structured_spec = call_kwargs.pop("structured_output", None)
    else:
        call_kwargs.pop("structured_output", None)
    return apply_structured_output_kwargs(call_kwargs, structured_spec)



def _adjust_call_args(provider_name: str, model_name: str, kwargs: dict):

    # remap other to openai for litellm
    if provider_name == "other":
        provider_name = "openai"

    return provider_name, model_name, kwargs


def _merge_provider_defaults(
    provider_type: ProviderModelType, original_provider: str, kwargs: dict
) -> tuple[str, dict]:
    # Normalize .env-style numeric strings (e.g., "timeout=30") into ints/floats for LiteLLM
    def _normalize_values(values: dict) -> dict:
        result: dict[str, Any] = {}
        for k, v in values.items():
            if isinstance(v, str):
                try:
                    result[k] = int(v)
                except ValueError:
                    try:
                        result[k] = float(v)
                    except ValueError:
                        result[k] = v
            else:
                result[k] = v
        return result

    provider_name = original_provider  # default: unchanged
    cfg = get_provider_config(provider_type, original_provider)
    if cfg:
        provider_name = cfg.get("litellm_provider", original_provider).lower()

        # Extra arguments nested under `kwargs` for readability
        extra_kwargs = cfg.get("kwargs") if isinstance(cfg, dict) else None  # type: ignore[arg-type]
        if isinstance(extra_kwargs, dict):
            for k, v in extra_kwargs.items():
                kwargs.setdefault(k, v)

    # Inject API key based on the *original* provider id if still missing
    if "api_key" not in kwargs:
        key = get_api_key(original_provider)
        if key and key not in ("None", "NA"):
            kwargs["api_key"] = key

    # Merge LiteLLM global kwargs (timeouts, stream_timeout, etc.)
    try:
        global_kwargs = settings.get_settings().get("litellm_global_kwargs", {})  # type: ignore[union-attr]
    except Exception:
        global_kwargs = {}
    if isinstance(global_kwargs, dict):
        for k, v in _normalize_values(global_kwargs).items():
            kwargs.setdefault(k, v)

    return provider_name, kwargs


def get_chat_model(
    provider: str, name: str, model_config: Optional[ModelConfig] = None, **kwargs: Any
) -> LiteLLMChatWrapper:
    orig = provider.lower()
    provider_name, kwargs = _merge_provider_defaults("chat", orig, kwargs)
    return _get_litellm_chat(
        LiteLLMChatWrapper, name, provider_name, model_config, **kwargs
    )

def get_embedding_model(
    provider: str, name: str, model_config: Optional[ModelConfig] = None, **kwargs: Any
) -> LiteLLMEmbeddingWrapper | LocalSentenceTransformerWrapper:
    orig = provider.lower()
    provider_name, kwargs = _merge_provider_defaults("embedding", orig, kwargs)
    return _get_litellm_embedding(name, provider_name, model_config, **kwargs)
