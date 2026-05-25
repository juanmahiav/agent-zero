"""Streaming model output state."""

from __future__ import annotations

from .reasoning import ReasoningTagParser
from .types import ChatChunk


class ModelOutputStreamState:
    """Accumulates response and reasoning deltas without changing callbacks.

    This class centralizes the state previously held directly by
    ChatGenerationResult while preserving the same visible chunk behavior.
    """

    def __init__(self) -> None:
        self.reasoning = ""
        self.response = ""
        self.reasoning_parser = ReasoningTagParser()

    def add_chunk(self, chunk: ChatChunk) -> ChatChunk:
        processed_chunk = self.reasoning_parser.add_chunk(chunk)
        self.reasoning += processed_chunk.get("reasoning_delta", "")
        self.response += processed_chunk.get("response_delta", "")
        return processed_chunk

    def output(self) -> ChatChunk:
        return self.reasoning_parser.flush(self.response, self.reasoning)
