from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from helpers.model_output.stream import ModelOutputStreamState
from helpers.model_output.types import ChatChunk


def test_split_reasoning_tag_is_separated_from_response() -> None:
    state = ModelOutputStreamState()

    first = state.add_chunk(ChatChunk(response_delta="<thi", reasoning_delta=""))
    second = state.add_chunk(ChatChunk(response_delta="nk>hidden</think>shown", reasoning_delta=""))

    assert first == {"response_delta": "", "reasoning_delta": ""}
    assert second == {"response_delta": "shown", "reasoning_delta": "hidden"}
    assert state.response == "shown"
    assert state.reasoning == "hidden"


def test_native_reasoning_delta_bypasses_tag_parser() -> None:
    state = ModelOutputStreamState()

    output = state.add_chunk(ChatChunk(response_delta="visible", reasoning_delta="native"))

    assert output == {"response_delta": "visible", "reasoning_delta": "native"}
    assert state.response == "visible"
    assert state.reasoning == "native"
