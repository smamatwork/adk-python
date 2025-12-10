# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from google.adk.utils import streaming_utils
from google.genai import types


@pytest.fixture
def enable_progressive_sse():
  with patch.dict(os.environ, {"ADK_ENABLE_PROGRESSIVE_SSE_STREAMING": "true"}):
    yield


@pytest.mark.asyncio
async def test_progressive_text_accumulation(enable_progressive_sse):
  aggregator = streaming_utils.StreamingResponseAggregator()

  response1 = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(parts=[types.Part(text="Hello")])
          )
      ]
  )
  response2 = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(parts=[types.Part(text=" World")])
          )
      ]
  )

  responses = []
  async for r in aggregator.process_response(response1):
    responses.append(r)
  async for r in aggregator.process_response(response2):
    responses.append(r)

  assert len(responses) == 2
  assert responses[0].partial
  assert responses[1].partial

  closed_response = aggregator.close()
  assert closed_response is not None
  assert len(closed_response.content.parts) == 1
  assert closed_response.content.parts[0].text == "Hello World"


@pytest.mark.asyncio
async def test_progressive_thought_accumulation(enable_progressive_sse):
  aggregator = streaming_utils.StreamingResponseAggregator()

  response1 = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(
                  parts=[types.Part(text="Thinking", thought=True)]
              )
          )
      ]
  )
  response2 = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(parts=[types.Part(text="...", thought=True)])
          )
      ]
  )
  response3 = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(parts=[types.Part(text="Done")])
          )
      ]
  )

  async for _ in aggregator.process_response(response1):
    pass
  async for _ in aggregator.process_response(response2):
    pass
  async for _ in aggregator.process_response(response3):
    pass

  closed_response = aggregator.close()
  assert closed_response is not None
  assert len(closed_response.content.parts) == 2
  assert closed_response.content.parts[0].text == "Thinking..."
  assert closed_response.content.parts[0].thought
  assert closed_response.content.parts[1].text == "Done"
  assert not closed_response.content.parts[1].thought


@pytest.mark.asyncio
async def test_progressive_streaming_function_call(enable_progressive_sse):
  aggregator = streaming_utils.StreamingResponseAggregator()

  # Chunk 1: Function call start
  fc1 = types.FunctionCall(
      name="weather",
      partial_args=[
          types.PartialArg(string_value="San ", json_path="$.location")
      ],
  )
  # Set will_continue manually as it might not be in the constructor signature for some versions
  fc1.will_continue = True

  response1 = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(parts=[types.Part(function_call=fc1)])
          )
      ]
  )

  # Chunk 2: Function call end
  fc2 = types.FunctionCall(
      partial_args=[
          types.PartialArg(string_value="Francisco", json_path="$.location")
      ]
  )
  fc2.will_continue = False

  response2 = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(parts=[types.Part(function_call=fc2)])
          )
      ]
  )

  async for _ in aggregator.process_response(response1):
    pass
  async for _ in aggregator.process_response(response2):
    pass

  closed_response = aggregator.close()
  assert closed_response is not None
  assert len(closed_response.content.parts) == 1
  fc_part = closed_response.content.parts[0]
  assert fc_part.function_call is not None
  assert fc_part.function_call.name == "weather"
  assert fc_part.function_call.args["location"] == "San Francisco"
