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

import pytest
from google.adk.events.event import Event
from google.genai import types
from google.adk.utils import _debug_output


def test_truncate():
  assert _debug_output._truncate("hello", 10) == "hello"
  assert _debug_output._truncate("hello world", 5) == "hello..."


def test_print_event_no_content(capsys):
  event = Event(author="user")
  _debug_output.print_event(event)
  captured = capsys.readouterr()
  assert captured.out == ""


def test_print_event_text(capsys):
  event = Event(
      author="user", content=types.Content(parts=[types.Part(text="hello")])
  )
  _debug_output.print_event(event)
  captured = capsys.readouterr()
  assert captured.out == "user > hello\n"


def test_print_event_multiple_text(capsys):
  event = Event(
      author="model",
      content=types.Content(
          parts=[types.Part(text="hello"), types.Part(text=" world")]
      ),
  )
  _debug_output.print_event(event)
  captured = capsys.readouterr()
  assert captured.out == "model > hello world\n"


def test_print_event_tool_call_verbose(capsys):
  func_call = types.FunctionCall(name="search", args={"q": "test"})
  event = Event(
      author="model",
      content=types.Content(parts=[types.Part(function_call=func_call)]),
  )

  _debug_output.print_event(event, verbose=True)
  captured = capsys.readouterr()
  assert "model > [Calling tool: search" in captured.out
  assert "test" in captured.out


def test_print_event_tool_call_not_verbose(capsys):
  func_call = types.FunctionCall(name="search", args={"q": "test"})
  event = Event(
      author="model",
      content=types.Content(parts=[types.Part(function_call=func_call)]),
  )

  _debug_output.print_event(event, verbose=False)
  captured = capsys.readouterr()
  assert captured.out == ""


def test_print_event_tool_response_verbose(capsys):
  func_resp = types.FunctionResponse(name="search", response={"result": "ok"})
  event = Event(
      author="tool",
      content=types.Content(parts=[types.Part(function_response=func_resp)]),
  )

  _debug_output.print_event(event, verbose=True)
  captured = capsys.readouterr()
  assert "tool > [Tool result:" in captured.out
  assert "ok" in captured.out


def test_print_event_executable_code_verbose(capsys):
  code = types.ExecutableCode(language="python", code="print('hi')")
  event = Event(
      author="model",
      content=types.Content(parts=[types.Part(executable_code=code)]),
  )

  _debug_output.print_event(event, verbose=True)
  captured = capsys.readouterr()
  assert "model > [Executing Language.PYTHON code...]" in captured.out


def test_print_event_code_execution_result_verbose(capsys):
  result = types.CodeExecutionResult(output="hi\n")
  event = Event(
      author="tool",
      content=types.Content(parts=[types.Part(code_execution_result=result)]),
  )

  _debug_output.print_event(event, verbose=True)
  captured = capsys.readouterr()
  assert "tool > [Code output: hi\n]" in captured.out


def test_print_event_inline_data_verbose(capsys):
  blob = types.Blob(mime_type="image/png", data=b"fake")
  event = Event(
      author="user", content=types.Content(parts=[types.Part(inline_data=blob)])
  )

  _debug_output.print_event(event, verbose=True)
  captured = capsys.readouterr()
  assert "user > [Inline data: image/png]" in captured.out


def test_print_event_file_data_verbose(capsys):
  file_data = types.FileData(
      file_uri="gs://bucket/file.txt", mime_type="text/plain"
  )
  event = Event(
      author="user",
      content=types.Content(parts=[types.Part(file_data=file_data)]),
  )

  _debug_output.print_event(event, verbose=True)
  captured = capsys.readouterr()
  assert "user > [File: gs://bucket/file.txt]" in captured.out


def test_print_event_mixed_parts(capsys):
  event = Event(
      author="model",
      content=types.Content(
          parts=[
              types.Part(text="Here is the code:"),
              types.Part(
                  executable_code=types.ExecutableCode(
                      language="python", code="print(1)"
                  )
              ),
              types.Part(text="\nDone."),
          ]
      ),
  )

  _debug_output.print_event(event, verbose=True)
  captured = capsys.readouterr()

  assert "model > Here is the code:" in captured.out
  assert "model > [Executing Language.PYTHON code...]" in captured.out
  assert "model > \nDone." in captured.out
