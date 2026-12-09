from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mistralai_vibe_local_harness.protocol import (
    RustRuntimeBuiltinToolCall,
    RustRuntimeBuiltinToolCallAction,
    RustRuntimeBuiltinToolName,
)
from mistralai_vibe_local_harness.vibe import (
    FileToolHostUnavailable,
    LocalRuntimeAdapterConfig,
    SessionWorkspace,
)
from vibe.app_server._runtime import _SessionFileToolHost
from vibe.app_server.client_tools import ClientFileToolsUnavailable


class FakeClientFileTools:
    def __init__(
        self, content: str | None = "client content", *, error: Exception | None = None
    ) -> None:
        self.content = content
        self.error = error
        self.calls: list[tuple[str, Any]] = []

    async def read_text_file(self, session_id: str, path: str) -> str | None:
        self.calls.append(("read", (session_id, path)))
        if self.error is not None:
            raise self.error
        return self.content

    async def write_text_file(self, session_id: str, path: str, content: str) -> None:
        self.calls.append(("write", (session_id, path, content)))
        if self.error is not None:
            raise self.error


class FakeFileToolHost:
    def __init__(
        self,
        content: str | None = None,
        *,
        read_error: Exception | None = None,
        write_error: Exception | None = None,
    ) -> None:
        self.content = content
        self.read_error = read_error
        self.write_error = write_error
        self.reads: list[str] = []
        self.writes: list[tuple[str, str]] = []
        self.bound: list[str] = []

    def bind_session(self, session_id: str) -> None:
        self.bound.append(session_id)

    async def read_text_file(self, path: str) -> str | None:
        self.reads.append(path)
        if self.read_error is not None:
            raise self.read_error
        return self.content

    async def write_text_file(self, path: str, content: str) -> None:
        self.writes.append((path, content))
        if self.write_error is not None:
            raise self.write_error


def _action(
    name: RustRuntimeBuiltinToolName, arguments: dict[str, Any]
) -> RustRuntimeBuiltinToolCallAction:
    return RustRuntimeBuiltinToolCallAction(
        action_id="action-1",
        turn_id="turn-1",
        call_id="call-1",
        call=RustRuntimeBuiltinToolCall(name=name, arguments=arguments),
    )


@pytest.mark.asyncio
async def test_session_file_tools_forward_the_session_id_and_paths(
    tmp_path: Path,
) -> None:
    tools = FakeClientFileTools()
    target = tmp_path / "app.py"
    target.write_text("current", encoding="utf-8")
    host = _SessionFileToolHost(tools, (tmp_path,))
    host.bind_session("app-session")

    assert await host.read_text_file(str(target)) == "client content"
    await host.write_text_file(str(target), "updated")

    assert tools.calls == [
        ("read", ("app-session", str(target))),
        ("write", ("app-session", str(target), "updated")),
    ]


@pytest.mark.asyncio
async def test_session_file_tools_stay_on_disk_until_their_session_is_bound(
    tmp_path: Path,
) -> None:
    tools = FakeClientFileTools()
    target = tmp_path / "app.py"
    target.write_text("current", encoding="utf-8")
    host = _SessionFileToolHost(tools, (tmp_path,))

    with pytest.raises(FileToolHostUnavailable):
        await host.read_text_file(str(target))
    with pytest.raises(FileToolHostUnavailable):
        await host.write_text_file(str(target), "x")

    assert tools.calls == []


@pytest.mark.asyncio
async def test_session_file_tools_leave_paths_outside_the_workspace_to_disk(
    tmp_path: Path,
) -> None:
    tools = FakeClientFileTools()
    host = _SessionFileToolHost(tools, (tmp_path,))
    outside = tmp_path.parent / "outside.py"

    with pytest.raises(FileToolHostUnavailable):
        await host.read_text_file(str(outside))
    with pytest.raises(FileToolHostUnavailable):
        await host.write_text_file(str(outside), "x")

    assert tools.calls == []


@pytest.mark.asyncio
async def test_session_file_tools_read_a_missing_file_as_absent(tmp_path: Path) -> None:
    tools = FakeClientFileTools()
    host = _SessionFileToolHost(tools, (tmp_path,))

    assert await host.read_text_file(str(tmp_path / "missing.py")) is None
    assert tools.calls == []


@pytest.mark.asyncio
async def test_session_file_tools_make_parent_directories(tmp_path: Path) -> None:
    tools = FakeClientFileTools()
    host = _SessionFileToolHost(tools, (tmp_path,))
    host.bind_session("app-session")
    target = tmp_path / "sub" / "app.py"

    await host.write_text_file(str(target), "x")

    assert target.parent.is_dir()
    assert tools.calls == [("write", ("app-session", str(target), "x"))]


@pytest.mark.asyncio
async def test_session_file_tools_report_an_unavailable_client(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("current", encoding="utf-8")
    host = _SessionFileToolHost(
        FakeClientFileTools(error=ClientFileToolsUnavailable("no files")), (tmp_path,)
    )
    host.bind_session("app-session")

    with pytest.raises(FileToolHostUnavailable):
        await host.read_text_file(str(target))
    with pytest.raises(FileToolHostUnavailable):
        await host.write_text_file(str(target), "x")


@pytest.mark.asyncio
async def test_session_file_tools_fail_a_client_write_instead_of_retrying_it(
    tmp_path: Path,
) -> None:
    target = tmp_path / "app.py"
    target.write_text("current", encoding="utf-8")
    host = _SessionFileToolHost(
        FakeClientFileTools(error=RuntimeError("boom")), (tmp_path,)
    )
    host.bind_session("app-session")

    with pytest.raises(ValueError, match="through the editor"):
        await host.write_text_file(str(target), "x")


@pytest.mark.asyncio
async def test_an_edit_reads_and_writes_through_the_file_tool_host(
    tmp_path: Path,
) -> None:
    _file_tools = pytest.importorskip("mistralai_vibe_local_harness.vibe._file_tools")
    target = tmp_path / "app.py"
    host = FakeFileToolHost("value = 1\n")
    config = LocalRuntimeAdapterConfig(
        workspace=SessionWorkspace(cwd=tmp_path), file_tool_host=host
    )

    event = await _file_tools.execute_file_tool(
        _action(
            "file_system.edit",
            {
                "file_path": str(target),
                "old_string": "1",
                "new_string": "2",
                "replace_all": False,
            },
        ),
        config,
    )

    assert event.type == "tool_succeeded"
    assert host.reads == [str(target)]
    assert host.writes == [(str(target), "value = 2\n")]
    assert not target.exists()
    assert event.result.structured_content == {
        "file": str(target),
        "lines_changed": 1,
        "warnings": [],
    }


@pytest.mark.asyncio
async def test_a_write_reads_and_writes_through_the_file_tool_host(
    tmp_path: Path,
) -> None:
    _file_tools = pytest.importorskip("mistralai_vibe_local_harness.vibe._file_tools")
    target = tmp_path / "app.py"
    host = FakeFileToolHost(None)
    config = LocalRuntimeAdapterConfig(
        workspace=SessionWorkspace(cwd=tmp_path), file_tool_host=host
    )

    event = await _file_tools.execute_file_tool(
        _action(
            "file_system.write_file", {"path": str(target), "content": "one\ntwo\n"}
        ),
        config,
    )

    assert event.type == "tool_succeeded"
    assert host.reads == [str(target)]
    assert len(host.writes) == 1
    assert host.writes[0][0] == str(target)
    assert host.writes[0][1].replace("\r\n", "\n") == "one\ntwo\n"
    assert not target.exists()


@pytest.mark.asyncio
async def test_a_host_that_cannot_serve_the_file_falls_back_to_disk(
    tmp_path: Path,
) -> None:
    _file_tools = pytest.importorskip("mistralai_vibe_local_harness.vibe._file_tools")
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    host = FakeFileToolHost(
        read_error=FileToolHostUnavailable("not this client's file")
    )
    config = LocalRuntimeAdapterConfig(
        workspace=SessionWorkspace(cwd=tmp_path), file_tool_host=host
    )

    event = await _file_tools.execute_file_tool(
        _action(
            "file_system.edit",
            {
                "file_path": str(target),
                "old_string": "1",
                "new_string": "2",
                "replace_all": False,
            },
        ),
        config,
    )

    assert event.type == "tool_succeeded"
    assert host.writes == []
    assert target.read_text(encoding="utf-8") == "value = 2\n"


@pytest.mark.asyncio
async def test_a_failed_host_write_is_a_tool_failure_not_a_second_write(
    tmp_path: Path,
) -> None:
    _file_tools = pytest.importorskip("mistralai_vibe_local_harness.vibe._file_tools")
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    host = FakeFileToolHost(
        "value = 1\n", write_error=RuntimeError("editor disconnected")
    )
    config = LocalRuntimeAdapterConfig(
        workspace=SessionWorkspace(cwd=tmp_path), file_tool_host=host
    )

    event = await _file_tools.execute_file_tool(
        _action(
            "file_system.edit",
            {
                "file_path": str(target),
                "old_string": "1",
                "new_string": "2",
                "replace_all": False,
            },
        ),
        config,
    )

    assert event.type == "tool_failed"
    assert target.read_text(encoding="utf-8") == "value = 1\n"


@pytest.mark.asyncio
async def test_opening_a_session_binds_the_file_tool_host_to_it(tmp_path: Path) -> None:
    from mistralai_vibe_local_harness.session_protocol import SessionStartParams
    from mistralai_vibe_local_harness.vibe import UnifiedHarnessSessionBackendHost
    from mistralai_vibe_local_harness.vibe._host import _core_config

    host = UnifiedHarnessSessionBackendHost(tmp_path / "sessions")
    files = FakeFileToolHost(None)
    host.configure_runtime(
        _core_config("runtime-template"),
        LocalRuntimeAdapterConfig.at(cwd=tmp_path, file_tool_host=files),
    )

    session = await host.start(SessionStartParams(history_limit=1))

    assert files.bound == [session.session_id]


@pytest.mark.asyncio
async def test_a_config_applied_later_binds_its_own_file_tool_host(
    tmp_path: Path,
) -> None:
    from mistralai_vibe_local_harness.session_protocol import SessionStartParams
    from mistralai_vibe_local_harness.vibe import UnifiedHarnessSessionBackendHost
    from mistralai_vibe_local_harness.vibe._host import _core_config

    host = UnifiedHarnessSessionBackendHost(tmp_path / "sessions")
    host.configure_runtime(
        _core_config("runtime-template"),
        LocalRuntimeAdapterConfig.at(
            cwd=tmp_path, file_tool_host=FakeFileToolHost(None)
        ),
    )
    session = await host.start(SessionStartParams(history_limit=1))

    # The app server rebuilds the config as the session opens; the rebuilt one
    # carries a fresh host, which must still name this session.
    rebuilt = FakeFileToolHost(None)
    session.apply_adapter_config(
        LocalRuntimeAdapterConfig.at(cwd=tmp_path, file_tool_host=rebuilt)
    )

    assert rebuilt.bound == [session.session_id]
