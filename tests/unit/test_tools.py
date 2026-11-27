from __future__ import annotations

import pytest

from agentguard.errors import ToolExecutionError, ToolNotFound, ToolValidationError
from agentguard.tools.builtin import register_builtin_tools, safe_eval
from agentguard.tools.registry import Tool, ToolRegistry, ToolSpec
from agentguard.tools.sandbox import DockerSandbox


def make_registry(tmp_path):
    registry = ToolRegistry()
    outbox = register_builtin_tools(registry, tmp_path)
    return registry, outbox


class TestRegistry:
    def test_unknown_tool(self):
        with pytest.raises(ToolNotFound):
            ToolRegistry().get("nope")

    def test_duplicate_registration_rejected(self, tmp_path):
        registry, _ = make_registry(tmp_path)
        with pytest.raises(ValueError, match="already registered"):
            registry.register(registry.get("calculator"))

    def test_invalid_schema_rejected_at_registration(self):
        spec = ToolSpec(name="bad", description="x", input_schema={"type": "not-a-type"})
        with pytest.raises(ValueError, match="invalid JSON schema"):
            Tool(spec, lambda: None)

    def test_decorator_registers_tool(self):
        registry = ToolRegistry()

        @registry.tool(name="echo", description="Echo",
                       input_schema={"type": "object", "properties": {"text": {"type": "string"}},
                                     "required": ["text"]})
        def echo(text: str) -> str:
            return text

        assert registry.has("echo")

    def test_input_validation_messages(self, tmp_path):
        registry, _ = make_registry(tmp_path)
        calculator = registry.get("calculator")
        calculator.validate_input({"expression": "1+1"})
        with pytest.raises(ToolValidationError, match="expression"):
            calculator.validate_input({})
        with pytest.raises(ToolValidationError, match="must be a JSON object"):
            calculator.validate_input("1+1")
        with pytest.raises(ToolValidationError):
            calculator.validate_input({"expression": "1", "extra": True})

    def test_output_validation(self, tmp_path):
        registry, _ = make_registry(tmp_path)
        registry.get("calculator").validate_output("42")
        with pytest.raises(ToolValidationError, match="invalid output"):
            registry.get("calculator").validate_output(42)

    def test_specs_only_lists_allowed_tools(self, tmp_path):
        registry, _ = make_registry(tmp_path)
        names = [s["name"] for s in registry.specs(["calculator", "ghost"])]
        assert names == ["calculator"]
        assert len(registry.specs(["*"])) == len(registry.names())


class TestCalculator:
    @pytest.mark.parametrize("expr,expected", [
        ("12 * 7 + 3", 87), ("(45 + 15) / 4", 15.0), ("2 ** 10", 1024), ("-5 + 2", -3), ("7 // 2", 3),
    ])
    def test_valid(self, expr, expected):
        assert safe_eval(expr) == expected

    @pytest.mark.parametrize("expr", [
        "__import__('os').system('echo hi')", "open('/etc/passwd')", "a + 1", "[1,2]", "1; 2",
        "2 ** 1000", "x" * 300,
    ])
    def test_rejects_anything_but_arithmetic(self, expr):
        with pytest.raises(ToolExecutionError):
            safe_eval(expr)

    def test_division_by_zero(self):
        with pytest.raises(ToolExecutionError, match="Division by zero"):
            safe_eval("1/0")


class TestFileTools:
    async def test_write_then_read(self, tmp_path):
        registry, _ = make_registry(tmp_path)
        await registry.get("write_file").run({"path": "a/b.txt", "content": "hi"})
        assert await registry.get("read_file").run({"path": "a/b.txt"}) == "hi"

    @pytest.mark.parametrize("path", ["../outside.txt", "/etc/passwd", "a/../../x"])
    async def test_path_traversal_blocked(self, tmp_path, path):
        registry, _ = make_registry(tmp_path)
        with pytest.raises(ToolExecutionError, match="escapes"):
            await registry.get("read_file").run({"path": path})

    async def test_missing_file(self, tmp_path):
        registry, _ = make_registry(tmp_path)
        with pytest.raises(ToolExecutionError, match="not found"):
            await registry.get("read_file").run({"path": "nope.txt"})

    def test_sensitive_tools_require_approval(self, tmp_path):
        registry, _ = make_registry(tmp_path)
        assert registry.get("write_file").spec.requires_approval
        assert registry.get("send_email").spec.requires_approval
        assert not registry.get("calculator").spec.requires_approval

    def test_email_address_validated(self, tmp_path):
        registry, _ = make_registry(tmp_path)
        with pytest.raises(ToolValidationError):
            registry.get("send_email").validate_input({"to": "not-an-email", "subject": "s", "body": "b"})


class TestSandbox:
    def test_command_is_locked_down(self):
        command = DockerSandbox().build_command("c1")
        joined = " ".join(command)
        for flag in ("--network none", "--read-only", "--cap-drop ALL", "no-new-privileges", "--rm"):
            assert flag in joined
        assert command[-3:] == ["python", "-I", "-"]

    async def test_runs_code_via_runner(self):
        calls = []

        async def runner(cmd, stdin, timeout):
            calls.append((cmd, stdin))
            return 0, "42\n", "", False

        result = await DockerSandbox(runner=runner).run_python("print(42)")
        assert result.stdout == "42\n" and calls[0][1] == b"print(42)"

    async def test_timeout_removes_container(self):
        calls = []

        async def runner(cmd, stdin, timeout):
            calls.append(cmd)
            return -1, "", "", cmd[1] == "run"  # only the first call times out

        with pytest.raises(ToolExecutionError, match="time limit"):
            await DockerSandbox(runner=runner).run_python("while True: pass", timeout_s=1)
        assert calls[1][:3] == ["docker", "rm", "-f"]

    async def test_docker_failure_reported(self):
        async def runner(cmd, stdin, timeout):
            return 125, "", "Cannot connect to the Docker daemon", False

        with pytest.raises(ToolExecutionError, match="failed to start"):
            await DockerSandbox(runner=runner).run_python("print(1)")

    async def test_run_python_tool_reports_code_errors(self, tmp_path):
        async def runner(cmd, stdin, timeout):
            return 1, "", "NameError: x", False

        registry = ToolRegistry()
        register_builtin_tools(registry, tmp_path, DockerSandbox(runner=runner))
        with pytest.raises(ToolExecutionError, match="NameError"):
            await registry.get("run_python").run({"code": "x"})
