"""Loopback development adapter for Core's Query/Action HTTP contract.

This is not the official Forge Gateway nor an Endpoint Wire/Dora implementation.
It lets the unchanged Core client exercise the A42 provider before Dora packaging.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from .contracts import ENDPOINT, STATE, RequestError, arguments, tool_spec
from .runtime import ActionRuntime


def create_server(runtime: ActionRuntime, host: str, port: int) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Only loopback binding is supported")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def _body(self) -> dict:
            if self.headers.get("Transfer-Encoding"):
                raise RequestError("Chunked bodies are unsupported")
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise RequestError("Invalid Content-Length") from exc
            if not 0 < size <= 16384:
                raise RequestError("A JSON body of 1–16384 bytes is required")
            if self.headers.get_content_type() != "application/json":
                raise RequestError("Content-Type must be application/json")
            self.connection.settimeout(5)
            try:
                value = json.loads(self.rfile.read(size))
            except (ValueError, UnicodeError) as exc:
                raise RequestError("Invalid JSON") from exc
            if not isinstance(value, dict):
                raise RequestError("The JSON body must be an object")
            return value

        def _reply(self, status: int, data: dict | list, *, ok: bool = True) -> None:
            body = json.dumps({"ok": ok, "data" if ok else "error": data}, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _route(self, method: str) -> None:
            parts = [unquote(item) for item in urlsplit(self.path).path.strip("/").split("/")]
            if method == "GET":
                if parts == ["health"]:
                    self._reply(200, runtime.snapshot())
                    return
                if parts == ["tools"]:
                    self._reply(200, {"tools": [tool_spec(n) for n in sorted(runtime.tool_ids)]})
                    return
                if len(parts) == 2 and parts[0] == "tools":
                    if parts[1] not in runtime.tool_ids:
                        raise RequestError("Tool not enabled in this profile", "unknown_tool", 404)
                    self._reply(200, tool_spec(parts[1]))
                    return
                if len(parts) == 3 and parts[0] == "tools" and parts[2] == "context":
                    if parts[1] not in runtime.tool_ids:
                        raise RequestError("Tool not enabled in this profile", "unknown_tool", 404)
                    tool_spec(parts[1])
                    snapshot = runtime.snapshot()
                    self._reply(200, {"tool_id": parts[1], **snapshot})
                    return
                if len(parts) in (2, 3) and parts[0] == "invocations":
                    record = runtime.get(parts[1])
                    if len(parts) == 2:
                        self._reply(200, record)
                        return
                    if parts[2] == "result":
                        self._reply(
                            202 if record["result"] is None else 200,
                            {
                                "invocation_id": parts[1],
                                "phase": record["phase"],
                                "result": record["result"],
                            },
                        )
                        return
            elif method == "POST":
                if parts == ["tools", ENDPOINT, "get_state:invoke"]:
                    payload = self._body()
                    if set(payload) - {"arguments", "caller_id", "timeout_ms"}:
                        raise RequestError("Unexpected query envelope fields")
                    arguments(STATE, payload.get("arguments", {}))
                    self._reply(
                        200,
                        {
                            "endpoint_id": ENDPOINT,
                            "operation": "get_state",
                            "response": runtime.snapshot(),
                        },
                    )
                    return
                if len(parts) == 2 and parts[0] == "tools" and parts[1].endswith(":invoke"):
                    self._reply(202, runtime.admit(parts[1][:-7], self._body()))
                    return
                if len(parts) == 3 and parts[0] == "invocations" and parts[2] == "cancel":
                    self._reply(202, runtime.cancel(parts[1]))
                    return
            raise RequestError("Unknown route", "not_found", 404)

        def _handle(self, method: str) -> None:
            try:
                self._route(method)
            except RequestError as exc:
                self._reply(exc.status, {"code": exc.code, "message": str(exc)})
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return
            except Exception:
                self._reply(
                    500, {"code": "internal_error", "message": "Adapter failure; inspect log"}
                )
                raise

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server
