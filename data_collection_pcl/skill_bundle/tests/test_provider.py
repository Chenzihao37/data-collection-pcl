"""Provider lifecycle tests using the real pinned Forge types, without Isaac."""

import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get("A42_BUILD_STATE", ROOT / "local")).resolve(strict=True)
build = json.loads((STATE / "build_receipt.json").read_text())
generated = Path(build["source"]).parent / "nodes/pcl_robot_provider/source"
sys.path[:0] = [str(generated), str(generated / "gateway/src")]
spec = importlib.util.spec_from_file_location("tested_pcl_robot_provider", ROOT / "provider.py")
provider = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provider)
from forge_tool.endpoint import (  # noqa: E402 - select the pinned installed protocol first
    ToolContext,
    ToolEndpointError,
    ToolExecutionKey,
    ToolRequest,
)


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    def context(self):
        return ToolContext(
            execution_key=ToolExecutionKey("invocation", "attempt"),
            tool_id="a42.cart.move_forward",
            implementation_id="a42",
            endpoint_id="a42.cart",
            operation="move_forward",
        )

    async def test_ambiguous_private_admission_is_unknown_and_never_reposted(self):
        calls = []

        async def request(*args):
            calls.append(args)
            raise httpx.ReadTimeout("response lost")

        api = SimpleNamespace(request=request, fault=None)
        proxy = provider.ActionProxy(api, "a42.cart.move_forward")
        context = self.context()
        result = await proxy.start(ToolRequest({"distance_m": 0.2}), context, None)
        self.assertEqual(result.details["admission_outcome"], "unknown")
        self.assertEqual((await proxy.status(context.execution_key)).phase, "unknown")
        result = await proxy.result(context.execution_key)
        self.assertEqual(result.result.status, "unknown")
        self.assertFalse(result.result.outputs["stopped"])
        with self.assertRaises(ToolEndpointError):
            await proxy.start(ToolRequest({"distance_m": 0.2}), context, None)
        self.assertEqual(len(calls), 1)

    async def test_lookup_before_admission_returns_not_found(self):
        proxy = provider.ActionProxy(SimpleNamespace(fault=None), "a42.cart.move_forward")
        result = await proxy.result(self.context().execution_key)
        self.assertEqual(result.status, "not_found")

    async def test_private_rejection_remains_rejection(self):
        async def request(*args):
            raise ToolEndpointError(provider.ToolError("A42_BUSY", "Robot resource occupied"))

        api = SimpleNamespace(request=request, fault=None)
        proxy = provider.ActionProxy(api, "a42.cart.move_forward")
        with self.assertRaises(ToolEndpointError):
            await proxy.start(ToolRequest({"distance_m": 0.2}), self.context(), None)
        self.assertIsNone(api.fault)

    async def test_cancel_acknowledgement_does_not_claim_terminal_stop(self):
        async def request(*args):
            return {"cancel_requested": True, "stopped": False}

        proxy = provider.ActionProxy(
            SimpleNamespace(request=request, fault=None), "a42.cart.move_forward"
        )
        key = self.context().execution_key
        proxy.executions[(key.invocation_id, key.attempt_id)] = "private-id"
        result = await proxy.cancel(key)
        self.assertEqual(result.status, "accepted")
        self.assertFalse(result.details["stopped"])

    async def test_cancelled_result_keeps_valid_forge_error_contract(self):
        result = provider.execution_result(
            {"result": {"status": "cancelled", "outputs": {"stopped": True}, "error": "cancelled"}}
        )
        self.assertIsNone(result.error)
        self.assertEqual(result.status, "cancelled")

    async def test_native_owner_marker_survives_environment_rebuild(self):
        import os
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            config = output / "config.json"
            import json

            config.write_text(
                json.dumps(
                    dict(
                        project="/p",
                        source_root="/s",
                        recording="/r",
                        isaacsim="/sdk",
                        python_env="/env",
                        output="/out",
                    )
                )
            )
            with patch.dict(
                os.environ,
                A42_ADAPTER_ROOT=str(ROOT.parent),
                A42_NATIVE_CONFIG=str(config),
                PAOS_RUNTIME_INSTANCE_ID="runtime-owned",
            ):
                _, environment = provider.native_command("cart", output, 19144)
            self.assertEqual(environment["PAOS_RUNTIME_INSTANCE_ID"], "runtime-owned")


if __name__ == "__main__":
    unittest.main()
