"""Dora bindings for the existing scene and robot processes in native-a42-fleet."""
import asyncio
import os
import sys
import time
import uuid

from dora import Node
from forge_tool.dora import DoraToolEndpointBinding, tool_envelope_to_message, tool_message_to_envelope
from forge_tool.endpoint import (
    EndpointStatus, ToolAccepted, ToolControlResponse, ToolEndpointDescriptor, ToolEndpointError, ToolError, ToolEvent,
    ToolExecutionStatus, ToolOperationDescriptor, ToolResult, ToolResultResponse,
)
from forge_tool.handler import ToolEndpointHandler
from forge_tool.wire import (
    TOOL_ENDPOINT_PROTOCOL, make_endpoint_status_envelope, make_registration_envelope,
    make_unregister_envelope,
)
from forge_msgs import ToolMessage

from . import assets, contracts


class Query:
    def __init__(self, operation):
        self.operation = operation

    async def query(self, request, context):
        try:
            if self.operation == "inspect_fleet":
                if request.arguments:
                    raise ValueError("inspect_fleet takes no arguments")
                outputs = await asyncio.to_thread(assets.inspect, assets.kit())
            else:
                from .runner import status
                outputs = status(**request.arguments)
            return ToolResult(status="succeeded", outputs=outputs)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return ToolResult(status="failed", error=ToolError("A42_INSPECTION_FAILED", str(exc)))


class Submit:
    """An action acknowledges durable submission only. The job owns physics."""
    def __init__(self):
        self.rows = {}

    async def start(self, request, context, events):
        from .runner import submit
        try:
            row = submit(**request.arguments)
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            raise ToolEndpointError(ToolError("A42_SUBMISSION_REJECTED", str(exc))) from exc
        self.rows[context.execution_key] = row
        await events.emit(ToolEvent(type="executor_completed", data={"run_id": row["run_id"]}))
        return ToolAccepted(details={"run_id": row["run_id"]})

    async def cancel(self, key, reason=None):
        # The only action is atomic admission. It has no cancellable motion.
        return ToolControlResponse(command="cancel", status="terminal")

    async def status(self, key):
        return ToolExecutionStatus(phase="completed" if key in self.rows else "unknown")

    async def result(self, key):
        if key not in self.rows:
            return ToolResultResponse(status="not_found")
        return ToolResultResponse(status="available", result=ToolResult(status="succeeded", outputs=self.rows[key]))


async def run(role):
    os.umask(0o077)
    endpoint = {"scene": "isaac.scene", "robot": "a42.team"}[role]
    specs = [s for s in contracts.specs() if s["endpoint_id"] == endpoint]
    descriptor = ToolEndpointDescriptor(
        protocol_version=TOOL_ENDPOINT_PROTOCOL, endpoint_id=endpoint,
        operations=tuple(ToolOperationDescriptor(
            name=s["operation"], semantics=s["semantics"], status_supported=s["semantics"] == "action"
        ) for s in specs))
    instance = uuid.uuid4().hex
    handler = ToolEndpointHandler(descriptor, endpoint_instance_id=instance, operations={
        s["operation"]: Submit() if s["semantics"] == "action" else Query(s["operation"]) for s in specs
    })
    node = Node()

    async def publish(batch):
        node.send_output("to_gateway", batch)

    binding = DoraToolEndpointBinding(handler, event_sink=publish)
    last = 0
    tasks = set()

    async def handle(value):
        for batch in await binding.dispatch_input(value):
            await publish(batch)

    try:
        while True:
            for item in tuple(tasks):
                if item.done():
                    tasks.remove(item)
                    item.result()
            if time.monotonic() - last >= 2:
                registration = make_registration_envelope(
                    descriptor, endpoint_instance_id=instance, request_id=uuid.uuid4().hex)
                health = make_endpoint_status_envelope(
                    EndpointStatus(endpoint_id=endpoint, state="ready", active_invocations=len(tasks),
                                   details={"profile": contracts.PROFILE}), endpoint_instance_id=instance)
                for message in (registration, health):
                    await publish(tool_envelope_to_message(message).to_arrow())
                last = time.monotonic()
            event = await asyncio.to_thread(node.next)
            if event is None or event["type"] == "STOP":
                break
            if event["type"] != "INPUT" or event["id"] != "from_gateway":
                continue
            envelope = tool_message_to_envelope(ToolMessage.from_arrow(event["value"]))
            if envelope.message_type == "endpoint.registry.response":
                if envelope.payload["status"] != "accepted":
                    raise RuntimeError("Fleet endpoint rejected")
            else:
                # Keep the lease alive during a multi-GB scene check.
                tasks.add(asyncio.create_task(handle(event["value"])))
    finally:
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        msg = make_unregister_envelope(endpoint_id=endpoint, endpoint_instance_id=instance,
                                       request_id=uuid.uuid4().hex)
        await publish(tool_envelope_to_message(msg).to_arrow())


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1]))
