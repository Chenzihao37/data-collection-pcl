"""Build, solve and validate converted ACDC layout arguments through Forge."""

import argparse
import asyncio
import json
from pathlib import Path

from PhyAgentOS.forge.tool_client import ForgeToolClient


async def run(gateway, payload, timeout):
    async with ForgeToolClient(gateway) as client:
        stages = {}
        for name in ("build", "solve", "validate"):
            started = (await client.invoke_action(
                f"isaac.scene.{name}", payload, caller_id="pcl-acdc-import", timeout_ms=timeout * 1000
            ))["data"]
            invocation = started["invocation_id"]
            async with asyncio.timeout(timeout + 5):
                while True:
                    snapshot = (await client.invocation_result(invocation))["data"]
                    if snapshot.get("status") == "available":
                        break
                    await asyncio.sleep(.5)
            result = snapshot["result"]
            if result["status"] != "succeeded":
                raise RuntimeError(f"scene.{name} failed: {json.dumps(result, ensure_ascii=False)}")
            outputs = result["outputs"]
            if name == "solve" and outputs["placement"]["status"] != "pass":
                raise RuntimeError(f"scene.solve placement failed: {json.dumps(outputs['placement'])}")
            if name == "validate" and any(
                outputs["checks"][key] != "pass" for key in ("support", "dependencies")
            ):
                raise RuntimeError(f"scene.validate checks failed: {json.dumps(outputs['checks'])}")
            stages[name] = {"invocation_id": invocation, "outputs": outputs}
            payload = {"scene_id": outputs["scene_id"]}
        return {"scene_id": payload["scene_id"], "stages": stages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arguments", type=Path)
    parser.add_argument("--gateway", default="http://127.0.0.1:19473")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    result = asyncio.run(run(args.gateway, json.loads(args.arguments.read_text()), args.timeout))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
