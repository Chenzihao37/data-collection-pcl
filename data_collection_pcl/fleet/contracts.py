"""Keep the build-time gateway and both Dora endpoints on one tool contract."""

PROFILE = "native-a42-fleet"
SKILL = "pcl-sim-scene-manipulation"
SCENE = "isaac.scene.inspect_fleet"
SUBMIT = "a42.fleet.submit"
STATE = "a42.get_state"
RUN_ID = {"type": "string", "pattern": "^fleet_[0-9a-f]{16}$"}


def specs():
    def spec(tool, operation, endpoint, description, props, required=(), *, action=False):
        return dict(tool_id=tool, operation=operation, endpoint_id=endpoint, description=description,
                    implementation_id="pcl-fleet-008", semantics="action" if action else "query",
                    input_schema=dict(type="object", properties=props, additionalProperties=False,
                                      required=list(required)),
                    output_schema=dict(type="object", additionalProperties=True), readiness=[])

    return [
        spec(SCENE, "inspect_fleet", "isaac.scene",
             "Verify the 008 scene inventory and reference geometry. Returns scene_id. No physics.", {}),
        spec(STATE, "get_state", "a42.team",
             "Read a specific 008 job, or the latest job. Only passed validates a native run.",
             {"run_id": RUN_ID}),
        spec(SUBMIT, "submit_fleet", "a42.team",
             "Submit one 008 job. check probes the deployment, run starts live PhyAgentOS and Isaac. "
             "Use a fresh run_id per job. Submission is not completion. Poll a42.get_state.",
             {"run_id": RUN_ID, "mode": {"type": "string", "enum": ["check", "run"]},
              "scene_id": {"type": "string", "pattern": "^[0-9a-f]{64}$"}},
             ("run_id", "mode", "scene_id"), action=True),
    ]
