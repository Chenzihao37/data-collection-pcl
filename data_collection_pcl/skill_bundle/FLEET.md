## A42-008 central corridor fleet

Use profile `native-a42-fleet` for 中央通道巡检、清障与来料上台 (008).
This profile has a fixed certified factory, not a free-form scene plan.

1. Call `isaac.scene.inspect_fleet` with no arguments. Stop if the deployment fails validation.
2. Call `a42.fleet.submit` with the exact returned `scene_id`, a fresh `run_id` of
   `fleet_` plus 16 lowercase hex digits and `mode` equal to `check` for preflight
   or `run` when the user requested a live run. Repeat the same ID after a lost
   response. Do not start a second job to poll the first one.
3. Poll `a42.get_state` with the same `run_id`. Submission success only means queued.
   `checked` validates dependencies and local IPC. Report physical success only on
   `passed` with `physics_validated=true`. A live run can take several hours.
   Leave the job running if the conversation ends. Report its ID and status.
4. Live mode uses PhyAgentOS decisions and fresh RGB observations. The five robots
   share the corridor through the validated router. The target is 12 actions ending
   with the tray on the work surface. Tray transfer uses assisted constraints.
   Do not claim unaided grasping, full assembly, policy training or a rendered MP4.
