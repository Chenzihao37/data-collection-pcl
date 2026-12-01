---
name: data-collection-pcl
description: Generate Isaac Sim workcells and multi-room scenes from text and reference photos, run Franka, R1Pro and Quanta manipulation through Forge, export measured Quanta demos, and collect Franka demonstrations for BC and PPO with held-out evaluation. Use for 照片重建、工厂、家居、多房间、跨房间搬运、量子一号、R1Pro、Franka、按按钮、开关抽屉、堆叠、插销、推软绳、拧螺丝、采集示教、模仿学习 or 强化学习.
---

# Data Collection-PCL

Use `native-team-scene` for scene composition and shared manipulation plans
with one, two, or three robots. Activate the skill as primary and query
`a42.sim.list_tasks` for operations supported on the active runtime. When a
request only asks for a scene, build, solve, validate and render without starting
motion. `scene-review` also works for standalone static previews. Use
`franka-learning` for Franka data collection and training. The dedicated
`native-*-scene` profiles provide model-specific workflows and exporters.
Use the robot's `native-*` profile for standalone joint or locomotion actions.
The `demo-*` profiles are for checking tool calls with kinematic placeholders.

## Real2Sim geometry and assets

Use `real2sim-scene` and discover the active Forge tools. Pass the staged photo
basenames to `isaac.geometry.single_view` or `isaac.geometry.multi_view`
according to the number of overlapping views. Read their file receipts for
camera axes, poses, predicted scale and ground-truth limitations. Pass a
point-cloud artifact to `isaac.geometry.process` to transform it and fit
planes in known Z-up regions.

For an object in a cluttered photo, call `isaac.photo.match` with an English
object label and pass that item's `mask_artifact_id` and the same photo to
`isaac.asset.image_to_3d`. An isolated object photo can go directly to the
generator. If the active tools list `isaac.asset.texture`, it accepts the
shape OBJ and the object photo as a separate invocation. Use
`isaac.asset.procedural` for exact analytic dimensions and colors.

When adding either asset type to a scene, pass the mesh ID to
`isaac.asset.convert` with its source up axis. Use an explicit
`target_height_m` when the request specifies the generated asset's size.
Use Z-up for the procedural mesh and Y-up for Hunyuan shape GLB. Set collision
and, when requested, dynamic mass. Register the returned USD artifact with
`isaac.asset.register`. Use the returned asset ID in `isaac.scene.build` or
`isaac.scene.edit`. Inspect an existing scene and carry over its layout before
adding a new entity. Use `isaac.asset.search` and `isaac.photo.match` to select
library assets for the same scene. The asset origin is at its bottom centre.
Solve supports, validate dependencies and render the resulting revision when
the task asks for a scene.

## Deformable rope and screw workcells

Use `native-team-scene` and `a42.sim.run_scene_plan` for these actions in a
generated scene. All three robot models support `push_rope` (scene entity IDs
`object_id` and `target_id`) and `fasten_screw` (scene entity ID `fixture_id`).
Discover the actions via `a42.sim.list_tasks`. Use `depends_on` as for
`pick_place`. The same robot instance operates the fixture in the shared world.

1. Search the registry for `pcl_deformable_rope`, `pcl_rope_goal`,
   `pcl_helical_fastener` and a matching `pcl_<model>_rope_bench` or
   `pcl_<model>_screw_bench`. Use the robot model names `franka`, `quanta`
   and `r1pro`. The bench can be anywhere in the generated room with a clear
   approach from the negative X side. Use yaw zero and unchanged dimensions
   for the task props. Use the bench as their `support_id`.
2. Put the rope on the bench centerline, 5 cm in from its negative X edge
   (3 cm for R1Pro). Put the target center 12.5 cm ahead of the rope along +X.
   For fastening, put the stand center 17.5 cm in from the same edge (15.5 cm
   for R1Pro). The head extends 12.5 cm from the stand toward negative X.
3. Solve and inspect the actual scene. At yaw zero, for the fixed Franka put
   its base about 0.33 m behind the rope or 0.315 m behind the screw **head**,
   at the same Y. For the mobile robots leave space for approach and
   turning. Give explicit navigation waypoints to go around obstacles
   before the contact step. The contact step handles the final approach and
   docking at the measured prop. Validate the final scene before executing.

Read each step's measured `passed` flag. The rope has volume deformable physics.
The jaws push the measured centerline and may push further along its two ends.
Report nodes in the target, displacement and settling drift. For the screw the
jaws grip the hex head once and rotate through one continuous arc. The passive
helical constraint models thread pitch. Report rotation, seating depth and
bilateral contact during the turn. Return the physical trace path when requested.

`contact-workcell` and `a42.contact.run_workcell` are also available for
standalone calibrated experiments. Their trace and summary artifact IDs can be
read with `isaac.artifact.read`.

## Reference photo scenes

For a raw photo upload in a configured PAOS workspace, use this workflow in
one Agent session. The operator puts images in the workspace's `uploads/`.

1. Read each supplied picture with the Agent's `image` tool in vision mode.
   Use room views to establish one coordinate frame. Use a separate desk
   close-up to identify the objects and their relative positions on that desk.
2. Discover `isaac.photo.match`. Start an action for the most informative room
   view and, if supplied, the desk view. Pass the uploaded basename plus
   distinct English labels with a `floor` or `surface` support. Use the other
   views to resolve occlusion. Run another match for objects visible only in
   a different view when those objects matter to the request. Keep distinct
   real-world instances separate from repeated sightings of the same object.
3. Read the action outputs. Prefer usable matches with an appropriate shape,
   size, color and support. Search the approved PCL catalog for gaps and
   calibrated fixtures. A detected label without a candidate is a gap to
   report. For a task, choose a calibrated manipuland unless the tools
   explicitly approve the photo-matched object for manipulation.
4. Build a new layout, solve its supports, and validate and inspect the solved
   revision. Verify the intended relative placement of the furniture and
   tabletop props. For a render, use `isaac.scene.render` and give its
   `preview_path`. The renderer loads placed BEHAVIOR candidates inside
   OmniGibson. Render again from an adjusted authored camera if key areas
   are obscured.
5. If the user requests physical execution, use the supported scene-plan
   tool on the validated scene. Await its termination and report the
   measured result and any returned `report_path` and `preview_paths`.
   Separate a solved layout from a passed physical manipulation.

Match reports and preview images are delivered beneath `results/` for local
review. Read the actual input images and build each new request from them.
Use the dimensions and context in the current task, with metric values
reported as estimates when reference measurements are unavailable.

The local runner can stage a primary photo and supplementary views of the same
area. ACDC runs on the primary photo. In semantic mode, inspect the staged
photos with the vision tool and use their cues to complete the inventory and
spatial relationships. Identify the same instance across views using landmarks
and neighboring objects. Keep one scene ID per physical object and retain the
user's references to objects such as the middle of three tables. Use the
supplementary views for coverage, orientation and relationships. Treat a
dimension as estimated unless the user supplies a measurement or a scale
reference. Report which objects were inferred and which were approximated.

Use the stated relationship between the cameras before laying out the room.
For views from opposite ends, use one world axis between those ends. In that
frame the same long wall can appear on the left in one photo and on the right
in the other. Identify a shared landmark, record which end and wall hold each
named anchor, and verify those relationships with `isaac.scene.inspect` after
solving. If the view relation is unspecified, infer it from shared landmarks
and disclose uncertainty. Room dimensions and camera poses inferred this way
are approximate.

Use `isaac.asset.search` for each furniture role. Start with the larger
approved catalog (`source: semantic`) for interchangeable furniture when
configured. Look in the approved registry for calibrated fixtures, exact
reference anchors, and gaps. Check the returned dimensions and front axis
before placement. Use the axis and planned yaw to confirm that seating faces
its tables and wall-mounted features face into the room.
When the local runner stages a dual-catalog match report, inspect the actual
pixel masks and both sources' candidates. Use a returned registered asset ID
for scene construction, and check its geometry and support. ACDC snapshots
without mapped geometry are appearance references. Pixel bounds describe the
photo, so use a tabletop scale reference for metre positions.
In an OmniGibson deployment an ACDC candidate may have a `behavior_forge_id`.
Use that ID for qualified BEHAVIOR matches, and use the regular Forge IDs for
PCL matches. Compare shape, color and function before choosing among candidates.
Forge solves placement using the BEHAVIOR model's measured dimensions. The
shared execution tool loads the original model in the same physics stage as
the PCL assets and robot and returns live scene preview filenames. Use those
previews to review appearance.
For a separate desk close-up and room views, first resolve the room and its
receiving table from the room views. Then map the desk objects' relative
positions onto the receiving surface. Add the robot, calibrated pickup piece
and destination last. Confirm that the task fixtures and reachable approach
stay clear of the photo-matched props before running the task.
Filter interchangeable props by `canonical_class`, `support_mode`, dimensions
and `required_tags` such as color, material or furnishing role. Choose a fresh
`variant_seed` for a new randomization trial, reuse the user's seed when
given, and use `exclude_asset_ids` to avoid a specified previous model. The
seed varies equally relevant candidates. Keep the named anchors and their
support relations. If a compatible model is unavailable, describe the gap or
the approved substitute used. Record the chosen asset IDs and seed, then
solve and validate each variant. `asset_scale` can resize a decorative prop
uniformly. Use calibrated task assets at their intended scale.

When given a validated scene ID, inspect its complete layout and available USD
bounding boxes first. To fit the room to a task, pass the reference-only
layout to `isaac.scene.build` or `isaac.scene.edit` with
`scene_scale: {"factor": 0.75}` or with `height_targets` listing
`{height_m, target_min_m, target_max_m}` for every affected surface. Read
the actual source geometry and account for the fixed heights of task
fixtures and half the workpiece height when deriving the surface ranges.
The request uses one common factor. If the ranges are incompatible, report
the conflicting stations. Inspect the solved scaled layout and preserve its
effective metre coordinates and `asset_scale` values on subsequent edits.
Add the fixed-size robots, calibrated fixtures and workpieces afterward.
Check station clearance and reachability against that exact revision before
executing. A bound's upper Z is a tabletop height only for geometry whose
highest surface is that tabletop.

For a tabletop close-up, start with a bench of known size and a named support.
Use a hole grid, fiducials, or visible corners to map each object's image
contact point to the tabletop plane. When the photo has no scale reference,
choose a tabletop size and record that the inferred placement is relative.
Use the model's position and actual top height to assign the support and Z.
Map the obstacle objects as well as the manipulated object. Solve and
inspect the placed footprints, then use the supported task to check reach,
grasp contact and stable placement. The local `tabletop-layout` command
converts a reviewed image-to-table mapping into a Forge layout.

## Executing one or more robots in one scene

Activate the skill as primary and bind an AgentTask to its live tools.
Use `isaac.scene.build` first to create the architecture and any general scenery.
Read that revision with `isaac.scene.inspect`. For each robot, use asset search
to select its approved equipment, then use `isaac.scene.edit` with the complete
updated layout. Add a named `robots` entry `{id, model, spawn_xy_m}` and that
robot's equipment and parts to `entities`. Inspect the edited revision before
placing the next robot and its equipment. Keep the prior placements and clear
access through shared doors. Choose short IDs and use the exact model names
`quanta`, `r1pro` and `franka`. Declare exactly the robots requested, with no
duplication of a model. The runtime loads exactly those robots. Use only
operations listed for each model by `a42.sim.list_tasks`.
For an initially contained part set `initial_container_id` to the drawer ID
and put its placement anchor on the table supporting that drawer. Keep the
requested destination table empty. Solve and validate the complete scene and
inspect its final positions before choosing waypoints or starting physics.

Discover `a42.sim.run_scene_plan`. Submit one Action with the final validated
`scene_id` and an explicit plan. Each step has an `id`, the scene `robot_id`,
an `action` using the unqualified operation name, its parameters, and optional
`depends_on` step IDs. The tool gets spawn positions from the scene revision.
Use dependencies for actions on the same robot or shared fixtures. Independent
steps start together. A downstream step starts only after its dependencies pass
the physical gates. Keep overlapping robot routes and working areas clear.
If a route is rejected before simulation starts, use the collision feedback
and the solved geometry to revise the waypoints before resubmitting.

Quanta supports `navigate`, `pick_place`, `stack`, `unload_drawer` and
`load_drawer`. The two block transfer tasks use `object_id` and `target_id`, the
drawer tasks use `drawer_id` and `object_id`, and unloading also takes the
receiving `target_id`. The preflight uses the calibrated workstation and turn
clearance. Place the two work stations on the same open aisle. Supply world XY
waypoint steps to reach that aisle. The runtime initializes declared drawer
contents on the drawer floor before turning on physics.
For trays use `pick_tray` or `deliver_tray` with an approved tray and rack.
Delivery also takes the receiving rack's `target_id`. These use measured
two-hand TCP assistance and report the measured lift and release accordingly.

R1Pro supports `navigate`, `open_drawer`, `pick_part`, `pick_peg`,
`place_part`, `stack`, `seat_peg`, and `load_drawer`. Use `pick_part` before
`place_part`, `stack` or `load_drawer`; use `pick_peg` before `seat_peg`.
Supply `object_id` and `target_id` for the receiving operations.
Use `drawer_id` for opening, and `drawer_id` plus `object_id` for loading.
R1Pro holds the specific part across its waypoint steps. The load step must
depend on both the pickup and the step that leaves the drawer open. Use
approved receiving supports or risers and the geometry described under mobile
manipulation. Choose a clear approach on the west of the workpieces.

Quanta uses positive forward travel, including after leaving a drawer or table.
Supply world waypoints for left and right legs. The differential base turns to
face each leg before driving, including when its next waypoint is behind it.
Leave room for the turn at the docking position, payload and all.

For Franka, add its own approved assembly workbench, pickup fixture, receiving
fixture and grasp cube. Use `pick_place` with the cube's `object_id` and the
receiving fixture's `target_id`. Plan the fixtures relative to Franka's scene
spawn and optional yaw. In its local horizontal frame, use an assembly bench
center near `[.386, 0]` with relative yaw 90 degrees. On the bench top near
0.735 m, place the source and destination near `[.31, -.075]` and `[.31, .075]`,
relative yaw zero. Put the cube on the source. The runtime mounts the base at
0.4 m above the floor. Keep the workcell clear of mobile routes, doors and
walls. For parallel work in the same room, reserve enough space for the bench
and the full arm workspace, with the mobile lane passing outside both.
If a trial fails while lowering the held part, inspect the solved workcell and
the failure phase. Check pedestal clearance against the table edge and other
props. Revise the robot and fixture positions together while keeping the
base-relative grasp and destination inside the verified workspace. Solve and
validate the revision before the next physical attempt.

Franka also supports `push`, `sort`, `stack`, `press_button`, `open_door`,
`open_drawer`, `drawer_cycle` and `insert_peg` in the shared plan. Use the
calibrated geometry below translated by the named Franka's spawn XY. Keep these
workcells facing world +X. Use `fixture_id` for fixture actions and also
`part_id` for `drawer_cycle` and `insert_peg`. Sorting uses two `assignments`
containing `object_id` and `target_id`. Use the action schema for other fields.

Select calibrated, yaw-zero assets. For Quanta unload, use an approved
`franka_compact_drawer` on `quanta_station_table`, a separate Quanta receiving
table, and `quanta_transfer_block`. Keep the tables' front sides facing the
negative-X aisle, with a 1.4–1.8 m separation along Y and room to retreat on
the west side. Quanta starts about 1.13 m west and 0.266 m south of the solved
drawer handle, facing +X. The handle is near the west side of the drawer.
For R1Pro pickup use the approved `r1pro_pick_pedestal` at 1.348 m or the
`r1pro_low_station_table` with `r1pro_source_riser` and `r1pro_transfer_block`.
Align the lowest surface of the block with the support top. R1Pro's pickup dock
is 0.56 m west and 0.51 m north of the block center. Start farther west than
the dock and let `pick_part` advance to it from the aisle. Lead outbound
routes westward out of the pickup lane before crossing into the other room.
R1Pro translates forward or sideways relative to its body. For a waypoint
behind it, the runtime turns the base in place before translating. It restores
the calibrated +X heading at manipulation docks. Keep space for the base and
gripper to turn at the start of legs. Keep intermediate points more than 0.55 m from walls and
other objects, use a clear door around 2.2 m wide, and choose a loaded waiting
position clear of Quanta work, in the destination room if requested.

Use `timeout_ms: 890000` when starting the team Action. Poll that invocation
to terminal status. The runtime runs each attempt in a fresh Isaac process.
A simulation failure restarts the same validated plan from its initial state,
up to three total attempts within the Action deadline. Cancellation, an
expired deadline and invalid preflight terminate the Action. Each attempt keeps
its own measurements. Read `attempts` for failed stages and any successful
partial steps, and use the terminal attempt for the overall verdict. A passed
demo requires measured contact, support, drawer travel and stop.

## Home and factory room plans

Use the scene tools in the active `native-team-scene` or `scene-review`
profile for scene-only requests. Activate this skill,
create an AgentTask and inspect the `isaac.scene.build` schema. Plan coordinates
in metres with Z up and the floor centered at world XY zero. For a plan with
rooms, provide `rooms` with IDs and `bounds_m: [xmin,ymin,xmax,ymax]`. Their
rectangles must cover the floor without overlap. Shared edges become walls.
Provide `doorways` with the two adjoining room IDs, a world XY `center_m` on
their common edge, `width_m`, and `height_m`. Leave at least 0.12 m of wall at
each end of a doorway. Preserve walkable clearance around it when adding props.
Omit the front side in `walls.sides` for an open-front preview when requested.

Set `style.wall_preset` to `home_plaster`, `home_brick`, `factory_steel`, or
`factory_concrete`, and `style.floor_preset` to `home_oak`, `home_light`,
`factory_gray`, or `factory_blue`. A room can override its floor preset.
Finishes are authored in the USD. For a furnished room, search
`isaac.asset.search` and use approved IDs with support ID `floor` for
floor-standing pieces. For an empty shell, use `entities: []`.

Build, solve if there is furniture or equipment, and validate the resulting
scene revision. Inspect the solved positions and replan if an object obstructs
a doorway. Use `isaac.scene.render` with profile `review` to render the same
validated revision when a preview is requested. Return the scene ID and image
artifact ID, then finalize the AgentTask.

For a request to restyle an existing home or factory, first locate the source
scene ID and discover `isaac.scene.restyle`. Pass family `home` to change only
the floors, or `industrial` to change the walls and floors. Leave `seed` out
for a fresh style. Only pass a seed if the user specified one or asked to
reproduce an existing style. Reuse the source template for a repeated
instruction. The tool preserves the room plan and object positions, even if
called with the previous style's scene ID. Keep the returned
`appearance_variant` (seed, template scene ID, version and material choices).
Validate and render the new scene ID directly. Return its preview and
the seed needed to reproduce it.

## Quanta drawer loading across rooms

Use the `native-quanta-scene` profile. Discover `a42.quanta.inspect_drawer_route`
(query) and `a42.quanta.load_drawer_between_stations` (action). The Agent
chooses world XY waypoints for the current scene. If a layout was requested,
create it, solve placements and validate dependencies and support. If the user
provided a scene revision, use that revision and read its layout with
`isaac.scene.inspect` when needed. When the request includes a video, discover
`a42.demo.export_video` before starting. Keep the same Skill runtime active
through video export. Use an AgentTask with verification mode `off`; the
tool results carry measured acceptance evidence.

Use `quanta_station_table` with yaw zero for both tables. Relative to the
requested table XY, place `franka_compact_drawer` on the drawer table with
XY offset `[-0.1155, 0.04]`, and `quanta_transfer_block` on the pickup table
with XY offset `[-0.241, 0.04]`. Both requests use Z=0.823, yaw zero, and their
respective table as support. Leave room west of each table for approach and
turning. For a new layout give doors about 2.2 m width and at least 2.2 m
height when possible. Keep changes faithful to the user's layout request.

1. Query `a42.quanta.inspect_drawer_route` with the validated `scene_id`,
   orange part `object_id` and drawer `target_id`. The response provides
   actual world room rectangles, door openings, obstacles and both station
   staging XY points after solving. If `scene_not_ready` describes a blocked
   approach or an incompatible placement, correct the allowed placements with
   `isaac.scene.edit`, then solve and validate the new revision and inspect it.
2. Read those facts and choose 2–8 intermediate `[x,y]` pairs in world metres.
   The action adds the station staging points automatically. Choose the first
   and last points west of their respective staging points by more than
   `min_leg_m`, on the same Y lane within `station_lane_tolerance_m`. Leave
   `clearance_m` around waypoints and straight legs. To cross a door, choose
   points in the interiors on opposite sides, aiming the leg through the opening.
   Each leg can cross one shared doorway. Follow user waypoints, room visits,
   and detour preferences when compatible with the reported constraints.
3. Query the same tool again with your own `route_xy_m`. If `rejected`, use
   its reason to fix the coordinates and query again. If the user requests
   alternatives, check each proposal separately and explain the choice.
4. For execution submit `a42.quanta.load_drawer_between_stations` with exactly
   the accepted coordinates and IDs on the same scene revision, with
   `timeout_ms: 890000`. The controller returns through the waypoints in
   reverse order after pickup. Poll that invocation, verify measured door
   crossings, loaded travel, the U-turn, final drawer closure and retained
   part support. Require `execution.passed`, `contact_grasp_validated`,
   `stopped`, zero object pose writes, no object attachment, and at least 25
   drawer support samples after closure. The native action owns the complete
   manipulation sequence and uses the measured part position with its calibrated grasp.
   For route-review-only requests return checked waypoints and the result.
5. For a video, call `a42.demo.export_video` with the validated `scene_id` and
   `execution.recording_id` from this drawer action. Choose `camera_profile:
   operation_detail` for operation closeups and door crossings or `overview`
   when asked to show the route from above. Keep scene finishes in the export.
   Use `timeout_ms: 890000`. Wait for the same export invocation until terminal.
   Verify the returned `source_invocation_id` and `source_trace_sha256` against
   the successful drawer action, and `on_frame_text` when requested. Return `video_path`, the video artifact ID
   and the relevant chapter times from the tool, along with the route and
   measured result. Finalize the AgentTask after the export succeeds.

## Quanta tabletop pick and place

Use `native-quanta-scene` and `a42.quanta.pick_place_in_scene`. Select two
approved `quanta_station_table` assets on a clear 4 x 4 m floor. Place table A
at `[1.125,-0.524,0]` and the bare receiving table B at `[1.125,0.926,0]`.
Request `quanta_transfer_block` on A at `[0.884,-0.484,0.823]`, with all yaws
zero. After build, solve and validation, pass the workpiece as `object_id`
and table B as `target_id`, using a timeout of 850000 ms. Require bilateral
contact while lifted, loaded travel, measured support on the bare table, and
stop. Finalize with the measured placement error and native recording ID.

## Franka learning experiment

Use the `franka-learning` runtime for “在工厂工位里让 Franka 把物块从取料台放到目标台，采集 20 次成功示教，分别训练模仿学习和强化学习策略，并在未见过的工位上评估。”

Activate `data-collection-pcl` as primary and create an AgentTask with verification
`{"mode":"off"}`; terminal Forge execution supplies the measured result. Read the
ToolSpec for `a42.learning.train_franka` and submit a single Action with the original
`instruction` and requested `demonstrations` count (default 20). Set
`timeout_ms` to 2400000. The worker generates training layouts, collects genuine
contact demonstrations, fits BC, runs PPO initialized from BC in the simulator,
then runs the learned policies in the same held-out layouts.

Wait for the terminal result. While running, wait 30–45 seconds between polls
and reuse the invocation ID. Never resubmit a running experiment. On success,
finalize the AgentTask and return clickable links to the dataset, BC checkpoint,
PPO checkpoint, and evaluation report, plus both measured success counts. These
are the default deliverables for this workflow. This version trains on simulator
state. Evaluation JSON contains measured per-decision replay data.

## Franka transfer in a generated assembly workcell

Use the `native-franka-scene` profile when the user asks to build a workcell
and have Franka pick and place in it. Activate this skill as primary, create
an AgentTask with verification `{"mode":"off"}`, and discover the live ToolSpecs.
Use Forge for layout composition and for physical execution.

1. Query `isaac.asset.search` for suitable registered workbench, fixture, part
   and scenery assets. For an assembly bench, search for `assembly workbench`,
   `franka pickup fixture`, `franka destination fixture`, `franka grasp cube`
   and any additional props the user requested. Use the asset IDs and metadata
   returned by the registry. Keep the requested part easy to identify.
2. Plan a complete layout in metres, Z up. The robot base is at
   `[0, 0, 0.4]` and is added by the Franka execution backend. Use the bench
   as support for two distinct approved fixtures and the pickup fixture as
   support for the approved cube. The fixtures and part must be axis-aligned.
   Target a box centre in x = 0.23–0.47, y = -0.21–0.21, z = 0.73–0.85.
   Keep the pick and destination 0.065–0.19 m apart horizontally and the tops
   of both fixtures within 0.015 m in height. Aim for a surface height near
   0.775 m, for example x = 0.31 and y = -0.055 and 0.06. At the initial
   approach and transfer, keep non-participating assets clear of the gripper
   by at least 0.055 m. Use the bench dimensions and the tool's support graph
   to place secondary props clear of the transfer. The prepared assembly
   workbench's long axis is local X, so yaw 90 degrees places it along world Y.
3. Call `isaac.scene.build`, then `isaac.scene.solve` for the returned scene.
   Require a passing placement with no pending entities. Use
   `isaac.scene.inspect` to check the solved positions. Then call
   `isaac.scene.validate` and require passing dependency and support checks
   for that exact solved revision. Revise the layout if a check fails.
4. Call `a42.franka.pick_place_in_scene` with this validated `scene_id` and the
   part and destination IDs from the solved scene. Poll the same invocation
   to a terminal result. Confirm `stopped` and
   `execution.contact_grasp_validated`, and report measured lift and placement
   error. Return the revision ID, physical outcome, and any recording ID.
5. If a preview was requested, use `isaac.scene.render` on the same validated
   revision and return its image artifact ID. Finalize the AgentTask after
   obtaining terminal results for the requested actions.

### Sorting, pushing and stacking

In `native-franka-scene`, discover the real ToolSpecs and use the same scene
build, solve and validation workflow for each task. These actions reset the
scene once per invocation. A sort runs both moves continuously in that episode.

- `a42.franka.sort_in_scene` takes a scene and two distinct object-to-slot
  assignments. Use two approved cubes on separate pickup fixtures, with two
  distinct approved destination supports. Keep the two transfer corridors
  clear at each move. Check both final placements and any distractor motion.
- `a42.franka.push_in_scene` takes an approved push block and goal marker on
  the same table. Set the goal centre 0.065–0.14 m along world +X from the
  block at the same Y. The marker is visual during execution. Check measured
  finger contact, planar progress, lift and the settled destination.
- `a42.franka.stack_in_scene` takes an approved cube and an approved dynamic
  stack base. Keep the base top 0.01–0.05 m above the pickup support with at
  least 0.008 m of planar clearance around the top cube at the goal. Check
  contact with the base, stability after release, and base movement.

Look up the needed asset roles in the local registry. Verify `execution.passed`
and `stopped` from each terminal result. Report measured results for each
task and preserve recording IDs for replay when available.

### Franka articulated fixtures and peg insertion

Use `native-franka-scene`. Activate this skill as primary, create an AgentTask
with verification `{"mode":"off"}`, discover the scene and task ToolSpecs,
and search the approved registry for the fixture. Build, solve, check that
there are no pending entities, then validate the solved revision. Use the
validated scene ID and the fixture entity ID in the selected Action:

| User's task | Forge Action | Approved fixture |
| --- | --- | --- |
| Open a drawer and leave it open | `a42.franka.open_drawer_in_scene` | `franka_compact_drawer` |
| Press a button, light its indicator, and release | `a42.franka.press_button_in_scene` | `franka_button_indicator` |
| Open a hinged cabinet door | `a42.franka.open_door_in_scene` | `franka_hinged_cabinet` |
| Insert the keyed peg | `a42.franka.insert_peg_in_scene` | `franka_keyed_socket` |
| Open the drawer, load a part, and close it | `a42.franka.load_drawer_in_scene` | `franka_compact_drawer` |

#### Variant workcells for drawer loading and peg insertion

For an unqualified drawer-loading or peg-insertion request, discover and query
`a42.franka.sample_workcell` within the AgentTask. Use `task: load_drawer` or
`task: insert_peg`. Omit the seed for a fresh sample. Supply a seed when the
user requests the same asset selection or a particular seed. The sampler
chooses compatible fixture/part pairs and a floor prop from the configured
catalogs, and supplies wall/floor colors and safe placement ranges.

Build the scene yourself. For each returned slot, choose a concrete XYZ
coordinate within its inclusive min/max bounds and copy its entity ID, asset
ID, support ID, and yaw into the layout. Keep the pickup and part at the same
XY and use a 4 x 4 m floor with back and right walls. Copy the returned
`variant` and `style` objects exactly into the layout. Build, solve, then
validate the solved revision. Call the requested physical Action with
`fixture_id: drawer` or `fixture_id: socket` and `part_id: part`. Finalize after
checking the measured result, and return the seed, scene ID and recording ID.
The saved layout preserves the Agent's exact placements for replay.

For a request that names a particular part color or model, honor it with an
individually approved asset or the matching fixed recipe. The following
coordinates are the fixed recipes for the original demos and for the other
fixture tasks. If the variant pool is unavailable, report that when choosing
a fixed recipe.

The insertion and loading Actions also take the part entity ID. Pick the
registered `franka_keyed_peg` for insertion and `bench_grasp_cube` for loading.
Use `assembly_workbench` at [0.386, 0, 0], yaw 90 degrees, supported by floor.
Place the fixture on that bench with yaw 0, and the candidate X/Y positions
drawer (0.4775, 0), button (0.368, 0), hinged cabinet (0.465, 0), socket
(0.326, 0.066), all initially z = 0.735. For insertion, add a
`bench_pick_fixture` at (0.326, -0.070, 0.735) on the bench, and the peg at
z = 0.775 supported by that pickup fixture. For loading use the pickup at
(0.362, -0.176, 0.735) and the cube at z = 0.775. Set the scene camera near
[2.4, -1.8, 1.9] looking at [0.35, 0, 0.72]. Keep the robot workspace clear.

Poll each Action to a terminal result without resubmitting it. Require
`execution.passed` and `stopped`. Use the measured fixture stroke or angle,
button event and return, insertion depth, or drawer closure and retained
part evidence. The load action is one continuous episode. Return the
recording ID and scene ID, then finalize. Video rendering uses the measured
native recording.

## Factory tray pickup and video

The prepared `native-quanta-scene` profile is the entry point for the request
“构造一个工厂场景，在里面放入量子一号机器人，实现走过去抓取托盘的任务”.
For that request, return a complete video along with the measured motion result,
even when the user leaves the media format implicit. Work within the active
Skill runtime for the whole task.

1. Activate `data-collection-pcl` and create an AgentTask bound to the active Skill.
   Use verification `{"mode":"off"}` for this recording workflow: Core
   finalizes from terminal Forge executions, while the scene checks, measured
   motion and verified MP4 are returned by the Tools in steps 3–5. Read the
   live ToolSpecs through Forge.
2. Query `a42.demo.presets` if the user specifies materials or asks what is
   available. The default is `factory_steel` walls and `factory_blue` floor.
   These select the actual corrugated factory shell with yellow columns, grey
   roll-up door, and the textured blue floor. Home wall and floor styles can be
   selected by their returned names.
3. Query `a42.demo.factory_layout` with the selected wall and floor presets or
   use `{}` for the default. It searches the approved NFS catalog and returns
   the complete verified workcell layout. Pass its `layout` to `isaac.scene.build`.
   Solve the returned revision with `isaac.scene.solve`. Wait for each action
   result. Require a successful placement verdict and an empty pending list.
4. Call `isaac.scene.validate` on the solved `scene_id`. Require both
   `dependencies` and `support` to pass. Query `a42.get_state`, then call
   `a42.quanta.pick_tray_in_scene` with the validated `scene_id` and
   `object_id: "tray"`. Use a timeout of 180000 ms. Wait for a successful result,
   confirmed stop, measured travel and lift, and tray ownership by `quanta_x1`.
5. Call `a42.demo.export_video` with the same `scene_id`, the pickup result's
   `execution.recording_id`, and the selected wall and floor names. Use a
   timeout of 180000 ms. Wait for the video result within this runtime. Return
   its `video_path` as a clickable local MP4 link, the video artifact ID, and
   the measured travel and lift. Finalize the AgentTask after export succeeds
   and check the terminal task status.

## Mobile manipulation in generated scenes

Use the appropriate native scene profile, activate this skill as primary,
create an AgentTask with verification mode off, and discover the ToolSpec.
For these tasks return scene and native recording identifiers after checking
the result and confirmed stop. Render video afterwards from that recording.

**Quanta tray delivery** (native-quanta-scene). For bringing a tray from one
station to another, select a42.quanta.deliver_tray_in_scene. Place two approved
tray_rack supports facing +X (yaw zero), near X = 1.3, source Y = -0.75 and
receiving Y = +0.75. Keep X aligned within 0.15 m and separate the Y centers by
1.25–1.70 m. Set the approved quanta_tray on the source rack at origin Z near
0.75 m. Use a 7 x 6 m floor and keep the aisle in front of the racks and
between the lanes clear. Pass the tray ID as object_id and the receiving rack
as target_id. Require measured lift, loaded lane travel, release accuracy,
receiving-rack custody, and stop. Tray custody is measured-TCP assisted.
Finalize with scene ID and recording ID. The original Quanta pickup exporter
accepts pickup recordings. Delivery MP4 is rendered separately from its trace.

For Quanta cross-table stacking, discover a42.quanta.stack_between_stations.
Use two quanta_station_table assets on a clear 4 x 4 m floor at
[1.125,-0.524,0] (source B) and [1.125,0.926,0] (destination A).
Place quanta_transfer_block on B at [0.884,-0.484,0.823] and
quanta_stack_base on A at [0.884,0.966,0.823]. Set yaw zero on all four items
and use the respective table as each part's support. Keep the front aisle
clear. Pass the transfer block as object_id and the stack base as target_id.
Check bilateral contact while lifted, loaded travel, stable stacking and stop.
Use timeout_ms 850000 and retain the native recording ID and scene ID.

For the compact drawer opening and loading workflow within a single room, discover
a42.quanta.load_drawer_between_stations. For multiple rooms follow the route
selection procedure above. On a 5 x 4 m floor use quanta_station_table A at [1.125,-0.524,0] and B at
[1.125,0.926,0]. Request franka_compact_drawer on A at [1.0095,-0.484,0.823] and
quanta_transfer_block on B at [0.884,0.966,0.823]. Set all yaws to zero.
Scene solve interprets requested XY as footprint center. The above drawer
request solves to a drawer origin near X=0.922 and aligns the handle and part.
Keep the front aisle clear. Pass object_id for the part and target_id for the
drawer. Use timeout_ms 850000. Verify opening, loaded return, final closure and
that the drawer floor continues to support the part after closure.

**R1Pro station service and delivery** (native-r1pro-scene). The registered
task assets are r1pro_pick_pedestal, r1pro_receive_pedestal, and
r1pro_transfer_block. Use a 4 x 4 m floor, yaw zero for the assets, and a
clear approach. Place the source pedestal on the floor near [0.56, -0.51, 0],
place the block on that source near [0.56, -0.51, 1.348], and put the receiving
pedestal on the floor. The robot selects its right arm at negative Y and left
arm at positive Y. For adjacent station handling place the receiving pedestal
0.13 m inward in Y with the same X, and select a42.r1pro.service_station_in_scene.
For carrying between stations use an outward receiver near [0.56, -0.94, 0]
on the right (mirrored on the left), and select a42.r1pro.deliver_part_in_scene.
Keep X within 0.018 m of the source. Both tools take object_id and target_id.
Check measured loaded base travel for delivery, bilateral contact during lift,
stable release on the receiving support, and stop.

For R1Pro cross-table stacking or peg insertion, use r1pro_low_station_table
on the floor at X = 0.56, source B near Y = -0.51 and destination A near
Y = -0.94, yaw zero. Put r1pro_source_riser on B and r1pro_target_riser on A,
with the respective table as support and initial Z = 1.24 m. Put the carried
part and destination block/socket on their risers at Z = 1.348 m.
Use r1pro_transfer_block and r1pro_stack_base for a42.r1pro.stack_between_stations.
Use r1pro_transfer_peg and r1pro_guide_socket for a42.r1pro.insert_peg_between_stations.
Pass the source part as object_id and the base or socket as target_id.
Require measured loaded travel and stable release, plus base stability or insertion depth.

For open-load-close across tables use a42.r1pro.load_drawer_between_stations.
Use r1pro_station_table (1.348 m top) for A at [0.62,-0.94,0], and
r1pro_low_station_table for B at [0.56,-0.51,0]. Set franka_compact_drawer on A
near [0.598,-0.94,1.348]. Put r1pro_source_riser on B at Z = 1.24 and
r1pro_transfer_block on the riser at Z = 1.348. Use yaw zero and clear front
lanes. Pass the workpiece as object_id and the drawer as target_id. Require
opening travel, loaded return, closure and continued part containment.

Call scene build, solve, and validate, then submit the exact validated scene
ID. Inspect and revise placements if needed. Poll the same action ID.
Set timeout_ms to 850000 for Quanta delivery and 180000 for R1Pro. Start
a fresh native robot runtime for each generated mobile episode.

## Other native profiles

Native profiles link external simulator environments and assets. CPU demo
profiles check protocol and lifecycle. Discover live tools, query a42.get_state,
and wait for the terminal result and measured stop before another action.
Inspect unknown outcomes before resuming. Stop the skill before switching profiles.

For the native Franka/UR5e pick-place tools pass {}. For native R1Pro pick-place
pass arm left or right (one cycle per arm). Verify measured finger contact,
lift and placement. G1 has no turn tool, PiperGo2 exposes locomotion, and
drone_demo presents kinematic flight. Use scene-review for composition alone.
The synthetic Franka scene uses pick_stand and grasp_cube at XY (0.307, 0),
place_stand at (0.307, 0.11), and zero yaw.
