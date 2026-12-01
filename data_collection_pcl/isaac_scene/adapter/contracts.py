"""Small public surface. Paths, processes and deployment settings are never tool inputs."""
from demo_presets import FLOORS, ROOM_FLOORS, ROOM_WALLS, WALLS
from jsonschema import Draft202012Validator
from real2sim import MODEL_JOBS, TEXTURE, TOOLS as REAL2SIM_TOOLS, action_output, action_schemas
from room_variants import APPEARANCE_VERSION, FAMILIES
from scene_scale import SCALE_MAX, SCALE_MIN
from train_franka import FILES as TRAINING_FILES
from workcell_variants import SEED_MAX, TASKS
from workcell_variants import TOOL_ID as VARIANT_TOOL

ENDPOINT = "isaac.scene"
IMPLEMENTATION = "isaac.scene.v0_4"
PROTOCOL = "forge.tool.endpoint/v1alpha1"
ID = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]{0,63}$"}
ASSET_ID = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_.:-]{0,159}$"}
REF = {"type": "string", "pattern": "^[a-f0-9]{32}$"}
NUMBER = {"type": "number", "minimum": -100, "maximum": 100}
VECTOR = {"type": "array", "items": NUMBER, "minItems": 3, "maxItems": 3}


def obj(properties, required=None):
    return {"type": "object", "properties": properties,
            "required": list(properties) if required is None else required,
            "additionalProperties": False}


ASSET_SCALE = {"type": "number", "minimum": SCALE_MIN, "maximum": SCALE_MAX}
THICKNESS = {"type": "number", "minimum": .005, "maximum": 2.}
HEIGHT = {"type": "number", "exclusiveMinimum": 0., "maximum": 100.}
SCALE_REQUEST = {"oneOf": [
    obj({"factor": ASSET_SCALE}),
    obj({"height_targets": {"type": "array", "minItems": 1, "maxItems": 32,
                           "items": obj({"height_m": HEIGHT, "target_min_m": HEIGHT, "target_max_m": HEIGHT})}}),
]}

ENTITY = obj({"id": ID, "asset_id": ASSET_ID, "position_m": VECTOR,
              "asset_scale": {**ASSET_SCALE, "description": "Uniform multiplier of a reference prop's registered size. Keep calibrated assets at scale 1."},
              "yaw_deg": {"type": "number", "minimum": -180, "maximum": 180},
              "support_id": ID,
              "initial_container_id": {**ID, "description": "Container that holds this part before physics starts. The support_id is its geometry placement anchor."},
              "yaw_deltas_deg": {"type": "array", "items": {"enum": [0, 90, -90, 180]},
                                 "minItems": 1, "maxItems": 4, "uniqueItems": True}},
             ["id", "asset_id", "position_m", "yaw_deg", "support_id"])
CAMERA = obj({"position_m": VECTOR, "look_at_m": VECTOR,
              "focal_length_mm": {"type": "number", "minimum": 12, "maximum": 100}})
VARIANT = obj({"task": {"enum": list(TASKS)}, "seed": {"type": "integer", "minimum": 0, "maximum": SEED_MAX}})
RGB = {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
       "minItems": 3, "maxItems": 3}
STYLE = obj({"floor_rgb": RGB, "wall_rgb": RGB,
             "floor_preset": {"enum": list(ROOM_FLOORS)}, "wall_preset": {"enum": list(ROOM_WALLS)}}, [])
FAMILY = {"enum": list(FAMILIES)}
SEED = {"type": "integer", "minimum": 0, "maximum": SEED_MAX}
ROOM = obj({"id": ID, "bounds_m": {"type": "array", "items": NUMBER, "minItems": 4, "maxItems": 4,
                                  "description": "Rectangle [xmin, ymin, xmax, ymax] in world metres."},
            "floor_preset": STYLE["properties"]["floor_preset"]}, ["id", "bounds_m"])
DOORWAY = obj({
    "rooms": {"type": "array", "items": ID, "minItems": 2, "maxItems": 2, "uniqueItems": True},
    "center_m": {"type": "array", "items": NUMBER, "minItems": 2, "maxItems": 2},
    "width_m": {"type": "number", "minimum": .65, "maximum": 8.},
    "height_m": {"type": "number", "minimum": 1.8, "maximum": 8.},
})
LAYOUT = obj({
    "variant": VARIANT,
    "scene_scale": {**SCALE_REQUEST, "description": "Scale the reference environment once about the centre of the floor before adding robots or calibrated assets. Height targets are surface Z values in metres and exclude fixed workpiece or fixture offsets."},
    "style": STYLE,
    "entities": {"type": "array", "items": ENTITY, "maxItems": 32},
    "robots": {"type": "array", "maxItems": 16, "items": obj({
        "id": ID, "model": ID,
        "spawn_xy_m": {"type": "array", "items": NUMBER, "minItems": 2, "maxItems": 2},
        "yaw_deg": ENTITY["properties"]["yaw_deg"],
    }, ["id", "model", "spawn_xy_m"]), "description": "Named robot placements, facing world +X by default. The shared Franka uses its declared yaw on a 0.4 m fixed pedestal; mobile robot starts face +X."},
    "rooms": {"type": "array", "items": ROOM, "minItems": 1, "maxItems": 8,
              "description": "Non-overlapping same-level rectangles covering the floor."},
    "doorways": {"type": "array", "items": DOORWAY, "maxItems": 16},
    "floor_size_m": {"type": "array", "items": {"type": "number", "minimum": 2, "maximum": 30},
                     "minItems": 2, "maxItems": 2},
    "floor_thickness_m": THICKNESS,
    "camera": CAMERA,
    "walls": obj({
        "height_m": {"type": "number", "minimum": 2.0, "maximum": 8.0},
        "thickness_m": THICKNESS,
        "sides": {"type": "array", "items": {"enum": ["front", "back", "left", "right"]},
                  "minItems": 1, "maxItems": 4, "uniqueItems": True},
    }, ["height_m", "sides"]),
}, ["entities", "floor_size_m", "camera"])
SCENE = obj({"scene_id": REF})
APPEARANCE_VARIANT = obj({
    "template_scene_id": REF, "family": FAMILY, "seed": SEED, "version": {"const": APPEARANCE_VERSION},
    "floor_preset": STYLE["properties"]["floor_preset"], "wall_preset": STYLE["properties"]["wall_preset"],
    "room_floors": {"type": "object", "maxProperties": 8, "propertyNames": ID,
                    "additionalProperties": STYLE["properties"]["floor_preset"]},
}, ["template_scene_id", "family", "seed", "version", "floor_preset", "room_floors"])
SIZE = {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 100}, "minItems": 3, "maxItems": 3}
TEXT = {"type": "string", "maxLength": 160}
SOLVE = obj({"status": {"enum": ["pass", "fail"]},
    "order": {"type": "array", "items": ID},
    "placed_ids": {"type": "array", "items": ID},
    "pending_ids": {"type": "array", "items": ID},
    "frozen_ids": {"type": "array", "items": ID},
    "contacts": {"type": "array", "items": obj({"entity_id": ID,
        "status": {"enum": ["pass", "fail"]}, "obstacle_ids": {"type": "array", "items": ID},
        "mesh_coverage": {"anyOf": [{"type": "number", "minimum": 0, "maximum": 1}, {"type": "null"}]},
        "reason": {"enum": ["placed", "no_valid_support_placement", "support_unavailable", "placement_failed"]}})}})
INSPECT_LAYOUT = {**LAYOUT, "properties": {**LAYOUT["properties"],
    "entities": {**LAYOUT["properties"]["entities"], "minItems": 0}}}
SCHEMAS = {
    "asset_search": obj({"query": {"type": "string", "minLength": 1, "maxLength": 120},
                         "source": {"enum": ["all", "registry", "synthesis", "semantic"]},
                         "canonical_class": TEXT, "subtype": TEXT,
                         "min_size_m": SIZE, "max_size_m": SIZE,
                         "required_tags": {"type": "array", "items": {**TEXT, "minLength": 1},
                                           "maxItems": 12, "uniqueItems": True},
                         "support_mode": {"enum": ["floor", "surface", "ceiling", "wall", "free", "unknown"]},
                         "variant_seed": SEED,
                         "exclude_asset_ids": {"type": "array", "items": ASSET_ID,
                                               "maxItems": 32, "uniqueItems": True},
                         "limit": {"type": "integer", "minimum": 1, "maximum": 20}}, ["query"]),
    "scene_inspect": SCENE,
    "scene_build": obj({"layout": LAYOUT}),
    "scene_edit": obj({"scene_id": REF, "layout": LAYOUT}),
    "scene_restyle": obj({"scene_id": REF, "family": FAMILY, "seed": SEED}, ["scene_id", "family"]),
    "scene_solve": obj({"scene_id": REF, "entity_ids": {"type": "array", "items": ID,
                        "minItems": 1, "maxItems": 32, "uniqueItems": True}}, ["scene_id"]),
    "scene_validate": SCENE,
    "scene_render": obj({"scene_id": REF, "profile": {"enum": ["preview", "review"]}}),
    "photo_match": obj({
        "image": {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.(jpg|jpeg|png)$"},
        "objects": {"type": "array", "minItems": 1, "maxItems": 24, "uniqueItems": True,
                    "items": obj({"label": {"type": "string", "minLength": 1, "maxLength": 80},
                                  "support": {"enum": ["floor", "surface"]}})},
    }),
    "artifact_read": obj({"artifact_id": REF,
                          "offset": {"type": "integer", "minimum": 0, "maximum": 100000000},
                          "length": {"type": "integer", "minimum": 1, "maximum": 65536}}, ["artifact_id"]),
}
SCHEMAS["sample_workcell"] = obj(VARIANT["properties"], ["task"])
SCHEMAS.update(action_schemas(obj, REF, TEXT, RGB, SCHEMAS["photo_match"]["properties"]["image"]))
ROUTE_XY = {"type": "array", "minItems": 2, "maxItems": 8, "items": {
    "type": "array", "minItems": 2, "maxItems": 2,
    "items": {"type": "number", "minimum": -15, "maximum": 15},
}}
SCHEMAS["quanta_drawer_route"] = obj({"scene_id": REF, "object_id": ID, "target_id": ID,
                                    "route_xy_m": ROUTE_XY}, ["scene_id", "object_id", "target_id"])
QUERIES = {"asset_search", "scene_inspect", "artifact_read", "sample_workcell", "quanta_drawer_route"}
DEMO_OPERATIONS = {
    "demo_presets": "a42.demo.presets",
    "demo_factory_layout": "a42.demo.factory_layout",
    "demo_export_video": "a42.demo.export_video",
}
TRAINING_OPERATIONS = {"train_franka": "a42.learning.train_franka"}
CONTACT_TOOL = "a42.contact.run_workcell"
CONTACT_MODELS = ("franka", "r1pro", "quanta")
CONTACT_TASKS = ("push_rope", "fasten_screw")
APPEARANCE = {"wall_preset": {"enum": list(WALLS)}, "floor_preset": {"enum": list(FLOORS)}}
DRAWER_CAMERA = {"enum": ["operation_detail", "overview"]}
SCHEMAS.update({
    "contact_workcell": obj({"robot": {"enum": list(CONTACT_MODELS)}, "task": {"enum": list(CONTACT_TASKS)}}),
    "demo_presets": obj({}),
    "demo_factory_layout": obj(APPEARANCE, []),
    "demo_export_video": obj({"scene_id": REF, "recording_id": {"type": "string",
        "pattern": "^native-quanta-[a-f0-9]{12}$"}, "camera_profile": DRAWER_CAMERA,
        **APPEARANCE}, ["scene_id", "recording_id"]),
    "train_franka": obj({"instruction": {"type": "string", "minLength": 8, "maxLength": 600},
                         "demonstrations": {"type": "integer", "minimum": 1, "maximum": 20},
                         "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647}}, ["instruction"]),
})
QUERIES.update({"demo_presets", "demo_factory_layout"})
DESCRIPTIONS = {
    "contact_workcell": "Run one calibrated Isaac Sim contact workcell using Franka, R1Pro, or Quanta. "
        "push_rope reads the deformable rope centerline and sweeps it with the native fingers. "
        "fasten_screw grips a hex head once, turns the wrist continuously, and checks contact and axial travel. "
        "Each action uses a parked robot and its own generated workcell. Read passed before reporting success.",
    "quanta_drawer_route": "Read the Quanta staging points, rooms, doors, physical obstacles and clearances in a "
        "solved, validated scene. Supply your own route_xy_m to check it and receive the first rejection reason or "
        "the approved route length and door order. Read-only geometry and route check.",
    "sample_workcell": "Sample a compatible part, fixture, floor prop and color palette for a Franka task. Omit seed for a fresh sample. Returns asset IDs and safe position bounds; choose concrete coordinates and pass variant and style to scene.build.",
    "asset_search": "Search operator-approved catalogs by class, subtype, size, support mode and exact required tags. "
        "variant_seed reproducibly changes the order of equally relevant candidates; exclude_asset_ids skips named models. "
        "Returns logical IDs, tags and provenance. Missing candidates are gaps.",
    "scene_inspect": "Read an immutable scene revision and measured USD entity bounding boxes when available. Units: metres, Z up, yaw degrees. Does not prove physics or reachability.",
    "scene_build": "Compose a new scene in metres, Z up. Can make empty shells or place registered USD assets. "
                   "Optional rooms tile the floor, doorways cut openings on shared walls, and style selects "
                   "baked wall and floor presets. Rooms can override the floor preset. Store optional named "
                   "robot placements separately from physical props for the shared execution runtime. "
                   "Optional scene_scale changes the reference shell and props by one factor before robot staging. "
                   "Read the resulting scene to get the effective metre coordinates.",
    "scene_edit": "Create a new revision from a complete replacement layout; preserve the previous revision. No in-place edits or accumulated deltas.",
    "scene_restyle": "Create a new finish variant of a scene. Home varies floors and industrial varies walls "
                     "and floors. Keeps walls, doorways, camera and object placements. Omit seed for fresh "
                     "finishes; use the same template, family and seed for replay. Returns the seed and chosen presets.",
    "scene_solve": "Create a new fully solved revision using the core support dependency graph and visible mesh contacts. Input positions are coarse XY preferences; solve height and avoid placed objects. Selected anchors expand to their support descendants; other objects freeze. Failures are quarantined, never silently placed at origin. Inspect status and pending_ids.",
    "scene_validate": "Check USD dependencies and declared supports. Geometric findings are separate from executor success. No PhysX/IK certification.",
    "scene_render": "Render a real still from the scene's authored camera. Returns artifact IDs and a "
                    "preview_path when photo workspace delivery is configured.",
    "photo_match": "Segment a raw reference image with ACDC and rank candidates by label and visual appearance "
                   "from the PCL and ACDC/BEHAVIOR catalogs. Pass an uploaded basename and distinct English object "
                   "labels with support modes. Returns bounding boxes, missing labels and usable asset IDs. "
                   "BEHAVIOR IDs are registered automatically for native scene rendering and execution.",
    "artifact_read": "Read a bounded base64 chunk of a generated artifact by ID. USD/spec files remain internal because they contain dependency paths.",
    "demo_presets": "List locally available named wall and floor presets, including factory and home materials.",
    "demo_factory_layout": "Prepare the verified Quanta tray workcell using approved factory assets. Returns a complete layout for isaac.scene.build and the selected appearance names.",
    "demo_export_video": "Export a complete MP4 from a stopped, successful Quanta tray-pickup or drawer-transfer "
        "recording in the active Skill runtime. For drawer videos choose operation_detail for timed closeups or "
        "overview for wide views of the route; finishes follow the executed scene. Returns the video path, artifact "
        "ID and drawer chapter timing.",
    "train_franka": "Collect Franka contact pick/place demonstrations, train BC and PPO, evaluate both on identical unseen workcells, and deliver the dataset, two checkpoints and a report. Defaults to 20 successes. Allow up to 2400 seconds.",
}


def output_schema(operation):
    artifact = obj({"artifact_id": REF, "role": {"enum": ["image", "summary", "video"]},
                    "size_bytes": {"type": "integer", "minimum": 0},
                    "sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"}})
    if operation in REAL2SIM_TOOLS or operation == "asset_texture":
        return action_output(operation, obj, artifact, ASSET_ID)
    if operation == "photo_match":
        return obj({"image": {"type": "string"}, "objects": {"type": "array", "items": {"type": "object"}},
                    "missing_labels": {"type": "array", "items": {"type": "string"}},
                    "report_path": {"type": "string"}, "preview_path": {"type": ["string", "null"]},
                    "artifacts": {"type": "array", "items": artifact}})
    if operation == "contact_workcell":
        roles = {**artifact["properties"], "role": {"enum": ["summary", "trace"]}}
        return obj({"run_id": REF, "robot": {"enum": list(CONTACT_MODELS)}, "task": {"enum": list(CONTACT_TASKS)},
                    "passed": {"type": "boolean"}, "measurements": {"type": "object"},
                    "artifacts": {"type": "array", "items": obj(roles), "minItems": 2, "maxItems": 2}})
    if operation == "sample_workcell":
        slot = obj({"id": ID, "asset_id": ASSET_ID, "label": TEXT, "support_id": ID,
                    "min_position_m": VECTOR, "max_position_m": VECTOR, "yaw_deg": ENTITY["properties"]["yaw_deg"]})
        return obj({"variant": VARIANT, "style": STYLE,
                    "slots": {"type": "array", "items": slot, "minItems": 5, "maxItems": 5}})
    if operation == "quanta_drawer_route":
        return obj({"scene_id": REF, "status": {"enum": ["ready", "scene_not_ready", "accepted", "rejected"]},
                    "geometry": {"type": "object"}, "reason": {"type": "string"}, "route_xy_m": ROUTE_XY,
                    "length_m": {"type": "number"}, "doorway_sequence": {"type": "array"}},
                   ["scene_id", "status"])
    if operation == "train_franka":
        count = {"type": "integer", "minimum": 0}
        roles = {**artifact["properties"], "role": {"enum": list(TRAINING_FILES)}}
        return obj({
            **{f"{role}_path": {"type": "string"} for role in TRAINING_FILES},
            **dict.fromkeys(("demonstrations", "attempts", "transitions", "bc_successes", "ppo_successes",
                             "evaluation_episodes", "ppo_steps"), count),
            "artifacts": {"type": "array", "items": obj(roles), "minItems": 4, "maxItems": 4},
        })
    if operation == "artifact_read":
        return obj({"artifact_id": REF, "offset": {"type": "integer"}, "total_bytes": {"type": "integer"},
                    "eof": {"type": "boolean"}, "base64": {"type": "string", "maxLength": 87384}})
    if operation == "demo_presets":
        preset = obj({"id": TEXT, "description": TEXT, "family": {"enum": ["industrial", "home"]},
                      "available": {"type": "boolean"}})
        return obj({"walls": {"type": "array", "items": preset}, "floors": {"type": "array", "items": preset},
                    "default_wall": APPEARANCE["wall_preset"], "default_floor": APPEARANCE["floor_preset"]})
    if operation == "demo_factory_layout":
        return obj({"layout": LAYOUT, **APPEARANCE})
    if operation == "demo_export_video":
        fields = {"scene_id": REF, "recording_id": SCHEMAS[operation]["properties"]["recording_id"],
                    "video_path": {"type": "string"}, "duration_seconds": {"type": "number", "exclusiveMinimum": 0},
                    "artifacts": {"type": "array", "items": artifact, "minItems": 1}}
        chapter = obj({"name": {"type": "string"}, "start_s": {"type": "number", "minimum": 0},
                       "playback_rate": {"enum": [1, 2]}})
        return obj({**fields, "wall_preset": STYLE["properties"]["wall_preset"],
                    "floor_preset": STYLE["properties"]["floor_preset"], "camera_profile": DRAWER_CAMERA,
                    "source_invocation_id": {"type": "string"}, "source_trace_sha256": artifact["properties"]["sha256"],
                    "on_frame_text": {"const": False},
                    "chapters": {"type": "array", "items": chapter, "minItems": 1}}, list(fields))
    if operation == "asset_search":
        asset = obj({"asset_id": ASSET_ID, "label": TEXT, "tags": {"type": "array", "items": TEXT},
                     "metadata": obj({"size_m": SIZE, "bottom_z_m": NUMBER, "support_height_m": NUMBER}, []),
                     "canonical_class": TEXT, "subtype": TEXT, "source": TEXT,
                     "front_axis": {"enum": ["+X", "-X", "+Y", "-Y", "unknown", "not_applicable"]},
                     "support_mode": {"enum": ["floor", "surface", "ceiling", "wall", "free", "unknown"]},
                     "placement_supported": {"type": "boolean"},
                     "provenance": obj({"source_asset_id": TEXT, "license_status": TEXT,
                                        "allowed_use_scope": TEXT, "attribution": {"type": "string", "maxLength": 2000}})})
        return obj({"assets": {"type": "array", "items": asset, "maxItems": 20},
                    "registry_scope": {"const": "operator_approved_catalogs"}})
    if operation == "scene_inspect":
        props = {"scene_id": REF, "parent_scene_id": {"anyOf": [REF, {"type": "null"}]}, "layout": INSPECT_LAYOUT,
                 "pending_ids": {"type": "array", "items": ID}, "delivery_scope": {"const": "review_scene"}}
        bound_vector = {**VECTOR, "items": {"type": "number"}}
        return obj({**props, "appearance_variant": APPEARANCE_VARIANT,
                    "entity_bounds_m": {"type": "object", "propertyNames": ID,
                                        "additionalProperties": obj({"min": bound_vector, "max": bound_vector})}}, list(props))
    properties = {"scene_id": REF, "artifacts": {"type": "array", "items": artifact},
                  "delivery_scope": {"const": "review_scene"}}
    if operation == "scene_validate":
        properties["checks"] = obj({"dependencies": {"enum": ["pass", "warn", "fail", "pending"]},
                                    "support": {"enum": ["pass", "warn", "fail", "pending"]},
                                    "physics": {"const": "not_run"}, "reachability": {"const": "not_run"}})
    if operation == "scene_solve":
        properties["placement"] = SOLVE
    if operation == "scene_restyle":
        properties["appearance_variant"] = APPEARANCE_VARIANT
    if operation == "scene_render":
        properties["preview_path"] = {"type": "string"}
        return obj(properties, [key for key in properties if key != "preview_path"])
    return obj(properties)


def validate(operation, arguments):
    import json
    json.dumps(arguments, allow_nan=False)
    Draft202012Validator(SCHEMAS[operation]).validate(arguments)


def tool_specs(*, include_demo=False, include_training=False, include_quanta_route=False, include_contact=False,
               include_photo=False, include_real2sim=False, real2sim_models=()):
    real2sim = {**REAL2SIM_TOOLS, "asset_texture": TEXTURE}
    public_ids = {**DEMO_OPERATIONS, **TRAINING_OPERATIONS, "sample_workcell": VARIANT_TOOL,
                  "quanta_drawer_route": "a42.quanta.inspect_drawer_route", "contact_workcell": CONTACT_TOOL}
    public_ids.update({op: details[0] for op, details in real2sim.items()})
    descriptions = {**DESCRIPTIONS, **{op: details[1] for op, details in real2sim.items()}}
    return [{"tool_id": public_ids.get(op, "isaac." + op.replace("_", ".", 1)), "implementation_id": IMPLEMENTATION,
             "endpoint_id": ENDPOINT, "operation": op, "semantics": "query" if op in QUERIES else "action",
             "description": descriptions[op], "input_schema": schema, "output_schema": output_schema(op),
             "readiness": []} for op, schema in SCHEMAS.items()
            if (include_demo or op not in DEMO_OPERATIONS) and (include_training or op not in TRAINING_OPERATIONS)
            and (include_quanta_route or op != "quanta_drawer_route")
            and (include_contact or op != "contact_workcell")
            and (include_photo or op != "photo_match")
            and (include_real2sim or op not in real2sim)
            and (op not in MODEL_JOBS or MODEL_JOBS[op] in real2sim_models)]
