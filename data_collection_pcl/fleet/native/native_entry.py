"""Compose Gate 2 in process around the hash-checked recovery entry."""

import argparse
import datetime
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from . import tail_routes
else:
    import tail_routes

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
BINDINGS = WORKSPACE / "local"
BASELINE = (BINDINGS / "baseline").resolve(strict=True)
OUTPUTS = WORKSPACE / "evidence"
RUNS = WORKSPACE / "runs"
PORT = Path("/home/user/work/_t1_assembly_porting_20261027")
PROJECT = PORT / "end_to_end/transport_working"
INTEGRATION = PORT / "end_to_end/integration"
CERT = OUTPUTS / "gate1_geometry_certificate.json"
POST_CERT = OUTPUTS / "gate3_post_geometry_certificate.json"


def approved_post_geometry():
    cert = json.loads(POST_CERT.read_bytes())
    if (cert.get("status") != "CERTIFIED_POST_PARAMETERS" or cert.get("passed") is not True
            or not cert.get("gates") or not all(value is True for value in cert["gates"].values())
            or cert["screening_source_sha256"] != hashlib.sha256((ROOT/"screen_post_geometry.py").read_bytes()).hexdigest()
            or cert["gate1_sha256"] != hashlib.sha256(CERT.read_bytes()).hexdigest()):
        raise ValueError("Invalid Gate 3 post geometry certificate")
    p = cert["parameters"]
    clearances = cert["clearances"]
    seating = [clearances["cart_reload"], clearances["north_pick"], clearances["north_unload"]["stand_placement"]]
    if (not clearances["work_pick"]["cart"]["passed"]
            or not all(math.isfinite(row["signed_board_to_support_gap_mm"]) and row["signed_board_to_support_gap_mm"] >= 0 for row in seating)
            or clearances["north_turn_continuous"]["rigid_continuous_lower_bound_mm"] <= 0):
        raise ValueError("Missing verified Gate 3 support gap or stationary-cart clearance")
    trial = next(t for t in cert["berth_candidates"] if t["y_finish"]==p["cart_end_xy"][1])
    if (trial["raised_approach"]["corrected_continuous_lower_bound_mm"]<=0
            or p["cart_end_xy"] != [1.48,5.65] or p["cart_end_xy"] != approved_geometry()["certified_parameters"]["cart_end_xy"]
            or abs(p["pickup_y"]-6.55) > 1e-10
            or abs(p["stand_y"]-6.65) > 1e-5 or p["center_to_deck_edge_mm"] < 450 or p["yield_xy_yaw"] != [-.36,1.58,0.] or p["y_clear"] != 2.8
            or p["cart_dock_xy"] != [1.48,-1.25] or p["clearing_xy_yaw"] != [1.48,-.30,-math.pi/2]
            or p["finished_wait_xy"] != [1.48,7.] or p["finished_lift_joint_m"] != .46
            or p["stand_registration_allowance_mm"] != .8):
        raise ValueError("Gate 3 geometry differs from issued post route")
    screen = cert["tail_screen"]
    for key,path in (("screening_source_sha256", ROOT/"screen_tail_variants.py"),
                     ("route_source_sha256", Path(tail_routes.__file__))):
        if screen[key] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Gate 3 tail screening source changed")
    for end, pose in tail_routes.TARGETS.items():
        expected = dict(xy_yaw=list(pose),trigger_y=tail_routes.TRIGGERS[end],
                        waypoints=[list(v) for v in tail_routes.route(end)])
        if p["tail_ends"][end] != expected or not screen["variants"][end]["passed"]:
            raise ValueError("Gate 3 tail route differs from issued " + end)
    shelf = screen["variants"]["shelf"]
    future = next(r for r in shelf["trigger_trials"] if r["trigger_y"]==tail_routes.TRIGGERS["shelf"])
    if (not future["all_future_passed"] or future["corrected_lower_bound_mm"] < 80
            or shelf["route"]["corrected_lower_bound_mm"] < 80 or shelf["center_error_px"] > 1
            or any(not r["passed"] or r["min_mm"] < 100 for r in shelf["endpoint"].values())
            or not screen["finished_prepare"]["passed"] or screen["finished_prepare"]["minimum_dock_center_separation_m"]<=1.2
            or p["finished_wait_y_interval_m"] != [tail_routes.WAIT_MIN,tail_routes.WAIT_MAX]):
        raise ValueError("Tail or receiver clearance below its issued margin")
    return cert


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError("Native entry binding changed: " + old[:100])
    return source.replace(old, new, 1)


def verify_baseline():
    """Verify the sealed baseline with the archive's actual evidence root."""
    verifier = BASELINE / "recovery_preflight.py"
    guard_check = "tree=ast.parse(guard_path.read_text())"

    def archive_guard_source(guard_path):
        return replace_once(guard_path.read_text(), "Path(workspace).resolve()/'evidence'",
                            "(Path(workspace)/'evidence').resolve()")

    source = replace_once(verifier.read_text(), guard_check,
                          "tree=ast.parse(archive_guard_source(guard_path))")
    namespace = {"__name__": "_a42_baseline_verifier", "archive_guard_source": archive_guard_source}
    exec(compile(source, str(verifier), "exec"), namespace)
    result = namespace["verify"](BASELINE)
    result["archived_evidence_root_resolved"] = str(Path(result["persistent_output_root"]).resolve())
    return result


def bind_factory_cache(adapter, output):
    """All implicit and explicit guard reads must target this run's own cache."""
    expected = output / "factory_environment07.json"
    if expected.resolve() != expected or output.parent != OUTPUTS:
        raise ValueError(f"Unexpected factory cache location {expected}")

    def cache_path(workspace, explicit=None):
        if explicit is not None and Path(explicit).resolve() != expected:
            raise ValueError(f"Unexpected factory cache override {explicit}")
        return expected

    adapter._cache_path = cache_path


def approved_geometry():
    cert = json.loads(CERT.read_bytes())
    params = cert.get("certified_parameters") or {}
    lock = dict(cart_start_xy=[1.48,-4.65], cart_dock_xy=[1.48,-1.25], cart_end_xy=[1.48,5.65],
                assembly_initial_xy_yaw=[-.22,1.48,0.], pickup_xy_yaw=[1.48,-.30,-math.pi/2],
                table_standoff_xy_yaw=[-.36000005125999435,1.22,-math.pi/2],
                parts_park_xy_yaw=[4.65,-4.8,-math.pi/2])
    source_hash = hashlib.sha256((ROOT/"screen_single_robot_noreverse.py").read_bytes()).hexdigest()
    if (cert["status"] != "CERTIFIED_PARAMETERS" or cert["passed"] is not True
            or cert["gates"].get("cart_cad_continuous_tracking") is not True
            or not all(value is True for value in cert["gates"].values())
            or cert["input_geometry"]["screening_source_sha256"] != source_hash
            or any(math.dist(params[k], v) > 1e-12 for k,v in lock.items())
            or any(params[k] != math.pi/2 for k in ("cart_initial_yaw","cart_dock_yaw"))):
        raise RuntimeError("Gate 2 requires the certified, locked geometry and its matching screen")
    return cert


def seed_local_cooking_cache(output):
    # The SDK looks up entries by asset content. Copy the three closed data
    # files, never the R15 lock or its paths. The current world still publishes
    # its own USD and factory mesh inventory before its single reset.
    original = BASELINE/"runs/R15_full_20261116_01/kit_runtime/cache/DerivedDataCache"
    names = ("cacheindex.dat", "largecachedata_0", "smallcachedata_0")
    if not all((original/name).is_file() for name in names):
        return dict(seeded=False)
    destination = output/"kit_runtime/cache/DerivedDataCache"
    destination.mkdir(parents=True, exist_ok=False)
    receipts = {}
    for name in names:
        path = destination/name
        shutil.copyfile(original/name, path)
        with path.open("rb") as copy, (original/name).open("rb") as source:
            digest = hashlib.file_digest(copy, "sha256").hexdigest()
            if digest != hashlib.file_digest(source, "sha256").hexdigest():
                raise RuntimeError("Native SDK cooking cache copy differs from source")
        receipts[name] = digest
    return dict(seeded=True, source=str(original), initial_copy_sha256=receipts)


def configure_inference_loading(report):
    import inspect
    import textwrap
    import torch
    if torch.cuda.is_available():
        return
    from internutopia_extension.controllers import aliengo_move_by_speed_controller as controller
    path = Path(controller.__file__).resolve()
    expected = PORT/"beam_runtime/internutopia_extension/controllers/aliengo_move_by_speed_controller.py"
    if path != expected or hashlib.sha256(path.read_bytes()).hexdigest() != "3907daedfe93cc995db7a11ec89bb406b50d31e5c15c783e5bdc181ea1e74a41":
        raise RuntimeError("Unexpected original Aliengo inference controller")
    # Its inference method already runs on CPU. Map just the temporary PPO
    # constructor and checkpoint tensors to that same device on CPU-only hosts.
    source = textwrap.dedent(inspect.getsource(controller.RLPolicy.load))
    source = replace_once(source, "device='cuda:0'", "device='cpu'")
    source = replace_once(source, "torch.load(path)", "torch.load(path, map_location='cpu')")
    namespace = dict(vars(controller))
    exec(compile(source, str(path), "exec"), namespace)
    controller.RLPolicy.load = namespace["load"]
    report["aliengo_inference"] = dict(weight_load_device="cpu", inference_device="cpu",
        adapted_loader_sha256=hashlib.sha256(source.encode()).hexdigest(), controller_file=str(path))


def host_source(source):
    source = replace_once(source, "initial_yaws={'aliengo': DOG_HEADING}",
                          "initial_yaws={'aliengo': DOG_HEADING, 'zm_robot': report['gate1_parameters']['cart_initial_yaw']}")
    return replace_once(source, "values = transform_config(values)", "values = transform_config(self, values)")


def factory_source(source):
    source = replace_once(source, "data=dict(schema='t1-static-factory-geometry.v1',",
                          "data=dict(payload_initialization=host.report['cart_initialization'],schema='t1-static-factory-geometry.v1',")
    source = replace_once(source, "actual_shelf='/World/Environment/Logistics/Storage/Rack2_Shelves/Shelf1'",
                          "initial_support='zmrobo', cart_base_at_spawn=host.report['cart_initialization']['base_world']")
    source = replace_once(source, "Actual shelf payload conflicts", "Cart-loaded payload conflicts")
    source = replace_once(source, "if hit and depth>1e-6:raise",
        "work_support=(host.report.get('post_initialization') is not None and name=='optical_board' and "
        "row['prim']=='/World/T1AssemblyPorting/StandardCell/Mat' and low[2]>=z[2]-.0005)\n"
        "                if hit and depth>1e-6 and not work_support:raise")
    source = source.replace("initial_support='zmrobo'", "initial_support=host.report['cart_initialization']['initial_owner']")
    return replace_once(source, "in real shelf screen", "in composed cart loading screen")


def geometry_source(source):
    return replace_once(source, "            else:hits.append(row)",
        "            elif inactive_deck_collider(host,rows[i],rows[j]):continue\n"
        "            elif accepted_work_support(host,rows[i],rows[j],boxes[[i,j]]):\n"
        "                report['registered_work_support_contacts']=report.get('registered_work_support_contacts',0)+1\n"
        "            else:hits.append(row)")


def views_source(source):
    # End with the original native clock, images and their digests. The next
    # gate owns the human review and permission to start assembly control.
    return replace_once(source, "    deadline=time.monotonic()+3600",
        "    if host.report['trajectory_revision']['through_action'] == 12: return ready\n"
        "    deadline=time.monotonic()+3600")


COMPONENTS = (
    ("_replacement_cell_host", PROJECT/"integrations/a42/cell_host.py", host_source),
    ("factory_cache07", BASELINE/"runtime/factory_cache07.py", factory_source),
    ("complete_transport_guard07", BASELINE/"runtime/complete_transport_guard07.py", geometry_source),
    ("gate2_shared_views", INTEGRATION/"shared_views.py", views_source),
)


def install_gate2_components(loader):
    from pre_assembly_geometry import accepted_work_support, inactive_deck_collider
    for module, path, transform in COMPONENTS[1:]:
        bound = loader(module, path, transform(path.read_text()))
        if module == "factory_cache07":
            bound.STATIC_ROOTS += ("/World/T1AssemblyPorting/StandardCell",)
        elif module == "complete_transport_guard07":
            bound.accepted_work_support = accepted_work_support
            bound.inactive_deck_collider = inactive_deck_collider


def compose():
    original = BASELINE / "bin/run_native.py"
    expected = (BINDINGS / "baseline_entry.sha256").read_text().strip()
    if hashlib.sha256(original.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Reviewed recovery entry changed")
    source = original.read_text()

    def bind(old, new):
        nonlocal source
        source = replace_once(source, old, new)

    bind("    args = parser.parse_args()",
         "    parser.add_argument('--through-action', type=int, choices=(2,4,7,12,121), default=12)\n"
         "    parser.add_argument('--mode', choices=('workflow','post','tail119'), default='workflow')\n"
         f"    parser.add_argument('--tail-end', choices={tail_routes.TAIL_ENDS!r}, default='stay')\n"
         "    parser.add_argument('--seed-run', type=Path)\n"
         "    parser.add_argument('--skip-dog', action='store_true')\n"
         "    scheduling = parser.add_mutually_exclusive_group()\n"
         "    scheduling.add_argument('--agent-plan', type=Path)\n"
         "    scheduling.add_argument('--agent-env', type=Path)\n"
         "    from r1pro_options import add_options, options\n"
         "    add_options(parser)\n"
         "    args = parser.parse_args()\n"
         "    options(args)\n"
         "    if args.pipergo2_central_demo and os.environ.get('A42_GPU_DYNAMICS', '0') != '0':\n"
         "        parser.error('--pipergo2-central-demo requires A42_GPU_DYNAMICS=0')\n"
         "    if args.mode != 'workflow': args.through_action = 121\n"
         "    if args.agent_plan:\n"
         "        from agent_schedule import load_plan, context as scheduling_context\n"
         "        args.agent_plan = args.agent_plan.resolve(strict=True)\n"
         "        load_plan(args.agent_plan, scheduling_context(args.mode,args.through_action,args.skip_dog,args.tail_end))\n"
         "    if args.agent_env:\n"
         "        from agent_schedule import provider_parameters, read_env\n"
         "        args.agent_env = args.agent_env.resolve(strict=True)\n"
         "        provider_parameters(read_env(args.agent_env, use_environment=False))\n"
         "    if args.through_action == 121 and args.skip_dog: parser.error('Full runs include both inspection actions')\n"
         "    if bool(args.seed_run) != (args.mode=='tail119'): parser.error('tail119 requires --seed-run')\n"
         "    if args.hz != 240 or args.clear_rack or args.startup_only: parser.error('Gate 2 requires a 240 Hz loaded-cart prefix')")
    bind("output = W / 'evidence/a42_recovery15_20261114' / args.name",
         f"output = Path({str(OUTPUTS)!r}) / args.name\n"
         "    if output.resolve() != output: raise ValueError('Run output crosses a symlink')")
    bind("    report['source_before'] = {str(p): sha(p) for p in protected}",
         f"    protected += sorted(Path({str(ROOT)!r}).glob('*.py')) + [Path({str(CERT)!r}),\n"
         "        PROJECT/'multi_robot_runtime.py', PROJECT/'native_navigation.py', PROJECT/'task_scene.py',\n"
         "        PROJECT/'quanta_stations.py', W/'end_to_end/integration/shared_views.py',\n"
         "        W/'end_to_end/integration/docking.py', W/'end_to_end/integration/assembly_loop.py']\n"
         f"    if args.through_action == 121: protected += [Path({str(POST_CERT)!r})]\n"
         "    from agent_schedule import source_paths\n"
         "    protected += source_paths()\n"
         "    if args.agent_plan: protected.append(args.agent_plan)\n"
         "    protected = list(dict.fromkeys(protected))\n"
         "    report['source_before'] = {str(p): sha(p) for p in protected}")
    bind("    from recovery_preflight import verify as verify_recovery\n"
         "    report['recovery_launch_qualification']=verify_recovery(RECOVERY_ROOT)",
         "    report['recovery_launch_qualification']=verify_baseline()\n"
         "    report['recovery_launch_qualification'].update(controller_or_motion_parameters_changed=True,\n"
         "        current_run_prevalidated=False, scope='Unchanged baseline dependency integrity')\n"
         "    report.pop('actual_shelf07_scope')\n"
         "    report.update(schema='a42.single-robot-pre-assembly.v2', physics_steps=0,\n"
         "        scope='Cart-loaded native raw payload and single assembly Quanta through bounded pre-assembly',\n"
         "        trajectory_revision=dict(mode=args.mode, tail_end=args.tail_end, through_action=args.through_action, skip_dog=args.skip_dog,\n"
         "        agent_plan=str(args.agent_plan) if args.agent_plan else None,\n"
         "        agent_env=str(args.agent_env) if args.agent_env else None,\n"
         "        warmup_steps=args.warmup_steps, forward_cart_governor=True, contact_force_grasp_validated=False))")
    bind("str(RECOVERY_ROOT/'runs'/(args.name+'.stdout.log.gz'))",
         f"str(Path({str(RUNS)!r})/(args.name+'.stdout.log.gz'))")
    # The isolated XDG directory is intentionally empty. Resolve the installed
    # SDK extension locally instead of depending on a previous user's Kit cache.
    bind("'--/app/settings/persistent=false'",
         "'--ext-folder', '/home/user/isaacsim-5.1.0/extsDeprecated', '--/UJITSO/datastore/allowHubDataStore=false', '--/app/settings/persistent=false'")
    bind("        cell = load('_replacement_cell_host', HERE / 'cell_host.py', host_source)",
         "        cell = load('_replacement_cell_host', HERE / 'cell_host.py', bind_gate2_host(host_source))")
    bind("        app, report['source_identity']",
         "        certificate = approved_geometry()\n"
         f"        report['gate1_geometry_sha256'] = sha(Path({str(CERT)!r}))\n"
         "        report['gate1_parameters'] = certificate['certified_parameters']\n"
         "        report['cart_reference_reset_base_z_m'] = certificate['opening_payload']['initial_cart_chassis_z_m']\n"
         "        report['sdk_collision_cache'] = seed_local_cooking_cache(output)\n"
         "        if args.through_action == 121:\n"
         "            from native_entry import approved_post_geometry, POST_CERT\n"
         "            report['gate3_geometry_sha256']=sha(POST_CERT); report['gate3_parameters']=approved_post_geometry()['parameters']\n"
         "            report.update(schema='a42.single-robot-gate3.v1',scope='Measured 240 Hz single-robot post' if args.mode=='post' else 'Full single-robot native assembly and delivery')\n"
         "        report['native_stage']='starting_kit'; save()\n"
         "        app, report['source_identity']")
    bind("        import carb\n", "        report['native_stage']='kit_started'; save()\n        import carb\n")
    bind("        report['cad_replacement']=bind_cad()",
         "        report['cad_replacement']=bind_cad()\n"
         "        if args.enable_r1pro_rsi:\n"
         "            from r1pro_native import prepare_r1pro, create_recorder\n"
         "            report['r1pro_rsi'] = dict(composable=args.composable_mode, enable_pipergo2=bool(args.enable_pipergo2), patrol_priority=args.patrol_priority, dispatch_seed=args.dispatch_seed, initial_patrol_counts=args.initial_patrol_counts, episode_id=args.rsi_episode, inspect_seed=args.inspect_seed, memory=str(args.rsi_memory.resolve()), env=str(args.rsi_env) if args.rsi_env else None, offline=args.rsi_offline_policy, skip_camera=args.skip_entry_camera_review or (args.rsi_offline_policy and os.environ.get('A42_GPU_DYNAMICS', '0') != '1'))\n"
         "            if args.paos_config: report['r1pro_rsi']['paos_config'] = str(args.paos_config.resolve())\n"
         "        if args.pipergo2_central_demo: report['r1pro_rsi']['central_demo'] = True\n"
         "        if args.enable_pipergo2:\n"
         "            from pipergo2_native import prepare_pipergo2, initialize_pipergo2, arm_pipergo2_runtime_audit\n"
         "        from single_robot_setup import set_layout, cart_initial_config, bind_payload, verify_reset_support\n"
         "        set_layout(certificate['certified_parameters'], report['cad_replacement'])\n"
         "        if args.mode == 'post':\n"
         "            from post_seed import load_seed\n"
         "            seed = report['post_initialization'] = load_seed()\n"
         "            report.update(assembly_is_preset=True, bounded_omitted_actions=list(range(1,115)))\n"
         "            set_layout(dict(certificate['certified_parameters'],cart_start_xy=certificate['certified_parameters']['cart_dock_xy'],\n"
         "                assembly_initial_xy_yaw=seed['assembly_xy_yaw']), report['cad_replacement'])\n"
         "        elif args.mode == 'tail119':\n"
         "            from post_seed import load_tail_seed, matrix7\n"
         "            import layout, quanta_stations\n"
         "            seed = report['tail_initialization'] = load_tail_seed(args.seed_run)\n"
         "            actors = seed['actors']\n"
         "            def xy_yaw(name):\n"
         "                m=matrix7(actors[name]['pose']); return [*m[:2,3],math.atan2(m[1,0],m[0,0])]\n"
         "            set_layout(dict(certificate['certified_parameters'],cart_start_xy=seed['cart_base'][:2],\n"
         "                assembly_initial_xy_yaw=xy_yaw('quanta_assembly')),report['cad_replacement'])\n"
         "            layout.FINISHED_STANDBY = [*xy_yaw('quanta_finished')[:2],layout.FINISHED_STANDBY[2]]\n"
         "            quanta_stations.STATIONS['finished']['yaw'] = xy_yaw('quanta_finished')[2]\n"
         "            layout.DOG_START = actors['aliengo']['pose'][:3]; layout.DOG_HEADING=xy_yaw('aliengo')[2]\n"
         "            report.update(assembly_is_preset=True,bounded_omitted_actions=list(range(1,119)),\n"
         "                scope='Native actions 119 to 121 from a measured assembled product')\n"
         "        install_gate2_components(load)")
    bind("report['original_assembly_preposition_omitted']=False", "report['original_assembly_preposition_omitted']=True")
    bind("            h.payload = carrier.PayloadScene(h, h.carrier)", "            bind_payload(h)")
    bind("            apply_layout(h)", "            apply_layout(h)\n"
         "            if args.enable_r1pro_rsi: prepare_r1pro(h)\n"
         "            if args.enable_pipergo2: prepare_pipergo2(h)\n"
         "            report.pop('actual_shelf_initialization')\n"
         "            report['selected_scene_layout']['raw_material_initial_support']=report['cart_initialization']['initial_owner']")
    bind("transform_config=Carrier.initial_config)", "transform_config=cart_initial_config)\n        host.gate1=certificate")
    bind("        import global_factory_guard\n", "        import global_factory_guard\n"
         "        bind_factory_cache(global_factory_guard, output)\n")
    bind("        host.payload.sync()\n", "        host.payload.sync()\n"
         "        if args.mode == 'post':\n"
         "            from post_seed import restore_station\n"
         "            restore_station(host)\n"
         "        elif args.mode != 'tail119': verify_reset_support(host)\n"
         "        save()\n")
    bind("        patrols=PatrolCoordinator(host)", "        patrols=PatrolCoordinator(host)\n"
         "        if args.mode=='tail119':\n"
         "            from post_seed import seed_tail_reset\n"
         "            seed_tail_reset(host,patrols)\n")
    bind("        host.initialize()\n",
         "        import faulthandler\n"
         "        configure_inference_loading(report)\n"
         "        report['initialization_stage07']='entering_single_native_reset'; save()\n"
         "        with (output/'reset_diagnostics.log').open('w') as reset_log:\n"
         "            faulthandler.dump_traceback_later(90, repeat=True, file=reset_log)\n"
         "            try: host.initialize()\n"
         "            finally: faulthandler.cancel_dump_traceback_later()\n"
         "        if args.enable_pipergo2: initialize_pipergo2(host)\n")
    bind("from direct_workflow import DirectWorkflow", "from motion_revision import RevisedWorkflow as DirectWorkflow")
    bind("Full new CAD shelf and forward delivery workflow", "Cart-loaded raw board and single assembly Quanta")
    bind("        from recording import A42Recorder", "        from pre_assembly_geometry import install_margins\n"
         "        install_margins(workflow)\n"
         "        if args.through_action == 121:\n"
         "            from post_assembly_audit import install_geometry\n"
         "            install_geometry(workflow)\n"
         "        from recording import A42Recorder")
    bind("        recorder=A42Recorder(host,host.payload,output)",
         "        if args.mode != 'workflow': report['station_mode']='pre_post'  # recorder labels the declared preset\n"
         "        recorder=create_recorder(host,A42Recorder,output) if args.enable_r1pro_rsi else A42Recorder(host,host.payload,output)")
    bind("'actual_shelf_probe_recording'", "'cart_loaded_pre_recording'")
    bind("        patrols.initialize()","        patrols.initialize()\n"
         "        if args.enable_pipergo2: arm_pipergo2_runtime_audit(host)\n"
         "        if args.pipergo2_central_demo:\n"
         "            from r1pro_native import start_central_session\n"
         "            start_central_session(workflow)\n"
         "        if args.mode=='tail119':\n"
         "            from post_seed import verify_tail_frame\n"
         "            verify_tail_frame(host,recorder)\n"
         "            workflow.audit.latch_dock()\n"
         "            workflow.audit.enter_parking('zm_robot'); workflow.audit.enter_parking('parts')\n")
    bind("        host.runtime.settle(args.warmup_steps)",
         "        if args.mode=='tail119': host.runtime.step(seed['lead_ticks']) if seed['lead_ticks'] else None\n"
         "        else: host.runtime.settle(args.warmup_steps)")
    first = source.index("        begin('full_pre')")
    last = source.index("    except BaseException as exc:", first)
    bind(source[first:last],
         "        if args.mode == 'workflow':\n"
         "            begin('pre_assembly'); report['status']='executing_pre'; save()\n"
         "            workflow.pre(skip_dog=args.skip_dog)\n"
         "            workflow.assert_revision_gates()\n"
         "        if args.through_action == 121:\n"
         "            begin(args.mode if args.mode!='workflow' else 'native_assembly_and_post')\n"
         "            workflow.execute_post(cold=args.mode!='workflow')\n"
         "        if workflow.agent_scheduler: workflow.agent_scheduler.assert_complete()\n"
         # A terminal camera capture can publish USD changes after the last world step.
         "        if args.enable_pipergo2: host.pipergo2_runtime_audit.check()\n"
         "        full=args.mode=='workflow' and args.through_action==121\n"
         "        report.update(status='passed',success=True,physics_steps=host.runtime.budget.steps,\n"
         "            simulated_seconds=host.runtime.budget.steps/args.hz,source_assembly_steps=host.task.step_counter,\n"
         "            full_workflow_validated=full,full_continuous_native_acceptance=full)\n"
         "        return 0\n\n")
    bind("    app = host = guard = recorder = None", "    app = host = guard = recorder = workflow = None")
    bind("    finally:\n        if diagnostic_archives",
         "    finally:\n"
         "        if getattr(workflow, '_composable_session', None):\n"
         "            try: workflow._composable_session.close(status='stopped')\n"
         "            except Exception as exc: report.update(session_close_error=str(exc),success=False,status='failed',full_workflow_validated=False)\n"
         "        if getattr(host, 'pipergo2_audit', None): host.pipergo2_audit.close()\n"
         "        if getattr(host, 'pipergo2_control_scope', None): host.pipergo2_control_scope.close()\n"
         "        if diagnostic_archives")
    bind("        if recorder:\n",
         "        if host and hasattr(host,'pre_assembly_audit'): host.pre_assembly_audit.close()\n        if recorder:\n")
    return source, original


def native_worker():
    sys.path[:0] = [str(ROOT), str(BINDINGS / "deps/site-packages"), str(BASELINE)]
    source, original = compose()
    namespace = dict(__name__="_a42_revised_native", __file__=str(original),
                     bind_factory_cache=bind_factory_cache, bind_gate2_host=host_source,
                     verify_baseline=verify_baseline,
                     approved_geometry=approved_geometry, install_gate2_components=install_gate2_components,
                     seed_local_cooking_cache=seed_local_cooking_cache, configure_inference_loading=configure_inference_loading)
    exec(compile(source, str(original), "exec"), namespace)
    return namespace["main"]()


def main():
    # Kit can exit the interpreter (or receive a native signal) before Python
    # finally runs. Preserve the last real checkpoint and re-hash in the parent.
    if sys.argv[1:2] == ["_kit_worker"]:
        del sys.argv[1]
        return native_worker()
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--name", required=True)
    args, _ = parser.parse_known_args()
    path = OUTPUTS / args.name / "report.json"
    if not args.name.replace("_", "").isalnum() or path.parent.exists() or path.parent.resolve() != path.parent:
        raise ValueError("A fresh workspace-local run is required")
    started = time.monotonic()
    result = subprocess.run([sys.executable, "-B", __file__, "_kit_worker", *sys.argv[1:]])
    if not path.is_file():
        return result.returncode or 1
    report = json.loads(path.read_bytes())
    if not report.get("completed") or result.returncode != 0 or not report.get("success"):
        report.update(status="failed", success=False, full_workflow_validated=False,full_continuous_native_acceptance=False)
        report.setdefault("error", "Native worker exited before a passing final report")
        if "source_after" not in report:
            report["source_after"] = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                      for p in report["source_before"]}
            report["protected_sources_unchanged"] = report["source_before"] == report["source_after"]
            differences = [p for p in report["source_before"] if report["source_before"][p] != report["source_after"][p]]
            (path.parent/"source_after.json").write_text(json.dumps(dict(
                passed=not differences, differences=differences, files_checked=len(report["source_after"]),
                measured_by="parent after native exit"), indent=2)+"\n")
            if report.get("native_stage") != "starting_kit":
                report["last_checkpoint_physics_steps"] = report.pop("physics_steps", None)
        report.setdefault("completed", datetime.datetime.now().astimezone().isoformat())
    if "post_verification" in report:
        verification = report["post_verification"]
        verification.update(protected_sources_unchanged=report.get("protected_sources_unchanged", False))
        verification["passed"] = bool(verification["passed"] and report["success"] and verification["protected_sources_unchanged"])
        (path.parent/"post_verification.json").write_text(json.dumps(verification, indent=2,allow_nan=False)+"\n")
    report.update(native_worker_returncode=result.returncode, elapsed_wall_seconds=time.monotonic()-started)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)
    return 0 if report["success"] and report.get("protected_sources_unchanged") else 1


if __name__ == "__main__":
    raise SystemExit(main())
