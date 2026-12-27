"""Opt-in CLI contract shared by the launcher and the native Kit process."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def add_options(parser):
    parser.add_argument("--enable-r1pro-rsi", action="store_true")
    parser.add_argument("--composable-mode", action="store_true")
    parser.add_argument("--enable-pipergo2", action="store_true")
    parser.add_argument("--pipergo2-central-demo", action="store_true")
    parser.add_argument("--patrol-priority", help="Comma-separated shift rotation priority")
    parser.add_argument("--dispatch-seed", type=int, help="Seed for the composable patrol rotation")
    parser.add_argument("--initial-patrol-counts", help="JSON object of previous shift patrol counts")
    parser.add_argument("--rsi-memory", type=Path)
    parser.add_argument("--rsi-episode")
    parser.add_argument("--inspect-seed", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rsi-env", type=Path)
    group.add_argument("--paos-config", type=Path, help="Use the local PhyAgentOS dispatch service")
    group.add_argument("--rsi-offline-policy", action="store_true")
    parser.add_argument("--skip-entry-camera-review", action="store_true")


def options(args):
    composable = getattr(args,"composable_mode",False)
    pipergo2 = getattr(args, "enable_pipergo2", False)
    central = getattr(args, "pipergo2_central_demo", False)
    paos_config = getattr(args, "paos_config", None)
    if paos_config and not (args.enable_r1pro_rsi and composable):
        raise ValueError("--paos-config requires --enable-r1pro-rsi --composable-mode")
    if central and not (args.enable_r1pro_rsi and composable and pipergo2):
        raise ValueError("--pipergo2-central-demo requires --enable-r1pro-rsi --composable-mode --enable-pipergo2")
    if central and args.mode == "tail119":
        raise ValueError("--pipergo2-central-demo requires continuous discovery and cannot restore tail119")
    if pipergo2 and not (args.enable_r1pro_rsi and composable):
        raise ValueError("--enable-pipergo2 requires --enable-r1pro-rsi --composable-mode")
    if pipergo2 and args.mode == "tail119":
        raise ValueError("The tail119 seed loader cannot restore the PiperGo2 articulation and four free parts")
    priority,counts = getattr(args,"patrol_priority",None),getattr(args,"initial_patrol_counts",None)
    seed = getattr(args,"dispatch_seed",None)
    if priority is not None and seed is not None:
        raise ValueError("Use either --patrol-priority or --dispatch-seed")
    if (composable and not args.enable_r1pro_rsi) or (not composable and any(v is not None for v in (priority,counts,seed))):
        raise ValueError("Composable workload options require --enable-r1pro-rsi --composable-mode")
    if composable:
        if __package__:
            from .composable_scheduler import workload
        else:
            from composable_scheduler import workload
        workload(priority,counts,seed,enable_pipergo2=pipergo2,central_demo=central)
        if args.inspect_seed is not None:
            raise ValueError("Use --patrol-priority or --dispatch-seed for a composable patrol rotation")
    if not args.enable_r1pro_rsi:
        if args.through_action == 2 or args.inspect_seed is not None or any((args.rsi_memory, args.rsi_episode, args.rsi_env, args.rsi_offline_policy, args.skip_entry_camera_review)):
            raise ValueError("RSI options require --enable-r1pro-rsi")
        return []
    effective_through = 121 if args.mode != "workflow" else args.through_action
    tail = args.mode == "tail119" and composable and effective_through == 121 and getattr(args, "seed_run", None) is not None
    if (effective_through not in ((2,4,12,121) if composable else (2,12)) or (args.mode != "workflow" and not tail) or args.skip_dog
            or args.agent_plan or args.agent_env):
        raise ValueError("R1Pro RSI requires a supported continuous workflow cutoff and its own decision provider")
    if not args.rsi_memory or not args.rsi_episode or not (args.rsi_env or args.rsi_offline_policy or paos_config):
        raise ValueError("Specify --rsi-memory, --rsi-episode and a decision provider")
    memory = args.rsi_memory.resolve()
    if ROOT not in memory.parents:
        raise ValueError("RSI memory must stay inside the current workspace")
    if paos_config:
        if __package__:
            from .paos_policy import read_config
        else:
            from paos_policy import read_config
        read_config(paos_config)
        provider = ["--paos-config", str(paos_config.resolve(strict=True))]
    elif args.rsi_env:
        provider = ["--rsi-env", str(args.rsi_env.resolve(strict=True))]
    else:
        provider = ["--rsi-offline-policy"]
    return ["--enable-r1pro-rsi", "--rsi-memory", str(memory), "--rsi-episode", args.rsi_episode,
            *provider,
            *(["--composable-mode"] if composable else []),
            *(["--patrol-priority",priority] if priority is not None else []),
            *(["--dispatch-seed",str(seed)] if seed is not None else []),
            *(["--initial-patrol-counts",counts] if counts is not None else []),
            *(["--inspect-seed",str(args.inspect_seed)] if args.inspect_seed is not None else []),
            *(["--skip-entry-camera-review"] if args.skip_entry_camera_review else []),
            *(["--enable-pipergo2"] if pipergo2 else []),
            *(["--pipergo2-central-demo"] if central else [])]
