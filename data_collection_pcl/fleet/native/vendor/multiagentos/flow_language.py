"""Compile explicit sequence/parallel syntax; never infer robot/task ordering."""
from copy import deepcopy


def compile_flow(flow, *, exposed_tools=None, check_parallel_robots=False):
    actions, paths = [], {}
    allowed_tools = None if exposed_tools is None else set(exposed_tools)

    def add(tool, robot, package, args, incoming, path):
        if allowed_tools is not None and tool not in allowed_tools:
            raise ValueError(f"{path}: unexposed skill {tool}")
        if len(actions) >= 200:
            raise ValueError(f"{path}: flow exceeds action limit")
        aid = f'flow{len(actions)+1:03d}'
        actions.append(dict(action_id=aid, tool=tool, robot_ids=[robot], arguments=args,
            depends_on=list(dict.fromkeys(incoming)), work_package_id=package))
        paths[aid] = path
        return [aid]

    def visit(node, incoming, robot=None, package=None, path='flow', depth=0):
        if depth > 20:
            raise ValueError(f'{path}: flow exceeds depth/action limit')
        if not isinstance(node, dict):
            raise ValueError(f'{path}: expected a JSON object')
        robot = node.get('robot', robot)
        package = node.get('package', package)
        if robot is not None and (type(robot) is not int or robot < 1):
            raise ValueError(f'{path}: robot must be a positive integer')
        if package is not None and (not isinstance(package, str) or not package):
            raise ValueError(f'{path}: package must be a nonempty string')
        kinds = set(node) & {'sequence', 'parallel', 'skill', 'transfer'}
        if len(kinds) != 1:
            raise ValueError(f'{path}: use exactly one of sequence, parallel, skill, transfer')
        kind = next(iter(kinds))
        allowed = {kind, 'robot', 'package'}
        if kind == 'skill':
            allowed |= {'object', 'receptacle', 'max_steps', 'goal_threshold', 'move_magnitude'}
        if set(node) - allowed:
            raise ValueError(f'{path}: unsupported fields {sorted(set(node)-allowed)}; do not write action IDs or dependencies')
        if kind == 'transfer':
            item = node['transfer']
            if robot is None or package is None or not isinstance(item, dict):
                raise ValueError(f'{path}: transfer needs a robot, package, object and receptacle')
            if set(item) != {'object', 'receptacle'} or any(not isinstance(v, str) or not v.strip() for v in item.values()):
                raise ValueError(f'{path}: transfer must name exactly one object and one receptacle')
            if allowed_tools is not None and 'GoToObject' not in allowed_tools:
                raise ValueError(f'{path}: transfer requires GoToObject')
            first = add('PickupObject', robot, package, dict(object=item['object']), incoming, path)
            return add('PutObject', robot, package, dict(item), first, path)
        if kind == 'skill':
            if robot is None or package is None:
                raise ValueError(f'{path}: each skill needs inherited or explicit robot and package')
            if not isinstance(node['skill'], str):
                raise ValueError(f'{path}: skill must be a tool name')
            args = {k:deepcopy(v) for k,v in node.items() if k not in {'skill','robot','package'}}
            return add(node['skill'], robot, package, args, incoming, path)
        children = node[kind]
        if not isinstance(children, list) or not children:
            raise ValueError(f'{path}.{kind}: expected a nonempty list')
        frontier = list(incoming)
        endings = []
        parallel_robots = set()
        for i, child in enumerate(children):
            start = len(actions)
            output = visit(child, frontier if kind=='sequence' else incoming, robot, package,
                f'{path}.{kind}[{i}]', depth+1)
            if kind == 'sequence':
                frontier = output
            else:
                robots = {a['robot_ids'][0] for a in actions[start:]}
                if check_parallel_robots and robots & parallel_robots:
                    raise ValueError(f'{path}: a robot cannot be assigned to multiple parallel branches: {sorted(robots & parallel_robots)}')
                parallel_robots.update(robots)
                endings.extend(output)
        return frontier if kind=='sequence' else list(dict.fromkeys(endings))

    visit(flow, [])
    return actions, paths


FLOW_PROMPT = """You are MultiAgentOS's execution-flow planner. The coordination stage
has supplied robot assignments and work packages. Use the full task, live state
and that allocation to produce JSON with flow and optional rationale.

Use these node types:
1. {"sequence":[nodes]}: execute children in their written order.
2. {"parallel":[nodes]}: independent branches; ALL branches must finish before
   the containing node completes. The next sequence child waits for all branches.
3. {"skill":"PickupObject","object":"Cup","robot":1,"package":"wp1"}.
4. {"transfer":{"object":"Cup","receptacle":"CounterTop"},"robot":1,"package":"wp1"}:
   pick up exactly this object and put it exactly there. This does not open or
   close anything. If already holding the object, use PutObject instead.
Robot and package may be declared on a group and inherited by its children.
PutObject additionally needs receptacle. Use exposed skill names exactly.
Do NOT output action IDs, depends_on, Python, edit operations, or a second DAG.
Use sequence/parallel placement itself to express every ordering decision.

Keep every declared robot assignment. Select each object, operation and order.
The compiler supplies navigation for named interactions. It will not invent
opening, closing, handling, or a missing shared-resource ordering decision.
Preserve blueprint owners and ordering. Use separate eligible robots for useful
independent preparation. A sequence can switch robot or package per child.
Parallel branches must not contend for the same robot, tool or receptacle.
Prepare independently, then explicitly order shared-resource interactions.
Normally omit GoToObject: the framework adds navigation to named manipulation
targets. Use it explicitly if reaching a target is itself a task or trigger.
One robot holds only one item. Slicing requires holding Knife or ButterKnife;
slice the food without picking it up. Open a closed receptacle before putting items into it. Close
only after required loads. Include task cleanup and final verification ordering.
Respect per-robot capabilities and object affordances in the observation.
Use live holdings and completed goals during recovery. Do not replay a completed
transport. Schedule only affected remaining work; the runtime preserves frozen
branches. On initial planning when a configured disturbance must be reached,
emit the executable prefix ending at the actual trigger skill. Later cleanup,
joins, and final goals can be deferred to the recovery round. Read the exact
trigger tool and arguments; do not describe a trigger without a real skill node.
During recovery keep satisfied facts and resolve the remaining work.
On error, return the FULL corrected flow in the SAME format. Preserve unrelated
valid branches. Feedback paths identify locations in your previous flow.
"""
