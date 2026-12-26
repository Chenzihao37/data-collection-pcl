"""Shared task boundaries and state effects of the certified A42 workflow."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    key: str
    name: str
    first_action: int
    last_action: int
    entry_state: dict
    completion_state: dict

    @property
    def choice(self):
        return dict(task_id=self.key, name=self.name)


TASKS = (
    Task('inspect', '巡检放行', 1, 2,
         dict(corridor_released=False, cart_location='origin'), dict(corridor_released=True)),
    Task('feed_material', '原料搬运', 3, 11,
         dict(corridor_released=True, cart_location='origin', tray_owner='cart', tray_contents='raw_parts'),
         dict(tray_owner='work', tray_contents='raw_parts')),
    Task('assemble', '装配', 12, 114,
         dict(tray_owner='work', tray_contents='raw_parts', workcell_entry_passed=False),
         dict(tray_owner='work', tray_contents='finished_product', workcell_verified=True)),
    Task('reload_product', '成品回装', 115, 118,
         dict(tray_owner='work', tray_contents='finished_product'),
         dict(tray_owner='cart', tray_contents='finished_product', assembly_quanta_yielded=True)),
    Task('deliver_product', '成品交付', 119, 121,
         dict(tray_owner='cart', tray_contents='finished_product', assembly_quanta_yielded=True),
         dict(tray_owner='receiving_stand', tray_contents='finished_product', delivered=True)),
)


def workpiece_tasks():
    tasks = []
    previous = 'base_6_visual_support'
    locked = ['base_6']
    for index, part in enumerate((3, 2, 1, 0)):
        first = 24 + 21 * index
        prefix = f'assemble_{index:02d}_part_{part}'
        lifted = f'{prefix}_lift'
        inserted = f'{prefix}_insert_09'
        parked = f'{prefix}_park'
        locked = [*locked, prefix]
        tasks.extend((
            Task(f'pick_part_{part}', f'工件{part}取件', first, first + 4,
                 dict(last_workcell_skill=previous, base_support='active'),
                 dict(last_workcell_skill=lifted)),
            Task(f'insert_part_{part}', f'工件{part}转运与插接', first + 5, first + 17,
                 dict(last_workcell_skill=lifted), dict(last_workcell_skill=inserted)),
            Task(f'lock_part_{part}', f'工件{part}锁定与撤离', first + 18, first + 20,
                 dict(last_workcell_skill=inserted), dict(last_workcell_skill=parked, locked_parts=locked)),
        ))
        previous = parked
    return tuple(tasks)


DETAILED_TASKS = (
    TASKS[0],
    Task('dock_material', '来料小车进站与确认', 3, 4,
         dict(corridor_released=True, cart_location='origin', tray_contents='raw_parts'),
         dict(cart_location='inbound_dock', tray_owner='cart')),
    Task('align_raw_pickup', '上料机器人接近与对位', 5, 8,
         dict(cart_location='inbound_dock', tray_owner='cart', raw_pickup_checked=False),
         dict(cart_location='inbound_dock', tray_owner='cart')),
    Task('pick_raw', '核对并取原料盘', 9, 10,
         dict(cart_location='inbound_dock', tray_owner='cart', raw_pickup_checked=False),
         dict(raw_pickup_checked=True, tray_owner='assembly_quanta')),
    Task('handoff_workcell', '原料上台与装配入口检查', 11, 12,
         dict(tray_owner='assembly_quanta', tray_contents='raw_parts'),
         dict(tray_owner='work', workcell_entry_passed=True)),
    Task('pick_base', '底座取件', 13, 17,
         dict(workcell_entry_passed=True, last_workcell_skill=None), dict(last_workcell_skill='base_6_lift')),
    Task('support_base', '底座落位与支撑', 18, 23,
         dict(last_workcell_skill='base_6_lift'),
         dict(last_workcell_skill='base_6_visual_support', base_support='active', locked_parts=['base_6'])),
    *workpiece_tasks(),
    Task('return_arms', '释放支撑与双臂回位', 108, 112,
         dict(last_workcell_skill='assemble_03_part_0_park', base_support='active'),
         dict(base_support='released', arms_home=['franka_left', 'franka_right'])),
    Task('verify_product', '装配终检与成品确认', 113, 114,
         dict(arms_home=['franka_left', 'franka_right'], tray_contents='raw_parts'),
         dict(workcell_verified=True, tray_owner='work', tray_contents='finished_product')),
    Task('pick_product', '出料准备与成品取盘', 115, 117,
         dict(tray_owner='work', tray_contents='finished_product'),
         dict(delivery_conditions_checked=True, product_pickup_checked=True, tray_owner='assembly_quanta')),
    Task('load_product', '成品回装与让行', 118, 118,
         dict(tray_owner='assembly_quanta', tray_contents='finished_product'),
         dict(tray_owner='cart', assembly_quanta_yielded=True)),
    Task('transport_product', '成品北运与接收准备', 119, 119,
         dict(tray_owner='cart', cart_location='inbound_dock', assembly_quanta_yielded=True),
         dict(tray_owner='cart', cart_location='receiving_dock', receiver_ready=True)),
    Task('unload_product', '接盘与接收台落位', 120, 121,
         dict(tray_owner='cart', cart_location='receiving_dock', receiver_ready=True),
         dict(tray_owner='receiving_stand', tray_contents='finished_product', delivered=True)),
)


# Effects describe the task state confirmed by a successful native receipt.
# They never execute a move or modify the recording.
LOGISTICS_EFFECTS = {
    2: {'corridor_released': True},
    3: {'cart_location': 'inbound_dock'},
    9: {'raw_pickup_checked': True},
    10: {'tray_owner': 'assembly_quanta'},
    11: {'tray_owner': 'work'},
    12: {'workcell_entry_passed': True},
    114: {'tray_contents': 'finished_product'},
    115: {'delivery_conditions_checked': True},
    116: {'product_pickup_checked': True},
    117: {'tray_owner': 'assembly_quanta'},
    118: {'tray_owner': 'cart', 'assembly_quanta_yielded': True},
    119: {'cart_location': 'receiving_dock', 'receiver_ready': True},
    120: {'tray_owner': 'receiver_quanta'},
    121: {'tray_owner': 'receiving_stand', 'delivered': True},
}


def initial_context():
    scene = dict(cart_location='origin', tray_owner='cart', tray_contents='raw_parts',
                 corridor_released=False, raw_pickup_checked=False, workcell_entry_passed=False,
                 last_workcell_skill=None, locked_parts=[], base_support='inactive',
                 arms_home=[], workcell_verified=False, delivery_conditions_checked=False,
                 product_pickup_checked=False, assembly_quanta_yielded=False, receiver_ready=False,
                 delivered=False)
    return dict(ready=True, last_receipt=None, scene_state=scene, last_changes={})


def apply_receipt(scene, row, stage):
    if row['status'] != 'passed':
        raise ValueError('Only a passed execution receipt can change the scene')
    updated = dict(scene, **LOGISTICS_EFFECTS.get(row['id'], {}))
    if stage == 'assembly':
        skill = row['label'].removeprefix('A42: ')
        updated['last_workcell_skill'] = skill
        if skill.endswith('_release_and_lock'):
            updated['locked_parts'] = [*scene['locked_parts'], skill.removesuffix('_release_and_lock')]
        if skill == 'base_6_visual_support':
            updated['base_support'] = 'active'
        elif skill == 'base_6_visual_support_open':
            updated['base_support'] = 'released'
        elif skill.startswith('beam_assisted_return_home_'):
            updated['arms_home'] = [*scene['arms_home'], skill.removeprefix('beam_assisted_return_home_')]
        elif skill == 'beam_assisted_final_verification':
            updated['workcell_verified'] = True
    return updated
