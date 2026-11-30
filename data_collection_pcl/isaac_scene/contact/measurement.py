"""Read specific actor-pair contacts from the CUDA PhysX solver."""

import numpy as np


class PairContacts:
    def __init__(self, stage, actor, fingers, *, support=None, point_data=False, simulation=None):
        from omni.physics import tensors
        from pxr import Usd, UsdPhysics

        groups = []
        links = [prim for prim in stage.Traverse(Usd.TraverseInstanceProxies())
                 if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        for group in fingers:
            groups.append([str(prim.GetPath()) for prim in links if prim.GetName() in group])
        if support is not None:
            shapes = set()
            for prim in Usd.PrimRange(stage.GetPrimAtPath(support), Usd.TraverseInstanceProxies()):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                    continue
                actor_prim = prim
                while actor_prim and not actor_prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    actor_prim = actor_prim.GetParent()
                shapes.add(str((actor_prim if actor_prim else prim).GetPath()))
            groups.append(sorted(shapes))
        if not all(groups):
            raise RuntimeError(f"Missing live contact actors for {actor}: {groups}")

        paths = [path for group in groups for path in group]
        ends = np.cumsum([0, *(len(group) for group in groups)])
        self.groups = [slice(start, end) for start, end in zip(ends[:-1], ends[1:])]
        self.simulation = simulation if simulation is not None else tensors.create_simulation_view("torch")
        self.simulation.set_subspace_roots("/")
        self.view = self.simulation.create_rigid_contact_view(
            actor, filter_patterns=paths, max_contact_data_count=32 * len(paths) if point_data else 0,
        )
        if self.view.sensor_count != 1 or self.view.filter_count != len(paths):
            raise RuntimeError(f"Cannot establish PhysX contact pairs for {actor}")

    def impulses(self):
        forces = self.view.get_contact_force_matrix(1.)[0].cpu().numpy()
        per_pair = np.linalg.norm(forces, axis=-1)
        return np.array([per_pair[group].sum() for group in self.groups])

    def impulses_at_height(self, low, high):
        magnitudes, points, _, _, counts, starts = self.view.get_contact_data(1.)
        magnitudes = magnitudes[:, 0].cpu().numpy()
        within = ((points[:, 2] >= low) & (points[:, 2] <= high)).cpu().numpy()
        counts, starts = counts[0].cpu().numpy(), starts[0].cpu().numpy()
        per_pair = []
        for start, count in zip(starts, counts):
            region = slice(start, start + count)
            per_pair.append(np.abs(magnitudes[region][within[region]]).sum())
        per_pair = np.asarray(per_pair)
        return np.array([per_pair[group].sum() for group in self.groups])
