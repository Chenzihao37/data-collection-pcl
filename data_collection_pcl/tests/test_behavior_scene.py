import json
import tempfile
import unittest
from pathlib import Path

from data_collection_pcl.behavior_scene import register_photo_candidates, selected_models, write_placement_envelope


class TestBehaviorPlacement(unittest.TestCase):
    def test_photo_match_registers_a_supported_model_in_the_same_installation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, registry = root / "data", root / "registry"
            dataset = data / "behavior-1k-assets"
            model = dataset / "objects/chair/model_a"
            (model / "misc").mkdir(parents=True)
            (model / "usd").mkdir()
            (model / "usd/model_a.encrypted.usd").touch()
            (model / "misc/metadata.json").write_text(json.dumps({"bbox_size": [.5, .4, .8]}))
            (dataset / "VERSION").write_text("3.9.0\n")
            (data / "omnigibson.key").touch()
            candidate = {"behavior_asset": {"category": "chair", "model": "model_a"}}
            report = {"behavior_version": "3.9.0", "objects": [{
                "label": "chair", "appearance_best": candidate, "behavior_best": candidate, "top_acdc": [],
            }]}
            register_photo_candidates(report, {"chair": "floor"}, data, registry)
            key = candidate["behavior_forge_id"]
            self.assertEqual(key, "behavior_chair_model_a_floor")
            self.assertEqual(candidate["size_m"], [.5, .4, .8])
            record = json.loads((registry / f"{key}.json").read_text())
            self.assertEqual(record["asset"]["support_mode"], "floor")
            self.assertTrue(Path(record["asset"]["path"]).is_file())
            scene = {"entities": [{"id": "seat", "asset_id": key}]}
            deployment = {"photo_runtime": {"data": str(data), "registry": str(registry)}}
            loaded = selected_models(deployment, scene)
            self.assertEqual(loaded["objects"], {"seat": {"category": "chair", "model": "model_a"}})
            self.assertEqual(loaded["version"], "3.9.0")

    def test_reference_bound_survives_authored_entity_xform(self):
        try:
            from pxr import Gf, Usd, UsdGeom
        except ImportError:
            self.skipTest("OpenUSD bindings unavailable")

        with tempfile.TemporaryDirectory() as directory:
            proxy = Path(directory) / "behavior_envelope.usda"
            write_placement_envelope(proxy, [.2, .1, .05])
            stage = Usd.Stage.CreateInMemory()
            entity = UsdGeom.Xform.Define(stage, "/World/Objects/sample")
            self.assertTrue(entity.GetPrim().GetReferences().AddReference(str(proxy)))
            entity.AddTranslateOp().Set(Gf.Vec3d(.3, .8, .74))
            entity.AddRotateZOp().Set(90.)
            entity.AddScaleOp().Set(Gf.Vec3d(.5))
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
            bbox = cache.ComputeWorldBound(entity.GetPrim()).ComputeAlignedRange()
            self.assertFalse(bbox.IsEmpty())
            for size, expected in zip(bbox.GetSize(), [.05, .10, .025], strict=True):
                self.assertAlmostEqual(size, expected)
            self.assertAlmostEqual(bbox.GetMin()[2], .74)


if __name__ == "__main__":
    unittest.main()
