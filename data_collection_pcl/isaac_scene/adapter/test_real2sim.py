"""Check Real2Sim contracts, artifact boundaries and committed asset discovery."""

import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from catalog import Catalog
from contracts import tool_specs, validate
from jsonschema.exceptions import ValidationError
from real2sim import InputError, resolve_inputs


class Real2SimContracts(unittest.TestCase):
    def test_only_configured_models_are_advertised(self):
        old = {spec["operation"] for spec in tool_specs(include_photo=True)}
        current = {spec["operation"] for spec in tool_specs(include_photo=True, include_real2sim=True,
                                                           real2sim_models={"moge", "hunyuan_shape"})}
        self.assertTrue(old <= current)
        self.assertEqual(current - old, {"geometry_single_view", "asset_image_to_3d", "geometry_process",
                                         "asset_procedural", "asset_convert", "asset_register"})

    def test_disjoint_input_units_and_dimensions(self):
        with self.assertRaises(ValidationError):
            validate("asset_convert", {"mesh_file": "mesh.obj", "source_up_axis": "Y",
                                       "collision": "convex_hull", "target_height_m": 1.,
                                       "metres_per_input_unit": .3})
        with self.assertRaises(ValidationError):
            validate("asset_convert", {"mesh_file": "mesh.obj", "source_up_axis": "Y",
                                       "collision": "none", "mass_kg": 1.})
        with self.assertRaises(ValidationError):
            validate("asset_procedural", {"shape": "cylinder", "height_m": .4, "width_m": .3,
                                          "diameter_m": .3, "rgb": [1, 1, 1]})


class Real2SimArtifacts(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        uploads = self.root / "uploads"
        uploads.mkdir()
        self.photo = uploads / "all1.jpg"
        self.photo.write_bytes(b"photo placeholder for file identity")
        self.runtime = {"uploads": str(uploads), "models": {"hunyuan_shape": {}}}
        self.database = sqlite3.connect(self.root / "ledger.sqlite")
        self.addCleanup(self.database.close)
        self.database.row_factory = sqlite3.Row
        self.database.executescript("""
            CREATE TABLE jobs(id TEXT PRIMARY KEY, phase TEXT, output TEXT);
            CREATE TABLE artifacts(id TEXT PRIMARY KEY, job TEXT, name TEXT, role TEXT);
            CREATE TABLE real2sim_assets(id TEXT PRIMARY KEY, job TEXT, asset TEXT);
        """)

    def test_mask_binds_to_source_content(self):
        job, mask_id = "a" * 32, "b" * 32
        directory = self.root / job
        directory.mkdir()
        (directory / "mask.png").write_bytes(b"mask placeholder for file identity")
        (directory / "request.json").write_text(json.dumps({"arguments": {"image": self.photo.name},
            "photo_sha256": hashlib.sha256(self.photo.read_bytes()).hexdigest()}))
        self.database.execute("INSERT INTO jobs VALUES (?, 'completed', NULL)", (job,))
        self.database.execute("INSERT INTO artifacts VALUES (?, ?, 'mask.png', 'segment_mask')", (mask_id, job))
        arguments = {"image": self.photo.name, "mask_artifact_id": mask_id}
        self.assertEqual(resolve_inputs("asset_image_to_3d", arguments, self.runtime, self.database, self.root)["mask"],
                         str(directory / "mask.png"))
        self.photo.write_bytes(b"different content with the same filename")
        with self.assertRaisesRegex(InputError, "REAL2SIM_MASK_IMAGE_MISMATCH"):
            resolve_inputs("asset_image_to_3d", arguments, self.runtime, self.database, self.root)

    def test_registered_asset_is_visible_after_commit(self):
        usd = self.root / "candidate.usda"
        usd.write_text("#usda 1.0\n")
        asset_id = "real2sim_" + "a" * 32
        metadata = {"path": str(usd), "support_mode": "floor", "label": "white column", "tags": ["white"],
                    "metadata": {"size_m": [.28, .28, 1.12]}}
        self.database.execute("INSERT INTO jobs VALUES ('r', 'running', NULL)")
        self.database.execute("INSERT INTO real2sim_assets VALUES (?, 'r', ?)", (asset_id, json.dumps(metadata)))
        self.database.commit()
        catalog = Catalog({"real2sim": self.runtime, "work_root": str(self.root)})
        self.assertFalse(catalog.search({"query": "white column", "source": "registry"})["assets"])
        self.database.execute("UPDATE jobs SET phase='completed' WHERE id='r'")
        self.database.commit()
        self.assertEqual(catalog.resolve(asset_id)["metadata"]["size_m"], [.28, .28, 1.12])
        self.assertEqual(catalog.search({"query": "white column"})["assets"][0]["asset_id"], asset_id)


if __name__ == "__main__":
    unittest.main()
