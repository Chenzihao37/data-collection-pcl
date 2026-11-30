"""Regression tests for scene handoff across independent node workspaces."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from data_collection_pcl.generated_scene import ValidatedScenes
from data_collection_pcl.isaac_scene.adapter.artifact_store import digest, publish_artifact


class SceneArtifactTests(unittest.TestCase):
    def test_consumer_can_use_a_transferred_scene_without_a_producer_workspace(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            private = root / "private"
            private.mkdir()
            layer = private / "scene.usda"
            layer.write_text("#usda 1.0\n", encoding="utf-8")
            layout = private / "layout.json"
            layout.write_text('{"entities":[{"id":"rack"}]}', encoding="utf-8")
            scene_id = "a" * 32
            expected = digest(layer)
            files = {"scene.usda": layer, "layout.json": layout}
            fields = {"state": "solved", "checks": {"dependencies": "pass", "support": "pass"}}
            producer = root / "producer"
            path = publish_artifact(producer, scene_id, "scene", fields, files,
                                    expected_hashes={"scene.usda": expected})
            self.assertEqual(path, publish_artifact(producer, scene_id, "scene", fields, files))
            layer.write_text("different layer", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different content"):
                publish_artifact(producer, scene_id, "scene", fields, files)
            consumer = root / "consumer"
            shutil.copytree(producer, consumer)
            shutil.rmtree(private)
            shutil.rmtree(producer)
            settings = root / "executor.json"
            settings.write_text(json.dumps({"scene_artifact_root": str(consumer)}), encoding="utf-8")
            scenes = ValidatedScenes(settings)
            stage, sha, entities = scenes.read(scene_id)
            self.assertEqual(sha, expected)
            self.assertEqual(entities, [{"id": "rack"}])
            stage.write_text("changed after validation", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs from manifest"):
                scenes.read(scene_id)

    def test_empty_shell_requires_explicit_consumer_permission(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            layer = root / "scene.usda"
            layer.write_text("#usda 1.0\n", encoding="utf-8")
            layout = root / "layout.json"
            layout.write_text('{"entities":[]}', encoding="utf-8")
            scene_id = "b" * 32
            store = root / "artifacts"
            publish_artifact(store, scene_id, "scene",
                             {"state": "shell", "checks": {"dependencies": "pass", "support": "pass"}},
                             {"scene.usda": layer, "layout.json": layout})
            settings = root / "scene.json"
            settings.write_text(json.dumps({"scene_artifact_root": str(store)}), encoding="utf-8")
            scenes = ValidatedScenes(settings)
            with self.assertRaisesRegex(ValueError, "must pass solving"):
                scenes.read(scene_id)
            self.assertEqual(scenes.read(scene_id, allow_empty_layout=True)[2], [])
