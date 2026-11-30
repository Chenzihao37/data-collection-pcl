"""Worker for the pinned ACDC pipeline in its OmniGibson environment."""

import argparse
import json
import os
from pathlib import Path

from vision_runtime import configure, load_scene_package, use_detector_text_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidates", type=int, required=True)
    parser.add_argument("--caption", action="append")
    parser.add_argument("--pcl-assets", action="store_true")
    parser.add_argument("--local-perception", action="store_true")
    parser.add_argument("--depth-backbone", choices=("small", "large"), default="large")
    parser.add_argument("--horizontal-fov", type=float)
    parser.add_argument("--max-per-label", type=int)
    parser.add_argument("--mask-only", action="store_true", help="Detect and segment without estimating a floor or depth")
    args = parser.parse_args()
    load_scene_package(args.source)
    configure()
    if args.local_perception or args.mask_only:
        from local_perception import observe_photo, segment_photo

        use_detector_text_weights(args.source / "checkpoints/groundingdino_swint_ogc.pth")
        output = args.image.parent / "acdc_output"
        output.mkdir()
        if args.mask_only:
            manifest = segment_photo(args.image, output, args.caption, args.max_per_label or 1)
            (output / "pcl_masks.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
            return
        manifest = observe_photo(args.image, output, args.caption, args.depth_backbone, args.horizontal_fov,
                                 args.max_per_label)
        (output / "pcl_observations.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        return

    key = os.environ.get("PCL_ACDC_GPT_API_KEY")
    if not key:
        key_path = Path(os.environ["PCL_ACDC_GPT_KEY_FILE"]).expanduser()
        key = key_path.read_text().strip()
    if not key:
        raise SystemExit("ACDC GPT credential is empty")

    config_path = args.source / "digital_cousins/configs/default.yaml"
    if args.pcl_assets:
        import yaml
        from digital_cousins.models.feature_matcher import FeatureMatcher
        from digital_cousins.pipeline.extraction import RealWorldExtractor
        from observations import observe

        config = yaml.safe_load(config_path.read_text())
        matcher = FeatureMatcher(**config["models"]["FeatureMatcher"])
        extractor = RealWorldExtractor(feature_matcher=matcher, verbose=True)
        parameters = config["pipeline"]["RealWorldExtractor"]["call"]
        parameters.update(gpt_api_key=key, visualize=False)
        if args.caption:
            parameters["captions"] = args.caption
        save_dir = args.image.parent / "acdc_output"
        success, details = extractor(input_path=str(args.image), save_dir=str(save_dir), **parameters)
        if not success:
            raise RuntimeError("ACDC photo extraction failed")
        manifest = observe(Path(details))
        (save_dir / "pcl_observations.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    else:
        from digital_cousins.pipeline.acdc import ACDC

        pipeline = ACDC(config=str(config_path))
        tasks = pipeline.config["pipeline"]
        tasks["SimulatedSceneGenerator"]["call"].update(
            n_scenes=args.candidates, visualize_scene=False, save_visualization=False
        )
        if args.caption:
            tasks["RealWorldExtractor"]["call"]["captions"] = args.caption
        pipeline.run(input_path=str(args.image), gpt_api_key=key)


if __name__ == "__main__":
    main()
