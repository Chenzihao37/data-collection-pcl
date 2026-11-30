"""Compatibility with current SAM2 and GroundingDINO's PyTorch attention."""

from importlib import import_module, resources, util
import sys



def load_scene_package(source):
    # The pinned upstream initializer eagerly registers its policy-training
    # examples against an older OmniGibson robot API. Scene inference only
    # needs the package paths and constants defined below.
    directory = source / "digital_cousins"
    spec = util.spec_from_file_location("digital_cousins", directory / "__init__.py")
    package = util.module_from_spec(spec)
    package.ROOT_DIR = str(directory)
    package.REPO_DIR = str(source)
    package.CHECKPOINT_DIR = str(source / "checkpoints")
    package.ASSET_DIR = str(source / "assets")
    sys.modules[package.__name__] = package


def configure():
    # Start from the upstream implementation shipped with this GroundingDINO.
    module = import_module("groundingdino.models.GroundingDINO.ms_deform_attn")
    if not hasattr(module, "_C"):
        def attention(value, shapes, _indices, locations, weights, _step):
            return module.multi_scale_deformable_attn_pytorch(value, shapes, locations, weights)

        module.MultiScaleDeformableAttnFunction.apply = staticmethod(attention)
        print("GroundingDINO attention: upstream PyTorch implementation", flush=True)

    grounded = import_module("digital_cousins.models.grounded_sam_v2")
    current = resources.files("sam2") / "configs/sam2/sam2_hiera_l.yaml"
    if current.is_file():
        grounded.GSAMV2_CONFIG = "configs/sam2/sam2_hiera_l.yaml"


def use_detector_text_weights(checkpoint):
    import torch
    from transformers import AutoTokenizer, BertConfig, BertModel
    from groundingdino.util import get_tokenlizer

    original = get_tokenlizer.get_pretrained_language_model

    def embedded_bert(text_encoder_type):
        if text_encoder_type != "bert-base-uncased":
            return original(text_encoder_type)
        config = BertConfig.from_pretrained(text_encoder_type, local_files_only=True)
        model = BertModel(config)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        prefix = "module.bert."
        weights = {name[len(prefix):]: value for name, value in state.items() if name.startswith(prefix)}
        missing = model.load_state_dict(weights, strict=False).missing_keys
        if missing:
            raise ValueError("GroundingDINO's embedded BERT parameters are incomplete")
        return model

    get_tokenlizer.get_pretrained_language_model = embedded_bert
    get_tokenlizer.get_tokenlizer = lambda name: AutoTokenizer.from_pretrained(name, local_files_only=True)
