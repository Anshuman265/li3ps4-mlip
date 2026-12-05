from .base import PotentialModel
from .schnet import SchNet

MODELS = {"schnet": SchNet}


def build_model(cfg: dict) -> PotentialModel:
    cfg = dict(cfg)
    name = cfg.pop("name")
    return MODELS[name](**cfg)
