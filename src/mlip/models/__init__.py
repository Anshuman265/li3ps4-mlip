from .base import PotentialModel
from .nequip import NequIP
from .schnet import SchNet

MODELS = {"schnet": SchNet, "nequip": NequIP}


def build_model(cfg: dict) -> PotentialModel:
    cfg = dict(cfg)
    name = cfg.pop("name")
    return MODELS[name](**cfg)
