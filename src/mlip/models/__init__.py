"""Model registry. Imports are lazy so the graph-pes env (e3nn==0.4.4) never imports our e3nn model."""
from .base import PotentialModel


def _schnet(**kw):
    from .schnet import SchNet

    return SchNet(**kw)


def _nequip(**kw):
    from .nequip import NequIP

    return NequIP(**kw)


def _graphpes(**kw):
    from .graphpes_ref import GraphPESModel  # needs graph-pes (separate env)

    return GraphPESModel(**kw)


def _macemp(**kw):
    from .mace_mp import MACEMPModel  # needs mace-torch (separate env)

    return MACEMPModel(**kw)


MODELS = {"schnet": _schnet, "nequip": _nequip, "graphpes": _graphpes, "macemp": _macemp}
PRETRAINED = {"graphpes", "macemp"}  # loaded from a published file, not from our checkpoints


def build_model(cfg: dict):
    cfg = dict(cfg)
    name = cfg.pop("name")
    return MODELS[name](**cfg)


def __getattr__(name):
    if name == "SchNet":
        from .schnet import SchNet

        return SchNet
    if name == "NequIP":
        from .nequip import NequIP

        return NequIP
    raise AttributeError(name)
