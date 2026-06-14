"""Transformer building blocks and the SASRec / Bert4Rec models."""
from recsys.models.sasrec import SASRec
from recsys.models.bert4rec import Bert4Rec

__all__ = ["SASRec", "Bert4Rec"]


def build_model(cfg: dict):
    """Instantiate a model from a config dict (``model.name`` selects the class)."""
    name = cfg["model"]["name"].lower()
    if name == "sasrec":
        return SASRec.from_config(cfg)
    if name == "bert4rec":
        return Bert4Rec.from_config(cfg)
    raise ValueError(f"unknown model {name!r}")
