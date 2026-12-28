"""Minimal shim of nunif.models for inference: the base model class and a no-op registry.
(The real package also pulls in nunif's device/logger/data-parallel plumbing, unused here.)"""
from .model import Model, I2IBaseModel, SoftmaxBaseModel  # noqa: F401

_REGISTRY = {}


def register_model(cls):
    _REGISTRY[cls.name] = cls
    return cls


def get_model_class(name):
    return _REGISTRY[name]
