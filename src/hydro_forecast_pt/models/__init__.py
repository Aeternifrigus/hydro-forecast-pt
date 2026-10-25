from .base import BaseModel, get_model_class
from .baselines import (
    ClimatologyModel,
    PersistenceModel,
    SeasonalPersistenceModel,
)
from .regression import LightGBMModel, RandomForestModel, RidgeModel

MODELS = {
    m.name: m
    for m in (
        ClimatologyModel, PersistenceModel, SeasonalPersistenceModel, RidgeModel, RandomForestModel, LightGBMModel,
    )
}


def create_model(model_type: str, **kwargs) -> BaseModel:
    return get_model_class(model_type)(**kwargs)
