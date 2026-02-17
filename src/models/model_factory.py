from models.supervised.logistic import LogisticModel
from models.supervised.single_feature import SingleFeatureLogistic


def build_model(config):
    model_cfg = config["model"]

    name = model_cfg["name"]

    if name == "logistic":
        return LogisticModel()

    if name == "single_feature":
        return SingleFeatureLogistic(
            feature_name=model_cfg["feature"]
        )

    raise ValueError(f"Unknown model: {name}")
