"""GLM 5.3 DSpark draft decoder."""


def __getattr__(name):
    if name == "Glm53DSparkModel":
        from .model import Glm53DSparkModel

        return Glm53DSparkModel
    raise AttributeError(name)
