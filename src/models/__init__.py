MODELS = {}


def reqister_model(model_name: str):
    def decorator(cls):
        MODELS[model_name] = cls
        return cls

    return decorator


def get_model(model_name: str, **kwargs):
    model_class = MODELS.get(model_name)
    if model_class is None:
        raise ValueError(f"Model {model_name} not found")
    return model_class(**kwargs)
