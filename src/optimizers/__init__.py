OPTIMIZERS = {}


def register_optimizer(optimizer_name: str):
    def decorator(cls):
        OPTIMIZERS[optimizer_name] = cls
        return cls

    return decorator


def get_optimizer(optimizer_name: str, **kwargs):
    optimizer_class = OPTIMIZERS.get(optimizer_name)
    if optimizer_class is None:
        raise ValueError(f"Optimizer {optimizer_name} not found")
    return optimizer_class(**kwargs)
