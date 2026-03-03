"""Simple model registry placeholder."""
_REGISTRY = {}

def register_model(name, model):
    _REGISTRY[name] = model

def get_model(name):
    return _REGISTRY.get(name)
