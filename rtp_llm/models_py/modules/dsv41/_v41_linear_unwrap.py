"""Mock- and stub-safe unwrapping of V4.1 MXFP8 runtime linear owners."""


def unwrap_v41_linear(module, linear_cls):
    """Return the underlying V4.1 runtime linear when ``module`` owns one."""
    cls = type(module)
    try:
        inst_dict = vars(module)
    except TypeError:
        inst_dict = None
    if (inst_dict is not None and "v41_runtime_linear" in inst_dict) or any(
        "v41_runtime_linear" in base.__dict__ for base in cls.__mro__
    ):
        inner = module.v41_runtime_linear
        if issubclass(type(inner), linear_cls):
            return inner
    return module
