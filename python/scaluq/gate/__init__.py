from .. import _DEFAULT_PRECISION, _available_precisions, _get_module

def _make_factory_wrapper(name):
    def factory(*args, precision=_DEFAULT_PRECISION, **kwargs):
        mod = _get_module(precision, 'default').gate
        factory_func = getattr(mod, name, None)
        if factory_func is None:
            raise ValueError(f"{name} is not available in precision={precision}")
        return factory_func(*args, **kwargs)
    factory.__name__ = name
    factory.__qualname__ = name
    return factory

def _make_factory_wrapper_space_specific(name):
    def factory(*args, precision=_DEFAULT_PRECISION, space='default', **kwargs):
        mod = _get_module(precision, space).gate
        factory_func = getattr(mod, name, None)
        if factory_func is None:
            raise ValueError(f"{name} is not available in precision={precision}, space={space}")
        return factory_func(*args, **kwargs)
    factory.__name__ = name
    factory.__qualname__ = name
    return factory

if len(_available_precisions) > 0:
    _one_prec = _available_precisions[0]
    _default_mod = _get_module(_one_prec, 'default').gate
    for _name in dir(_default_mod):
        if _name.startswith('_'):
            continue
        if hasattr(getattr(_default_mod, _name), '__call__'):
            if _name in ['SparseMatrix', 'DenseMatrix']:
                globals()[_name] = _make_factory_wrapper_space_specific(_name)
            else:
                globals()[_name] = _make_factory_wrapper(_name)
