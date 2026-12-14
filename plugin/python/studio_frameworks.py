"""Static framework vocabulary. No framework, runtime plugin or project is imported.

The graph builder understands assignments, calls, containers and provenance.
A class-based API with the same semantics only needs its qualified names here.
Rules are part of the installed bundle, never loaded from the scanned directory.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LayerAPI:
    name: str
    bases: tuple
    namespaces: tuple
    method: str
    sequential: tuple = ('Sequential',)
    collections: tuple = ()


LAYERS = (
    LayerAPI('PyTorch', ('torch.nn.Module', 'torch.nn.modules.module.Module', 'torch.nn.ModuleDict',
                         'torch.nn.Sequential', 'torch.nn.ModuleList'),
             ('torch.nn.',), 'forward', collections=('ModuleList', 'ModuleDict')),
    LayerAPI('Keras', ('keras.Model', 'keras.models.Model', 'keras.layers.Layer',
                       'tensorflow.keras.Model', 'tensorflow.keras.models.Model', 'tensorflow.keras.layers.Layer'),
             ('keras.layers.', 'tensorflow.keras.layers.'), 'call'),
    LayerAPI('Paddle', ('paddle.nn.Layer',), ('paddle.nn.',), 'forward', collections=('LayerList',)),
    LayerAPI('MindSpore', ('mindspore.nn.Cell',), ('mindspore.nn.',), 'construct',
             sequential=('SequentialCell',), collections=('CellList',)),
)
LAYER_BASES = {base: api for api in LAYERS for base in api.bases}
SEQUENCES = frozenset(kind for api in LAYERS for kind in api.sequential)
CONTAINERS = SEQUENCES | frozenset(kind for api in LAYERS for kind in api.collections)
_KERAS_SEQUENCE = frozenset(('keras.Sequential', 'keras.models.Sequential',
                             'tensorflow.keras.Sequential', 'tensorflow.keras.models.Sequential'))


def layer_api(symbol):
    if not isinstance(symbol, str):
        return None
    if symbol in _KERAS_SEQUENCE:
        return LAYERS[1]
    kind = symbol.rsplit('.', 1)[-1]
    if not kind[:1].isupper() or kind in ('Parameter', 'ParameterList', 'ParameterDict'):
        return None
    return next((api for api in LAYERS if symbol.startswith(api.namespaces)), None)


def class_api(project, key):
    for base in project.lineage(key):
        for ref in project.bases[base]:
            if ref in LAYER_BASES:
                return LAYER_BASES[ref]
    return LAYERS[0]
