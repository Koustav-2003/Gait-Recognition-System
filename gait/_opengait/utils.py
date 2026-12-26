import copy
from torch import nn


def clones(module, count):
    return nn.ModuleList(copy.deepcopy(module) for _ in range(count))


def is_list_or_tuple(value):
    return isinstance(value, (list, tuple))
