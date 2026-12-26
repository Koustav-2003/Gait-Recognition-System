from torch import nn
from .backbones.resnet import ResNet9


class BaseModel(nn.Module):
    def get_backbone(self, cfg):
        if cfg['type'] != 'ResNet9':
            raise ValueError('Unsupported backbone')
        return ResNet9(**{key: value for key, value in cfg.items() if key != 'type'})
