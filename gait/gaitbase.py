import torch
from torch import nn
from torch.nn import functional as F
from ._opengait.models.baseline import Baseline


class GaitBaseAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = Baseline()
        self.network.build_network({
            'backbone_cfg': {'type': 'ResNet9', 'block': 'BasicBlock', 'channels': [64, 128, 256, 512], 'layers': [1, 1, 1, 1], 'strides': [1, 2, 2, 1], 'maxpool': False},
            'SeparateFCs': {'in_channels': 512, 'out_channels': 256, 'parts_num': 16},
            'SeparateBNNecks': {'class_num': 74, 'in_channels': 256, 'parts_num': 16},
            'bin_num': [16],
        })

    def forward(self, frames):
        labels = torch.zeros(frames.shape[0], dtype=torch.long, device=frames.device)
        output = self.network(([frames.squeeze(2)], labels, None, None, None))
        return F.normalize(output['inference_feat']['embeddings'].flatten(start_dim=1).float(), dim=1)


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or 'model_state' not in checkpoint:
        raise ValueError('Unexpected GaitBase checkpoint format.')
    model = GaitBaseAdapter()
    model.load_state_dict(checkpoint['model_state'], strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return model.to(device).eval(), device, checkpoint.get('epoch')
