import torch
import copy
import numpy as np


def replace_nan(tensor, value=0):
    tensor[torch.isnan(tensor)] = value
    return tensor


class ModelEMA:
    def __init__(self, model, decay=0.9999):
        self.ema_model = copy.deepcopy(model).eval()
        self.decay = decay

    def update(self, model):
        with torch.no_grad():
            for ema_params, model_params in zip(self.ema_model.parameters(), model.parameters()):
                ema_params.data *= self.decay
                ema_params.data += (1.0 - self.decay) * model_params.data

    def get(self):
        self.ema_model.eval()
        return self.ema_model


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = np.where(self.count > 0, self.sum / self.count, self.sum)
