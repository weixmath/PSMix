import torch
import torch.nn as nn

def configure_model(model, eps, momentum, reset_stats, no_stats):
    model.train()
    model.requires_grad_(False)
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
            m.requires_grad_(True)

            m.eps = eps
            m.momentum = momentum
            if reset_stats:
                m.reset_running_stats()
            if no_stats:
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
    return model
