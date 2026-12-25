import torch
import torch.nn as nn
import torch.jit


def collect_params(model):
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names

@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)

def configure_model(model,eps, momentum):
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
            m.requires_grad_(True)
            m.eps = eps
            m.momentum = momentum
            m.track_running_stats = True
    return model

@torch.enable_grad()
def forward_and_adapt(x, model, optimizer):
    outputs = model(**x)

    loss_tent = softmax_entropy(outputs['logit']).mean(0)
    loss = loss_tent
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return outputs
