import torch
import torch.nn as nn
import torch.nn.functional as F
def configure_model(args, model):
    model.eval()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
        elif isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.requires_grad_(True)
            if not isinstance(m, nn.BatchNorm1d) or args.DATALOADER.batch_size > 1:
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
    return model

def collect_params(model):
    params, names = [], []
    for nm, m in model.named_modules():
        if isinstance(m, nn.LayerNorm):
            for np, p in m.named_parameters():
                if np in ["weight", "bias"]:
                    params.append(p)
                    names.append(f"{nm}.{np}")
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            for np, p in m.named_parameters():
                if np in ["weight", "bias"]:
                    params.append(p)
                    names.append(f"{nm}.{np}")
        if isinstance(m, nn.GroupNorm):
            for np, p in m.named_parameters():
                if np in ["weight", "bias"]:
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names

@torch.enable_grad()
def forward_and_adapt(x, model, optimizer):
    logits = model(x)['logit']
    pseudo_label = torch.argmax(logits, dim=-1)
    loss = F.cross_entropy(logits, pseudo_label)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return model
