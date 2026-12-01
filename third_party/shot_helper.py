import torch
import torch.nn as nn
import torch.nn.functional as F

from third_party import tent_helper

def configure_bn_layer(args, m):
    m.requires_grad_(True)
    if not isinstance(m, nn.BatchNorm1d) or args.DATALOADER.batch_size > 1:
        m.track_running_stats = False
        m.running_mean = None
        m.running_var = None

def configure_model(cfg, model):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
        elif isinstance(m, nn.modules.batchnorm._BatchNorm):
            configure_bn_layer(cfg, m)
    m = list(model.modules())[-1]
    m.eval()
    m.requires_grad_(False)

    return model

def collect_params(model):
    params = []
    names = []
    for nm, m in model.named_modules():
        for np, p in m.named_parameters():
            p.requires_grad = True
            if not f"{nm}.{np}" in names:
                params.append(p)
                names.append(f"{nm}.{np}")
    return params, names

def safe_log(x, ver):
    if ver == 1:
        return torch.log(x + 1e-5)
    elif ver == 2:
        return torch.log(x + 1e-7)
    elif ver == 3:
        return torch.clamp(torch.log(x), min=-100)
    else:
        raise ValueError("safe_log version is not properly defined !!!")

def softmax_diversity_regularizer(x):
    x2 = x.softmax(-1).mean(0)  # [b, c] -> [c]
    return (x2 * safe_log(x2, ver=3)).sum()



@torch.enable_grad()  # ensure grads in possible no grad context for testing
def forward_and_adapt(x, model, optimizer, cmd_args):
    optimizer.zero_grad()
    try:
        feats = model(x, return_feature=True)['logit'].detach()
    except:
        feats = model(pc=x, return_feature=True)['logit'].detach()

    logits = model(x)['logit']
    probs = logits.softmax(dim=-1)
    centroids = (feats.T @ probs) / probs.sum(dim=0, keepdim=True)
    pseudo_labels = (
            F.normalize(feats, p=2, dim=-1) @ F.normalize(centroids, p=2, dim=0)
    ).argmax(dim=-1)
    new_centroids = (
                            feats.T @ F.one_hot(pseudo_labels, num_classes=logits.shape[-1]).float()
                    ) / pseudo_labels.sum(dim=0, keepdim=True)
    new_pseudo_labels = (
            F.normalize(feats, p=2, dim=-1) @ F.normalize(new_centroids, p=2, dim=0)
    ).argmax(dim=-1)
    pl_loss = F.cross_entropy(logits, new_pseudo_labels)
    loss = 0.3 * pl_loss

    # entropy loss
    entropy_loss = tent_helper.softmax_entropy(logits).mean()
    loss += entropy_loss

    # divergence loss
    softmax_out = F.softmax(logits, dim=-1)
    msoftmax = softmax_out.mean(dim=0)
    div_loss = torch.sum(msoftmax * torch.log(msoftmax + 1e-5))
    loss += div_loss

    loss.backward()

    optimizer.step()
    optimizer.zero_grad()

    return model