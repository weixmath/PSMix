from torch import nn


def configure_model(args, model):
    model.eval()
    for m in model.modules():
        if args.DATALOADER.batch_size == 1 and isinstance(m, nn.BatchNorm1d):
            m.eval()
        elif isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.train()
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

def forward_and_adapt(data, model, mom_pre, cfg):
    mom_new = mom_pre * 0.9
    for m in model.modules():
        if cfg.DATALOADER.batch_size == 1 and isinstance(m, nn.BatchNorm1d):
            m.eval()
        elif isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.train()
            m.momentum = mom_new + 0.005
    mom_pre = mom_new
    _ = model(**data)
    return mom_pre

