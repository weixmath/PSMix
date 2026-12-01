import torch
import torch.nn as nn
import torch.nn.functional as F
from models.mv_utils import PCViews
from PCT_Pytorch.util import sample_and_group

class CombinedDGCNN(nn.Module):
    def __init__(self, feature_extractor, bottleneck, classifier):
        super(CombinedDGCNN, self).__init__()
        self.feature_extractor = feature_extractor
        self.bottleneck = bottleneck
        self.classifier = classifier

    def forward(self, pc):
        device = torch.device('cuda')
        pc = pc.to(device)
        x = self.feature_extractor(pc)
        x = self.bottleneck(x)
        logit = self.classifier(x)
        out = {'logit': logit}
        return out

def get_graph_feature(x, k=20, idx=None):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        idx = knn(x, k=k)  # (batch_size, num_points, k)
    device = torch.device('cuda')

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points

    idx = idx + idx_base

    idx = idx.view(-1)

    _, num_dims, _ = x.size()

    x = x.transpose(2,
                    1).contiguous()  # (batch_size, num_points, num_dims)  -> (batch_size*num_points, num_dims) #   batch_size * num_points * k + range(0, batch_size*num_points)
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()

    return feature

def knn(x, k):
    inner = -2*torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1)[1]   # (batch_size, num_points, k)
    return idx

class DGCNNFeatureExtractor(nn.Module):
    def __init__(self, original_model):
        super(DGCNNFeatureExtractor, self).__init__()
        self.k = original_model.k
        self.conv1 = original_model.conv1
        self.conv2 = original_model.conv2
        self.conv3 = original_model.conv3
        self.conv4 = original_model.conv4
        self.conv5 = original_model.conv5

    def forward(self, x):
        x = x.permute(0, 2, 1).contiguous()
        batch_size = x.size(0)
        x = get_graph_feature(x, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]

        x = torch.cat((x1, x2, x3, x4), dim=1)

        x = self.conv5(x)
        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
        x = torch.cat((x1, x2), 1)
        return x

class DGCNNBottleneck(nn.Module):
    def __init__(self, original_model):
        super(DGCNNBottleneck, self).__init__()
        self.leaky_relu = original_model.leaky_relu
        self.linear1 = original_model.linear1
        self.bn6 = original_model.bn6
        self.dp1 = original_model.dp1

    def forward(self, x):
        if self.leaky_relu:
            act = lambda y: F.leaky_relu(y, negative_slope=0.2)
        else:
            act = F.relu
        x = act(self.bn6(self.linear1(x)))
        x = self.dp1(x)
        return x

class DGCNNClassifier(nn.Module):
    def __init__(self, original_model):
        super(DGCNNClassifier, self).__init__()
        self.leaky_relu = original_model.leaky_relu
        self.linear2 = original_model.linear2
        self.bn7 = original_model.bn7
        self.dp2 = original_model.dp2
        self.linear3 = original_model.linear3

    def forward(self, x):
        if self.leaky_relu:
            act = lambda y: F.leaky_relu(y, negative_slope=0.2)
        else:
            act = F.relu
        x = act(self.bn7(self.linear2(x)))
        x = self.dp2(x)
        x = self.linear3(x)
        return x


class CombinedPointNet(nn.Module):
    def __init__(self, feature_extractor, bottleneck, classifier):
        super(CombinedPointNet, self).__init__()
        self.feature_extractor = feature_extractor
        self.bottleneck = bottleneck
        self.classifier = classifier

    def forward(self, pc):
        device = next(self.parameters()).device
        pc = pc.to(device)
        features = self.feature_extractor(pc)
        bottleneck_output = self.bottleneck(features)
        logits = self.classifier(bottleneck_output)
        return {'logit': logits}


class POINTNETFeatureExtractor(nn.Module):
    def __init__(self, original_model):
        super(POINTNETFeatureExtractor, self).__init__()
        self.feat = original_model.feat

    def forward(self, x):
        x = x.transpose(2, 1).float()
        x, trans, trans_feat = self.feat(x)
        return x

class POINTNETBottleneck(nn.Module):
    def __init__(self, original_model):
        super(POINTNETBottleneck, self).__init__()
        self.fc1 = original_model.fc1  # 从原始模型中提取Bottleneck层
        self.fc2 = original_model.fc2
        self.bn1 = original_model.bn1
        self.bn2 = original_model.bn2
        self.dropout = original_model.dropout
        self.relu = original_model.relu

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.dropout(self.fc2(x))))
        return x

class POINTNETClassifier(nn.Module):
    def __init__(self, original_model):
        super(POINTNETClassifier, self).__init__()
        self.fc3 = original_model.fc3  # 从原始模型中提取分类器

    def forward(self, x):
        x = self.fc3(x)
        return F.log_softmax(x, dim=1)

class CombinedCurveNet(nn.Module):
    def __init__(self, feature_extractor, bottleneck, classifier):
        super(CombinedCurveNet, self).__init__()
        self.feature_extractor = feature_extractor
        self.bottleneck = bottleneck
        self.classifier = classifier

    def forward(self, pc, cls=None):
        device = next(self.parameters()).device
        pc = pc.to(device)
        features = self.feature_extractor(pc)
        bottleneck_output = self.bottleneck(features)
        logits = self.classifier(bottleneck_output)
        return {'logit': logits}

class CurveNetFeatureExtractor(nn.Module):
    def __init__(self, original_model):
        super(CurveNetFeatureExtractor, self).__init__()
        self.lpfa = original_model.lpfa
        self.cic11 = original_model.cic11
        self.cic12 = original_model.cic12
        self.cic21 = original_model.cic21
        self.cic22 = original_model.cic22
        self.cic31 = original_model.cic31
        self.cic32 = original_model.cic32
        self.cic41 = original_model.cic41
        self.cic42 = original_model.cic42

    def forward(self, xyz):
        xyz = xyz.permute(0, 2, 1).contiguous()
        l0_points = self.lpfa(xyz, xyz)

        l1_xyz, l1_points = self.cic11(xyz, l0_points)
        l1_xyz, l1_points = self.cic12(l1_xyz, l1_points)

        l2_xyz, l2_points = self.cic21(l1_xyz, l1_points)
        l2_xyz, l2_points = self.cic22(l2_xyz, l2_points)

        l3_xyz, l3_points = self.cic31(l2_xyz, l2_points)
        l3_xyz, l3_points = self.cic32(l3_xyz, l3_points)

        l4_xyz, l4_points = self.cic41(l3_xyz, l3_points)
        l4_xyz, l4_points = self.cic42(l4_xyz, l4_points)

        return l4_points

class CurveNetBottleneck(nn.Module):
    def __init__(self, original_model):
        super(CurveNetBottleneck, self).__init__()
        self.conv0 = original_model.conv0

    def forward(self, l4_points):
        x = self.conv0(l4_points)
        x_max = F.adaptive_max_pool1d(x, 1)
        x_avg = F.adaptive_avg_pool1d(x, 1)
        x = torch.cat((x_max, x_avg), dim=1).squeeze(-1)
        return x

class CurveNetClassifier(nn.Module):
    def __init__(self, original_model):
        super(CurveNetClassifier, self).__init__()
        self.conv1 = original_model.conv1
        self.conv2 = original_model.conv2
        self.bn1 = original_model.bn1
        self.dp1 = original_model.dp1

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x).unsqueeze(-1)), inplace=True).squeeze(-1)
        x = self.dp1(x)
        x = self.conv2(x)
        return x

class CombinedPct(nn.Module):
    def __init__(self, feature_extractor, bottleneck, classifier):
        super(CombinedPct, self).__init__()
        self.feature_extractor = feature_extractor
        self.bottleneck = bottleneck
        self.classifier = classifier

    def forward(self, pc, cls=None):
        device = next(self.parameters()).device
        pc = pc.to(device)
        # pc = pc.permute(0, 2, 1).contiguous()
        batch_size = pc.size(0)
        features = self.feature_extractor(pc)
        bottleneck_output = self.bottleneck(features, batch_size)
        logits = self.classifier(bottleneck_output)
        return {'logit': logits}

class PctFeatureExtractor(nn.Module):
    def __init__(self, original_model):
        super(PctFeatureExtractor, self).__init__()
        self.conv1 = original_model.conv1
        self.conv2 = original_model.conv2
        self.bn1 = original_model.bn1
        self.bn2 = original_model.bn2
        self.gather_local_0 = original_model.gather_local_0
        self.gather_local_1 = original_model.gather_local_1

    def forward(self, x):
        x = x.permute(0, 2, 1).contiguous()
        xyz = x.permute(0, 2, 1)
        batch_size, _, _ = x.size()
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = x.permute(0, 2, 1)
        new_xyz, new_feature = sample_and_group(npoint=512, radius=0.15, nsample=32, xyz=xyz, points=x)
        feature_0 = self.gather_local_0(new_feature)
        feature = feature_0.permute(0, 2, 1)
        new_xyz, new_feature = sample_and_group(npoint=256, radius=0.2, nsample=32, xyz=new_xyz, points=feature)
        feature_1 = self.gather_local_1(new_feature)
        return feature_1

class PctBottleneck(nn.Module):
    def __init__(self, original_model):
        super(PctBottleneck, self).__init__()
        self.pt_last = original_model.pt_last
        self.conv_fuse = original_model.conv_fuse

    def forward(self, feature_1, batch_size):
        x = self.pt_last(feature_1)
        x = torch.cat([x, feature_1], dim=1)
        x = self.conv_fuse(x)
        x = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        return x

class PctClassifier(nn.Module):
    def __init__(self, original_model):
        super(PctClassifier, self).__init__()
        self.linear1 = original_model.linear1
        self.bn6 = original_model.bn6
        self.dp1 = original_model.dp1
        self.linear2 = original_model.linear2
        self.bn7 = original_model.bn7
        self.dp2 = original_model.dp2
        self.linear3 = original_model.linear3

    def forward(self, x):
        x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)
        x = self.dp2(x)
        x = self.linear3(x)
        return x

class CombinedPointNet2(nn.Module):
    def __init__(self, netF, netB, netC):
        super(CombinedPointNet2, self).__init__()
        self.netF = netF
        self.netB = netB
        self.netC = netC

    def forward(self, pc):
        pc = pc.to(next(self.parameters()).device)
        features = self.netF(pc)
        bottleneck_features = self.netB(features)
        output = self.netC(bottleneck_features)
        return {'logit': output}

class PointNet2FeatureExtractor(nn.Module):
    def __init__(self, original_model):
        super(PointNet2FeatureExtractor, self).__init__()
        self.SA_modules = original_model.SA_modules

    def _break_up_pc(self, pc):
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].transpose(1, 2).contiguous() if pc.size(-1) > 3 else None
        return xyz, features

    def forward(self, pointcloud):
        xyz, features = self._break_up_pc(pointcloud)
        for module in self.SA_modules:
            xyz, features = module(xyz, features)
        return features

class PointNet2Bottleneck(nn.Module):
    def __init__(self, original_model):
        super(PointNet2Bottleneck, self).__init__()

    def forward(self, features):
        return features.squeeze(-1)

class PointNet2Classifier(nn.Module):
    def __init__(self, original_model):
        super(PointNet2Classifier, self).__init__()
        self.FC_layer = original_model.FC_layer

    def forward(self, features):
        return self.FC_layer(features)

class CombinedRSCNN(nn.Module):
    def __init__(self, netF, netB, netC):
        super(CombinedRSCNN, self).__init__()
        self.netF = netF
        self.netB = netB
        self.netC = netC

    def forward(self, pc):
        pc = pc.to(next(self.parameters()).device)
        features = self.netF(pc)
        bottleneck_features = self.netB(features)
        output = self.netC(bottleneck_features)
        return {'logit': output}

class RSCNNFeatureExtractor(nn.Module):
    def __init__(self, original_model):
        super(RSCNNFeatureExtractor, self).__init__()
        self.SA_modules = original_model.SA_modules

    def _break_up_pc(self, pc):
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].transpose(1, 2).contiguous() if pc.size(-1) > 3 else None
        return xyz, features

    def forward(self, pointcloud):
        pointcloud = pointcloud.to(next(self.parameters()).device)  # Ensure pointcloud is on GPU
        xyz, features = self._break_up_pc(pointcloud)
        for module in self.SA_modules:
            xyz, features = module(xyz, features)
        return features

class RSCNNBottleneck(nn.Module):
    def __init__(self ,original_model):
        super(RSCNNBottleneck, self).__init__()

    def forward(self, features):
        return features.squeeze(-1)

class RSCNNClassifier(nn.Module):
    def __init__(self, original_model):
        super(RSCNNClassifier, self).__init__()
        self.FC_layer = original_model.FC_layer

    def forward(self, features):
        return self.FC_layer(features)

class CombinedSimpleView(nn.Module):
    def __init__(self, netF, netB, netC):
        super(CombinedSimpleView, self).__init__()
        self.netF = netF
        self.netB = netB
        self.netC = netC

    def forward(self, pc):
        feat = self.netF(pc)
        bottleneck_feat = self.netB(feat)
        output = self.netC(bottleneck_feat)
        return {'logit': output}

class SimpleViewFeatureExtractor(nn.Module):
    def __init__(self, original_model):
        super(SimpleViewFeatureExtractor, self).__init__()
        self.img_model = original_model.img_model
        self._get_img = original_model._get_img
    def get_img(self, pc):
        img = self._get_img(pc)
        img = torch.tensor(img).float()
        img = img.to(next(self.parameters()).device)
        assert len(img.shape) == 3
        img = img.unsqueeze(3)
        # [num_pc * num_views, 1, RESOLUTION, RESOLUTION]
        img = img.permute(0, 3, 1, 2)
        return img

    def forward(self, img):
        img = self.get_img(img)
        return self.img_model(img)

class SimpleViewBottleneck(nn.Module):
    def __init__(self, original_model):
        super(SimpleViewBottleneck, self).__init__()
        self.num_views = original_model.num_views
        self.Bottleneck = nn.Sequential(
            *[layer for i, layer in enumerate(original_model.final_fc.model) if i not in [4, 5, 6, 7]]
        )
    def forward(self, feat):
        feat = feat.view((-1, self.num_views, 128))
        return self.Bottleneck(feat)

class SimpleViewClassifier(nn.Module):
    def __init__(self, original_model):
        super(SimpleViewClassifier, self).__init__()
        self.Classifier = nn.Sequential(
            original_model.final_fc.model[4],
            original_model.final_fc.model[5],
            original_model.final_fc.model[6],
            original_model.final_fc.model[7]
        )
        # self.final_fc = original_model.final_fc
    def forward(self, feat):
        return self.Classifier(feat)

class CombinedFNO(nn.Module):
    def __init__(self, FNO, model):
        super(CombinedFNO, self).__init__()
        self.FNO = FNO
        self.model = model

    def forward(self, pc):
        device = torch.device('cuda')
        pc = pc.to(device)
        x = self.FNO(pc)
        logit = self.model(x)
        return logit