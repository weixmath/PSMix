# based on: https://github.com/fxia22/pointnet.pytorch/blob/master/utils/train_classification.py
import torch.nn as nn
from pc_utils import *
from pointnet_pyt.pointnet.model import PointNetCls
from all_utils import DATASET_NUM_CLASS

class PointNet(nn.Module):

    def __init__(self, dataset, task):
        super().__init__()
        self.task = task
        num_class = DATASET_NUM_CLASS[dataset]
        if self.task == 'cls_trans':
            self.model =  PointNetCls(k=num_class, feature_transform=True)
        else:
            assert False

    def forward(self, pc, cls=None, return_feature=False):
        pc = pc.cuda()
        # pc = scale_to_unit_sphere_torch(pc)
        # pc = rotate_shape_tensor(pc, 'x', np.pi / 2)
        pc = pc.transpose(2, 1).float()
        if self.task == 'cls_trans':
            logit, _, trans_feat = self.model(pc, return_feature)
        else:
            assert False

        out = {'logit': logit, 'trans_feat': trans_feat}
        return out


class DGCNNWrapper(nn.Module):
    def __init__(self, dataset, output_channels):
        super().__init__()
        class Args:
            def __init__(self):
                self.k = 20
                self.emb_dims = 1024
                self.dropout = 0.5
                self.leaky_relu = 1
        args = Args()
        self.dataset = dataset
        self.model = DGCNN(args, output_channels=output_channels)

    def forward(self, pc, return_feature=False):
        # normalize pc here!
        pc = scale_to_unit_cube_torch(pc)
        if self.dataset.startswith("modelnet40"):
            pc = rotate_shape_tensor(pc, 'x', np.pi/2)
        pc = pc.permute(0, 2, 1).contiguous()
        logit = self.model(pc, return_feature)
        return logit


class DGCNN(nn.Module):

    def __init__(self, task, dataset):
        super().__init__()
        self.task = task
        self.dataset = dataset

        if task == "cls":
            num_classes = DATASET_NUM_CLASS[dataset]
            # default arguments
            class Args:
                def __init__(self):
                    self.k = 20
                    self.emb_dims = 1024
                    self.dropout = 0.5
                    self.leaky_relu = 1
            args = Args()
            self.model = DGCNN_original(args, output_channels=num_classes)

        else:
            assert False