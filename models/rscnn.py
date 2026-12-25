import torch
import torch.nn as nn
import torch.nn.functional as F
from rs_cnn.models import RSCNN_MSN_Seg, RSCNN_SSN_Cls
from all_utils import DATASET_NUM_CLASS
from pc_utils import *


class RSCNN(nn.Module):
    def __init__(self, task, dataset, ssn_or_msn):
        super().__init__()
        self.task = task
        self.dataset = dataset
        num_classes = DATASET_NUM_CLASS[self.dataset]
        if self.task == 'cls':
            assert ssn_or_msn

            rscnn_params = {
                'num_classes':num_classes,
                'input_channels': 0,
                'relation_prior': 1,
                'use_xyz': True
            }
            self.model = RSCNN_SSN_Cls(**rscnn_params)
        else:
            assert False

    def forward(self, pc, cls=None, return_feature=False):
        pc = pc.cuda()
        pc = scale_to_unit_sphere_torch(pc)
        if self.task == 'cls':
            assert cls is None
            out = {'logit': self.model(pc, return_feature)}
        else:
            assert False
        return out
