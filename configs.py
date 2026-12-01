from yacs.config import CfgNode as CN

_C = CN()
# -----------------------------------------------------------------------------
# EXPERIMENT
# -----------------------------------------------------------------------------
_C.EXP = CN()
_C.EXP.EXP_ID = ""
_C.EXP.SEED = 0
_C.EXP.TASK = 'cls'
_C.EXP.DATASET = 'modelnet40'
_C.EXP.MODEL_NAME = 'mv'
_C.EXP.LOSS_NAME = 'cross_entropy'
_C.EXP.OPTIMIZER = 'vanilla'
_C.EXP.METRIC = 'acc'
#------------------------------------------------------------------------------
# Extra Experiment Parameters
#------------------------------------------------------------------------------
_C.EXP_EXTRA = CN()
_C.EXP_EXTRA.no_val = True
_C.EXP_EXTRA.no_test = False
_C.EXP_EXTRA.val_eval_freq = 1
_C.EXP_EXTRA.test_eval_freq = 1
_C.EXP_EXTRA.save_ckp = 25
# -----------------------------------------------------------------------------
# DATALOADER (contains things common across the datasets)
# -----------------------------------------------------------------------------
_C.DATALOADER = CN()
_C.DATALOADER.batch_size = 60
_C.DATALOADER.num_workers = 0
# -----------------------------------------------------------------------------
# TRAINING DETAILS (contains things common across the training)
# -----------------------------------------------------------------------------
_C.TRAIN = CN()
_C.TRAIN.num_epochs = 300
_C.TRAIN.learning_rate = 1e-3
_C.TRAIN.lr_decay_factor = 0.5
_C.TRAIN.lr_reduce_patience = 10
_C.TRAIN.l2 = 0.0
_C.TRAIN.early_stop = 100
_C.TRAIN.lr_clip = 0.00001
#-----------------------------------------------------------------------------
# MODELNET40
#-----------------------------------------------------------------------------
_C.DATALOADER.MODELNET40 = CN()
_C.DATALOADER.MODELNET40.train_data_path = './data/modelnet40_ply_hdf5_2048/train_files.txt'
_C.DATALOADER.MODELNET40.valid_data_path = './data/modelnet40_ply_hdf5_2048/train_files.txt'
_C.DATALOADER.MODELNET40.test_data_path  = './data/modelnet40_ply_hdf5_2048/test_files.txt'
_C.DATALOADER.MODELNET40.num_points      = 1024
#-----------------------------------------------------------------------------
# ShapeNet
#-----------------------------------------------------------------------------
_C.DATALOADER.ShapeNet = CN()
_C.DATALOADER.ShapeNet.train_data_path = './data/shapenet/shapenetcorev2_hdf5_2048/train_files.txt'
_C.DATALOADER.ShapeNet.valid_data_path = './data/shapenet/shapenetcorev2_hdf5_2048/val_files.txt'
_C.DATALOADER.ShapeNet.test_data_path  = './data/shapenet/shapenetcorev2_hdf5_2048/test_files.txt'
_C.DATALOADER.ShapeNet.num_points      = 1024
#-----------------------------------------------------------------------------
# ScanObjectNN
#-----------------------------------------------------------------------------
_C.DATALOADER.ScanObjectNN = CN()
_C.DATALOADER.ScanObjectNN.train_data_path = './data/scanobjectnn/h5_files/main_split/training_objectdataset.h5'
_C.DATALOADER.ScanObjectNN.valid_data_path = './data/scanobjectnn/h5_files/main_split/test_objectdataset.h5'
_C.DATALOADER.ScanObjectNN.test_data_path  = './data/scanobjectnn/h5_files/main_split/test_objectdataset.h5'
_C.DATALOADER.ScanObjectNN.num_points      = 1024
#-----------------------------------------------------------------------------
# ScanObjectNN_nobg
#-----------------------------------------------------------------------------
_C.DATALOADER.ScanObjectNN_nobg = CN()
_C.DATALOADER.ScanObjectNN_nobg.train_data_path = './data/scanobjectnn/h5_files/main_split_nobg/training_objectdataset.h5'
_C.DATALOADER.ScanObjectNN_nobg.valid_data_path = './data/scanobjectnn/h5_files/main_split_nobg/test_objectdataset.h5'
_C.DATALOADER.ScanObjectNN_nobg.test_data_path  = './data/scanobjectnn/h5_files/main_split_nobg/test_objectdataset.h5'
_C.DATALOADER.ScanObjectNN_nobg.num_points      = 1024
#-----------------------------------------------------------------------------
# MODELNET40_C
#-----------------------------------------------------------------------------
_C.DATALOADER.MODELNET40_C = CN()
_C.DATALOADER.MODELNET40_C.test_data_path  = './data/modelnet40_c/'
_C.DATALOADER.MODELNET40_C.corruption      = 'uniform'
_C.DATALOADER.MODELNET40_C.severity        = 5
# ----------------------------------------------------------------------------
# ScanObjectNN_C
_C.DATALOADER.ScanObjectNNC = CN()
_C.DATALOADER.ScanObjectNNC.test_data_path  = './data/scanobjectnn_c/'
_C.DATALOADER.ScanObjectNNC.corruption      = 'uniform'
_C.DATALOADER.ScanObjectNNC.severity        = 5
# -----------------------------------------------------------------------------
# ScanObjectNN_C
_C.DATALOADER.ScanObjectNN_nobg_C = CN()
_C.DATALOADER.ScanObjectNN_nobg_C.test_data_path  = './data/scanobjectnn_nobg_c/'
_C.DATALOADER.ScanObjectNN_nobg_C.corruption      = 'uniform'
_C.DATALOADER.ScanObjectNN_nobg_C.severity        = 5
# -----------------------------------------------------------------------------
# ShapeNet_C
_C.DATALOADER.ShapeNetC = CN()
_C.DATALOADER.ShapeNetC.test_data_path  = './data/shapenet_c/'
_C.DATALOADER.ShapeNetC.corruption      = 'uniform'
_C.DATALOADER.ShapeNetC.severity        = 5
# MODEL
# -----------------------------------------------------------------------------
# PointDA10
#-----------------------------------------------------------------------------
_C.DATALOADER.PointDA10 = CN()
_C.DATALOADER.PointDA10.train_data_path = './data/PointDA10/'
_C.DATALOADER.PointDA10.valid_data_path = './data/PointDA10/'
_C.DATALOADER.PointDA10.test_data_path  = './data/PointDA10/'
_C.DATALOADER.PointDA10.num_points      = 1024
_C.MODEL = CN()
# -----------------------------------------------------------------------------
# MV MODEL
# -----------------------------------------------------------------------------
_C.MODEL.MV = CN()
_C.MODEL.MV.backbone = 'resnet18'
_C.MODEL.MV.feat_size = 16
# -----------------------------------------------------------------------------
# RSCNN MODEL
# -----------------------------------------------------------------------------
_C.MODEL.RSCNN = CN()
_C.MODEL.RSCNN.ssn_or_msn = True
# -----------------------------------------------------------------------------
# PN2 MODEL
# -----------------------------------------------------------------------------
_C.MODEL.PN2 = CN()
_C.MODEL.PN2.version_cls = 1.0

_C.AUG = CN()
_C.AUG.NAME = 'none'
_C.AUG.BETA = 1.
_C.AUG.PROB = 0.5
_C.AUG.MIXUPRATE = 0.4
_C.AUG.LMAX = 15
_C.AUG.ITER = 5
_C.AUG.TAO = 2
_C.AUG.FIXED_LMAX = False

_C.ADAPT = CN()
_C.ADAPT.METHOD = 'none'
_C.ADAPT.ITER = 1



def get_cfg_defaults():
  """Get a yacs CfgNode object with default values for my_project."""
  # Return a clone so that the defaults will not be altered
  # This is for the "local variable" use pattern
  return _C.clone()
