import glob
import random
from pc_utils import *
import h5py
import numpy as np
import scipy
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os

from tqdm import tqdm

from pc_utils import (rotate_point_cloud, PointcloudScaleAndTranslate)

from dgcnn.pytorch.data import ModelNet40 as ModelNet


# distilled from the following sources:
# https://github.com/Yochengliu/Relation-Shape-CNN/blob/master/data/ModelNet40Loader.py
# https://github.com/Yochengliu/Relation-Shape-CNN/blob/master/train_cls.py
NUM_POINTS = 1024
class ModelNet40(Dataset):
    def __init__(self, split, train_data_path,
                 valid_data_path, test_data_path, num_points):
        self.split = split
        self.data_path = {
            "train": train_data_path,
            "valid": valid_data_path,
            "test":  test_data_path
        }[self.split]

        dgcnn_params = {
            'partition': 'train' if split in ['train', 'valid'] else 'test',
            'num_points': num_points,
            "data_path":  self.data_path
        }
        self.dataset = ModelNet(**dgcnn_params)

    def __len__(self):
        return self.dataset.__len__()

    def __getitem__(self, idx):
        pc, label = self.dataset.__getitem__(idx)
        return {'pc': pc, 'label': label.item()}

def load_data(data_path, corruption, severity):
    DATA_DIR = os.path.join(data_path, f'data_{corruption}_{severity}.npy')
    LABEL_DIR = os.path.join(data_path, 'label.npy')
    all_data = np.load(DATA_DIR)
    all_label = np.load(LABEL_DIR)
    return all_data, all_label

class ScanObjectNN(Dataset):
    def __init__(self, split, train_data_path,
                 valid_data_path, test_data_path, num_points):
        self.split = split
        self.data_path = {
            "train": train_data_path,
            "valid": valid_data_path,
            "test":  test_data_path
        }[self.split]

        dgcnn_params = {
            'partition': 'train' if split in ['train', 'valid'] else 'test',
            'num_points': num_points,
            "data_path":  self.data_path
        }
        self.dataset = scannbjectnn(**dgcnn_params)

    def __len__(self):
        return self.dataset.__len__()

    def __getitem__(self, idx):
        pc, label = self.dataset.__getitem__(idx)
        return {'pc': pc, 'label': label.item()}

class scannbjectnn(Dataset):
    def __init__(self, num_points, data_path, partition='train'):
        self.data, self.label = load_scanobjectnn_data(data_path)
        self.num_points = num_points
        self.partition = partition

    def __getitem__(self, item):
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item]
        if self.partition == 'train':
            pointcloud = translate_pointcloud(pointcloud)
            np.random.shuffle(pointcloud)
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]

class ScanObjectNN_nobg(Dataset):
    def __init__(self, split, train_data_path,
                 valid_data_path, test_data_path, num_points):
        self.split = split
        self.data_path = {
            "train": train_data_path,
            "valid": valid_data_path,
            "test":  test_data_path
        }[self.split]

        dgcnn_params = {
            'partition': 'train' if split in ['train', 'valid'] else 'test',
            'num_points': num_points,
            "data_path":  self.data_path
        }
        self.dataset = scannbjectnn_nobg(**dgcnn_params)

    def __len__(self):
        return self.dataset.__len__()

    def __getitem__(self, idx):
        pc, label = self.dataset.__getitem__(idx)
        return {'pc': pc, 'label': label.item()}

class scannbjectnn_nobg(Dataset):
    def __init__(self, num_points, data_path, partition='train'):
        self.data, self.label = load_scanobjectnn_data(data_path)
        self.num_points = num_points
        self.partition = partition

    def __getitem__(self, item):
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item]
        if self.partition == 'train':
            pointcloud = translate_pointcloud(pointcloud)
            np.random.shuffle(pointcloud)
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]

def load_scanobjectnn_data(h5_name):
    # BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    all_data = []
    all_label = []
    f = h5py.File(h5_name, mode="r")
    data = f['data'][:].astype('float32')
    label = f['label'][:].astype('int64')
    f.close()
    all_data.append(data)
    all_label.append(label)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    return all_data, all_label


def translate_pointcloud(pointcloud):
    xyz1 = np.random.uniform(low=2. / 3., high=3. / 2., size=[3])
    xyz2 = np.random.uniform(low=-0.2, high=0.2, size=[3])

    translated_pointcloud = np.add(np.multiply(pointcloud, xyz1), xyz2).astype('float32')
    return translated_pointcloud

class ModelNet40C(Dataset):
    def __init__(self, split, test_data_path,corruption,severity):
        assert split == 'test'
        self.split = split
        self.data_path = {
            "test":  test_data_path
        }[self.split]
        self.corruption = corruption
        self.severity = severity

        self.data, self.label = load_data(self.data_path, self.corruption, self.severity)
        # self.num_points = num_points,, self.u, self.gft_data, self.v
        self.partition =  'test'

    def __getitem__(self, item):
        pointcloud = self.data[item]  # [:self.num_points]
        label = self.label[item]
        # gft_data = self.gft_data[item][:, :3]
        # v = self.v[item]
        # u = self.u[item], 'u': u
        # ind = item, 'gft_data': gft_data, 'v': v
        return {'pc': pointcloud, 'label': label.item()}  #

    def __len__(self):
        return self.data.shape[0]


class ScanObjectNNC(Dataset):
    def __init__(self, split='test', test_data_path="./data/scanobjectnn_c/", train_data_path="./data/scanobjectnn_c/", corruption="uniform", severity=5):
        self.corruption = corruption
        self.severity = severity
        self.data_path = {
            "test":  test_data_path,
            "train": train_data_path
        }[split]
        self.data, self.label= load_data_c(self.data_path, self.corruption, self.severity)
    #, self.gft_data, self.v

    def __getitem__(self, item):
        pointcloud = self.data[item]
        label = self.label[item]
        # gft_data = self.gft_data[item][:, :3]
        # v = self.v[item]
        # u = self.u[item], 'u': u, 'gft_data': gft_data, 'v': v
        return {'pc': pointcloud, 'label': label.item()}

    def __len__(self):
        return self.data.shape[0]

def load_data_c(data_path, corruption, severity):
    DATA_DIR = os.path.join(data_path, f'data_{corruption}_{severity}.npy')
    LABEL_DIR = os.path.join(data_path, 'label.npy')
    all_data = np.load(DATA_DIR)
    all_label = np.load(LABEL_DIR)
    return all_data, all_label

class ScanObjectNN_nobg_C(Dataset):
    def __init__(self, split='test', test_data_path="./data/scanobjectnn_c/", train_data_path="./data/scanobjectnn_c/", corruption="uniform", severity=5):
        self.corruption = corruption
        self.severity = severity
        self.data_path = {
            "test":  test_data_path,
            "train": train_data_path
        }[split]
        self.data, self.label= load_data_nobg_c(self.data_path, self.corruption, self.severity)

    def __getitem__(self, item):
        pointcloud = self.data[item]
        label = self.label[item]
        return {'pc': pointcloud, 'label': label.item()}

    def __len__(self):
        return self.data.shape[0]

def load_data_nobg_c(data_path, corruption, severity):
    DATA_DIR = os.path.join(data_path, f'data_{corruption}_{severity}.npy')
    LABEL_DIR = os.path.join(data_path, 'label.npy')
    all_data = np.load(DATA_DIR)
    all_label = np.load(LABEL_DIR)
    return all_data, all_label

class ShapeNet(Dataset):
    def __init__(self, split, train_data_path,
                 valid_data_path, test_data_path, num_points):
        self.split = split
        self.data_path = {
            "train": train_data_path,
            "valid": valid_data_path,
            "test":  test_data_path
        }[self.split]

        dgcnn_params = {
            'partition': 'train' if split in ['train', 'valid'] else 'test',
            'num_points': num_points,
            "data_path":  self.data_path
        }
        self.dataset = Shapenet(**dgcnn_params)

    def __len__(self):
        return self.dataset.__len__()

    def __getitem__(self, idx):
        pc, label = self.dataset.__getitem__(idx)
        return {'pc': pc, 'label': label.item()}


def load_shapenet(partition, data_dir='./data/shapenet'):
    shapenet_dir = os.path.join(data_dir, 'shapenetcorev2_hdf5_2048')
    shapenet_file = os.path.join(shapenet_dir, f"{partition}_files.txt")
    with open(shapenet_file, "r") as f:
        shapenet_paths = [l.strip() for l in f.readlines()]
    data = []
    labels = []
    for shapenet_path in shapenet_paths:
        shapenet_path = os.path.join(data_dir, shapenet_path)
        test_h5 = h5py.File(shapenet_path, "r")

        data.append(test_h5["data"][:])
        labels.append(test_h5["label"][:])

    data = np.concatenate(data)
    labels = np.concatenate(labels)
    return data, labels


class Shapenet(Dataset):
    def __init__(self, num_points, data_path, partition='train'):
        self.data, self.label = load_shapenet(partition)
        self.num_points = num_points
        self.partition = partition

    def __getitem__(self, item):
        pointcloud = self.data[item]
        label = self.label[item]
        if self.partition == 'train':
            pointcloud = translate_pointcloud(pointcloud)
            np.random.shuffle(pointcloud)
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]

class ShapeNetC(Dataset):
    def __init__(self, split='test', test_data_path="./data/shapenet_c/", train_data_path="./data/shapenet_c/", corruption="uniform", severity=5):
        self.corruption = corruption
        self.severity = severity
        self.data_path = {
            "test":  test_data_path,
            "train": train_data_path
        }[split]
        self.data, self.label= load_shapenetc(self.data_path, self.corruption, self.severity)
    #, self.gft_data, self.v

    def __getitem__(self, item):
        pointcloud = self.data[item]
        label = self.label[item]
        # gft_data = self.gft_data[item][:, :3]
        # v = self.v[item]
        # u = self.u[item], 'u': u, 'gft_data': gft_data, 'v': v
        return {'pc': pointcloud, 'label': label.item()}

    def __len__(self):
        return self.data.shape[0]

def load_shapenetc(data_path, corruption, severity):
    DATA_DIR = os.path.join(data_path, f'data_{corruption}_{severity}.npy')
    LABEL_DIR = os.path.join(data_path, 'label.npy')
    all_data = np.load(DATA_DIR)
    all_label = np.load(LABEL_DIR)
    return all_data, all_label



class PointDA10(Dataset):
    def __init__(self, args, partition):
        super().__init__()
        self.dataset = args.dataset
        self.partition = partition

        self.label_to_idx = self.get_label_to_idx(args)
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        self.pc_list, self.label_list, self.gft_data, self.v = self.get_data(args, partition)
        #
        unique, counts = np.unique(self.label_list, return_counts=True)
        print(
            f"number of {partition} examples in {args.dataset} : {str(len(self.pc_list))}"
        )
        print(
            f"Occurrences count of classes in {args.dataset} {partition} set: {str(dict(zip(unique, counts)))}"
        )

    def get_label_to_idx(self, args):
        dataset_dir = args.dataset_dir + '/' + args.dataset
        npy_list = sorted(
            glob.glob(os.path.join(dataset_dir, "*", "train", "*.npy"))
        )
        label_to_idx = {
            label: idx
            for idx, label in enumerate(
                list(np.unique([_dir.split("/")[-3] for _dir in npy_list]))
            )
        }
        return label_to_idx

    def get_data(self, args, partition):
        partition_dir = (
            "train" if partition in ["train", "train_all", "val"] else partition
        )
        if args.dataset in ["modelnet", "shapenet"]:
            pc_list, label_list = [], []

            dataset_dir = args.dataset_dir + '/' + args.dataset
            npy_list = sorted(
                glob.glob(os.path.join(dataset_dir, "*", partition_dir, "*.npy"))
            )
            for _dir in npy_list:
                pc_list.append(_dir)
                label_list.append(self.label_to_idx[_dir.split("/")[-3]])
            pc_list = np.array(pc_list)
            label_list = np.asarray(label_list)

            GFT_DATA_DIR = os.path.join(args.dataset_dir, 'gft_cache', args.dataset,
                                        'gft_' + args.dataset + '.npy')
            GFT_v_DATA_DIR = os.path.join(args.dataset_dir, 'gft_cache', args.dataset,
                                        'v_' + args.dataset + '.npy')
            all_gft_data = np.load(GFT_DATA_DIR)
            all_v = np.load(GFT_v_DATA_DIR)
        else:
            pc_list, label_list , all_gft_data, all_v = self.load_scannet(partition_dir, args)
        #
        if partition == "train":
            idx_list = np.asarray(
                [i for i in range(len(pc_list)) if i % 10 < 8]
            ).astype(int)
        elif partition == "val":
            idx_list = np.asarray(
                [i for i in range(len(pc_list)) if i % 10 >= 8]
            ).astype(int)
        else:  # train_all, test
            idx_list = np.asarray(range(len(pc_list))).astype(int)

        return pc_list[idx_list], label_list[idx_list], all_gft_data, all_v
    #
    def load_scannet(self, partition, args):
        dataset_dir = args.dataset_dir + '/' + args.dataset

        all_data, all_label = [], []
        for h5_name in sorted(
            glob.glob(os.path.join(dataset_dir, f"{partition}_*.h5"))
        ):
            f = h5py.File(h5_name, "r")
            data = f["data"][:]
            label = f["label"][:]
            f.close()
            all_data.append(data)
            all_label.append(label)
        all_data = np.concatenate(all_data, axis=0)
        all_label = np.concatenate(all_label, axis=0)
        GFT_DATA_DIR = os.path.join(args.dataset_dir, 'gft_cache', args.dataset,
                                    'gft_' + args.dataset + '.npy')
        GFT_v_DATA_DIR = os.path.join(args.dataset_dir, 'gft_cache', args.dataset,
                                      'v_' + args.dataset + '.npy')
        all_gft_data = np.load(GFT_DATA_DIR)
        all_v = np.load(GFT_v_DATA_DIR)
        return np.array(all_data).astype("float32"), np.array(all_label).astype("int64"), all_gft_data, all_v

    def __getitem__(self, item):
        pointcloud_norm_curv = (
            np.load(self.pc_list[item]).astype(np.float32)
            if isinstance(self.pc_list[item], str)
            else self.pc_list[item].astype(np.float32)
        )
        pointcloud = pointcloud_norm_curv[:, :3]
        norm_curv = pointcloud_norm_curv[:, 3:]
        label = np.copy(self.label_list[item])

        if (
            self.dataset == "shapenet" and label.item(0) != self.label_to_idx["plant"]
        ) or self.dataset == "scannet":
            pointcloud = rotate_pc(pointcloud)

        if pointcloud.shape[0] > NUM_POINTS:
            pointcloud = np.swapaxes(np.expand_dims(pointcloud, 0), 1, 2)
            norm_curv = np.swapaxes(np.expand_dims(norm_curv, 0), 1, 2)
            _, pointcloud, norm_curv = farthest_point_sample_np(
                pointcloud, norm_curv, NUM_POINTS
            )
            pointcloud = np.swapaxes(pointcloud.squeeze(), 1, 0).astype("float32")
            norm_curv = np.swapaxes(norm_curv.squeeze(), 1, 0).astype("float32")

        N = len(pointcloud)
        mask = np.ones((max(NUM_POINTS, N), 1)).astype(pointcloud.dtype)
        mask[N:] = 0
        ind = np.arange(len(pointcloud))

        while len(pointcloud) < NUM_POINTS:
            chosen = np.arange(N)
            np.random.shuffle(chosen)
            chosen = chosen[: NUM_POINTS - len(pointcloud)]
            pointcloud = np.concatenate((pointcloud, pointcloud[chosen]), axis=0)
            ind = np.concatenate((ind, chosen), axis=0)
            norm_curv = np.concatenate((norm_curv, norm_curv[chosen]), axis=0)

        gft_data = self.gft_data[item][:, :3]
        v = self.v[item]
        return {'pc': pointcloud, 'label': label.item(), 'gft_data': gft_data, 'v': v}
    #
    def __len__(self):
        return len(self.pc_list)

class ElasticDistortion:
    def __init__(
        self, apply_distorsion=True, granularity=[0.2, 0.8], magnitude=[0.4, 1.6]
    ):
        assert len(magnitude) == len(granularity)
        self._apply_distorsion = apply_distorsion
        self._granularity = granularity
        self._magnitude = magnitude

    @staticmethod
    def elastic_distortion(coords, granularity, magnitude):
        if not isinstance(coords, np.ndarray):
            coords = coords.numpy()
        blurx = np.ones((3, 1, 1, 1)).astype("float32") / 3
        blury = np.ones((1, 3, 1, 1)).astype("float32") / 3
        blurz = np.ones((1, 1, 3, 1)).astype("float32") / 3
        coords_min = coords.min(0)

        # Create Gaussian noise tensor of the size given by granularity.
        noise_dim = ((coords - coords_min).max(0) // granularity).astype(int) + 3
        noise = np.random.randn(*noise_dim.tolist(), 3).astype(np.float32)

        # Smoothing.
        for _ in range(2):
            noise = scipy.ndimage.filters.convolve(
                noise, blurx, mode="constant", cval=0
            )
            noise = scipy.ndimage.filters.convolve(
                noise, blury, mode="constant", cval=0
            )
            noise = scipy.ndimage.filters.convolve(
                noise, blurz, mode="constant", cval=0
            )

        # Trilinear interpolate noise filters for each spatial dimensions.
        ax = [
            np.linspace(d_min, d_max, d)
            for d_min, d_max, d in zip(
                coords_min - granularity,
                coords_min + granularity * (noise_dim - 2),
                noise_dim,
            )
        ]
        interp = scipy.interpolate.RegularGridInterpolator(
            ax, noise, bounds_error=0, fill_value=0
        )
        coords = coords + interp(coords) * magnitude
        return coords  # torch.tensor(coords).float()

    def __call__(self, data):
        if self._apply_distorsion:
            if random.random() < 0.95:
                for i in range(len(self._granularity)):
                    data = ElasticDistortion.elastic_distortion(
                        data,
                        self._granularity[i],
                        self._magnitude[i],
                    )
        return data

    def __repr__(self):
        return f"{self.__class__.__name__}(apply_distorsion={self._apply_distorsion}, granularity={self._granularity}, magnitude={self._magnitude})"

def create_dataloader(split, cfg, cmd_args):
    num_workers = cfg.DATALOADER.num_workers
    if cmd_args.corruption == 'upsampling':
        batch_size = min(cfg.DATALOADER.batch_size, 16) if cfg.ADAPT.METHOD == 'gft' else 1
    else:
        batch_size = cfg.DATALOADER.batch_size
    dataset_args = {
        "split": split
    }

    if cfg.EXP.DATASET == "modelnet40":
        dataset_args.update(dict(**cfg.DATALOADER.MODELNET40))
        dataset = ModelNet40(**dataset_args)
    elif cfg.EXP.DATASET == "modelnet40_c":
        dataset_args.update(dict(**cfg.DATALOADER.MODELNET40_C))
        dataset = ModelNet40C(**dataset_args)
    elif cfg.EXP.DATASET == "scanobjectnn_c":
        dataset_args.update(dict(**cfg.DATALOADER.ScanObjectNNC))
        dataset = ScanObjectNNC(**dataset_args)
    elif cfg.EXP.DATASET == "scanobjectnn_nobg_c":
        dataset_args.update(dict(**cfg.DATALOADER.ScanObjectNN_nobg_C))
        dataset = ScanObjectNN_nobg_C(**dataset_args)
    elif cfg.EXP.DATASET == "scanobjectnn":
        dataset_args.update(dict(**cfg.DATALOADER.ScanObjectNN))
        dataset = ScanObjectNN(**dataset_args)
    elif cfg.EXP.DATASET == "scanobjectnn_nobg":
        dataset_args.update(dict(**cfg.DATALOADER.ScanObjectNN_nobg))
        dataset = ScanObjectNN_nobg(**dataset_args)
    elif cfg.EXP.DATASET == "shapenet":
        dataset_args.update(dict(**cfg.DATALOADER.ShapeNet))
        dataset = ShapeNet(**dataset_args)
    elif cfg.EXP.DATASET == "shapenet_c":
        dataset_args.update(dict(**cfg.DATALOADER.ShapeNetC))
        dataset = ShapeNetC(**dataset_args)
    elif cfg.EXP.DATASET == "pointda10":
        dataset = PointDA10(cmd_args, split)
    else:
        assert False

    if "batch_proc" not in dir(dataset):
        dataset.batch_proc = None

    shuffle = (split == "train") or (cfg.EXP.DATASET in ["scanobjectnn_c", "scanobjectnn_nobg_c"])
    return DataLoader(
        dataset,
        batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        drop_last=(split == "train"),#
        pin_memory=(torch.cuda.is_available()) and (not num_workers)
    )

