import numpy as np
import torch

def scale_to_unit_cube_torch(x, only_mean=False, no_mean=False):
    """
    Input:
       x: pointcloud data, [B, N=1024, C=3]
    Return:
       A point cloud scaled to unit cube
    """
    assert len(x.shape) == 3
    if len(x) == 0:
        return x
    if not no_mean:
        centroid = torch.mean(x, dim=1, keepdim=True)
        x = x - centroid
    if not only_mean:
        furthest_distance = torch.max(
            torch.sqrt(torch.sum(x**2, dim=-1, keepdim=True)), dim=1, keepdim=True
        ).values  # B x 1 x 1
        x = x / furthest_distance
    return x

# source: https://github.com/charlesq34/pointnet2/blob/74bb67f3702e8aec55a7b8765dd728b18456030c/utils/provider.py#L187-L198
def jitter_point_cloud(batch_data, sigma=0.01, clip=0.05):
    """ Randomly jitter points. jittering is per point.
        Input:
          BxNx3 array, original batch of point clouds
        Return:
          BxNx3 array, jittered batch of point clouds
    """
    B, N, C = batch_data.shape
    assert(clip > 0)
    jittered_data = np.clip(sigma * np.random.randn(B, N, C), -1*clip, clip)
    jittered_data += batch_data
    return jittered_data

def scale_to_unit_sphere_torch(x, only_mean=False, no_mean=False):
    """
    Input:
       x: pointcloud data, [B, N=1024, C=3]
    Return:
       A point cloud scaled to unit sphere
    """
    assert len(x.shape) == 3
    if len(x) == 0:
        return x
    if not no_mean:
        centroid = torch.mean(x, dim=1, keepdim=True)
        x = x - centroid
    if not only_mean:

        distances = torch.sqrt(torch.sum(x**2, dim=-1, keepdim=True))  # [B, N, 1]
        max_distance = torch.max(distances, dim=1, keepdim=True).values  # [B, 1, 1]
        x = x / max_distance
    return x

def jitter_pointcloud(pointcloud, sigma=0.01, clip=0.02):
    """
    Input:
        pointcloud: pointcloud data, [B, C, N]
        sigma:
        clip:
    Return:
        A jittered shape
    """
    # N, C = pointcloud.shape
    pointcloud += np.clip(sigma * np.random.randn(*pointcloud.shape), -clip, clip)
    return pointcloud.astype("float32")

def random_rotate_one_axis_cuda(X, axis=None):
    """
    Apply random rotation about one randomly chosen axis (CUDA加速版)
    Input:
        X: 点云数据，形状 [B, 3, N] (PyTorch Tensor)
        axis: 旋转轴 ("x", "y", "z")，如果为None则随机选择一个轴
    Return:
        旋转后的点云 (PyTorch Tensor)
    """
    device = X.device

    # 随机选择旋转轴（若未指定）
    if axis is None:
        axis_idx = torch.randint(0, 4, (1,), device=device).item()
        axis = ["x", "y", "z", "0"][axis_idx]

    if axis == "0":
        return X.clone()

    X = X.permute(0, 2, 1).contiguous()
    # 生成随机旋转角
    rotation_angle = torch.rand(1, device=device) * 2 * torch.pi
    cosval = torch.cos(rotation_angle)
    sinval = torch.sin(rotation_angle)

    # 构建旋转矩阵
    batch_size = X.size(0)
    if axis == "x":
        R = torch.tensor([[1, 0, 0],
                          [0, cosval, -sinval],
                          [0, sinval, cosval]], device=device).repeat(batch_size, 1, 1)
    elif axis == "y":
        R = torch.tensor([[cosval, 0, sinval],
                          [0, 1, 0],
                          [-sinval, 0, cosval]], device=device).repeat(batch_size, 1, 1)
    elif axis == "z":
        R = torch.tensor([[cosval, -sinval, 0],
                          [sinval, cosval, 0],
                          [0, 0, 1]], device=device).repeat(batch_size, 1, 1)

    # 执行批量矩阵乘法
    X_rotated = torch.bmm(R, X)  # [B,3,3] @ [B,3,N] -> [B,3,N]
    return X_rotated.permute(0,2,1).contiguous()

def random_rotate_one_axis(X, axis):
    """
    Apply random rotation about one axis
    Input:
        x: pointcloud data, [B, C, N]
        axis: axis to do rotation about
    Return:
        A rotated shape
    """
    rotation_angle = np.random.uniform() * 2 * np.pi
    cosval = np.cos(rotation_angle)
    sinval = np.sin(rotation_angle)
    if axis == "x":
        R_x = [[1, 0, 0], [0, cosval, -sinval], [0, sinval, cosval]]
        X = np.matmul(X, R_x)
    elif axis == "y":
        R_y = [[cosval, 0, sinval], [0, 1, 0], [-sinval, 0, cosval]]
        X = np.matmul(X, R_y)
    else:
        R_z = [[cosval, -sinval, 0], [sinval, cosval, 0], [0, 0, 1]]
        X = np.matmul(X, R_z)
    return X.astype("float32")

def rotate_pc(pointcloud, reverse=False):
    if reverse:
        pointcloud = rotate_shape(pointcloud, "x", np.pi / 2)
    else:
        pointcloud = rotate_shape(pointcloud, "x", -np.pi / 2)
    return pointcloud

def rotate_shape(x, axis, angle):
    """
    Input:
        x: pointcloud data, [B, C, N]
        axis: axis to do rotation about
        angle: rotation angle
    Return:
        A rotated shape
    """
    R_x = np.asarray(
        [
            [1, 0, 0],
            [0, np.cos(angle), -np.sin(angle)],
            [0, np.sin(angle), np.cos(angle)],
        ]
    )
    R_y = np.asarray(
        [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ]
    )
    R_z = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )

    if axis == "x":
        return x.dot(R_x).astype("float32")
    elif axis == "y":
        return x.dot(R_y).astype("float32")
    else:
        return x.dot(R_z).astype("float32")

def scale(pc, scale_mode):
    pc = pc - pc.mean(0, keepdims=True)
    if scale_mode == "unit_std":
        pc /= np.std(pc)
    elif scale_mode == "unit_val":
        pc /= np.amax(np.abs(pc))
    elif scale_mode == "unit_norm":
        pc = scale_to_unit_cube(pc)
    else:
        raise ValueError("UNDEFINED SCALE MODE")
    return pc

def scale_to_unit_cube(x):
    """
    Input:
       x: pointcloud data, [B, C, N]
    Return:
       A point cloud scaled to unit cube
    """
    if len(x) == 0:
        return x
    centroid = np.mean(x, axis=0)
    x -= centroid
    furthest_distance = np.max(np.sqrt(np.sum(x**2, axis=-1)))
    x /= furthest_distance
    return x

def farthest_point_sample_np(xyz, norm_curv=None, npoint=1024):
    """
    Input:
        xyz: pointcloud data, [B, C, N]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """

    B, C, N = xyz.shape
    centroids = np.zeros((B, npoint), dtype=np.int64)
    distance = np.ones((B, N)) * 1e10
    farthest = np.random.randint(0, N, (B,), dtype=np.int64)
    batch_indices = np.arange(B, dtype=np.int64)
    centroids_vals = np.zeros((B, C, npoint))
    centroids_norm_curv_vals = None
    if norm_curv is not None:
        centroids_norm_curv_vals = np.zeros((B, norm_curv.shape[1], npoint))
    for i in range(npoint):
        centroids[:, i] = farthest  # save current chosen point index
        centroid = xyz[batch_indices, :, farthest].reshape(
            B, C, 1
        )  # get the current chosen point value
        centroids_vals[:, :, i] = centroid[:, :, 0].copy()
        if norm_curv is not None:
            centroid_norm_curv = norm_curv[batch_indices, :, farthest].reshape(B, -1, 1)
            centroids_norm_curv_vals[:, :, i] = centroid_norm_curv[:, :, 0].copy()
        dist = np.sum(
            (xyz - centroid) ** 2, 1
        )  # euclidean distance of points from the current centroid
        mask = (
            dist < distance
        )  # save index of all point that are closer than the current max distance
        distance[mask] = dist[
            mask
        ]  # save the minimal distance of each point from all points that were chosen until now
        farthest = np.argmax(
            distance, axis=1
        )  # get the index of the point farthest away
    return centroids, centroids_vals, centroids_norm_curv_vals

# source: https://github.com/charlesq34/pointnet2/blob/74bb67f3702e8aec55a7b8765dd728b18456030c/utils/provider.py#L32-L50
def rotate_point_cloud(batch_data):
    """ Randomly rotate the point clouds to augument the dataset
        rotation is per shape based along up direction
        Input:
          BxNx3 array, original batch of point clouds
        Return:
          BxNx3 array, rotated batch of point clouds
    """
    rotated_data = np.zeros(batch_data.shape, dtype=np.float32)
    for k in range(batch_data.shape[0]):
        rotation_angle = np.random.uniform() * 2 * np.pi
        cosval = np.cos(rotation_angle)
        sinval = np.sin(rotation_angle)
        rotation_matrix = np.array([[cosval, 0, sinval],
                                    [0, 1, 0],
                                    [-sinval, 0, cosval]])
        shape_pc = batch_data[k, ...]
        rotated_data[k, ...] = np.dot(shape_pc.reshape((-1, 3)), rotation_matrix)
    return rotated_data

def rotate_shape_tensor(x, axis, angle):
    """
    Input:
        x: pointcloud data, [B, C, N]
        axis: axis to do rotation about
        angle: rotation angle
    Return:
        A rotated shape
    """
    if axis == "x":
        R_x = torch.tensor(
            [
                [
                    [1, 0, 0],
                    [0, np.cos(angle), -np.sin(angle)],
                    [0, np.sin(angle), np.cos(angle)],
                ]
            ]
        ).to(
            x
        )  # 1 x 3 x 3
        return x @ R_x
    elif axis == "y":
        R_y = torch.tensor(
            [
                [
                    [np.cos(angle), 0, np.sin(angle)],
                    [0, 1, 0],
                    [-np.sin(angle), 0, np.cos(angle)],
                ]
            ]
        ).to(x)
        return x @ R_y
    else:
        R_z = torch.tensor(
            [
                [
                    [np.cos(angle), -np.sin(angle), 0],
                    [np.sin(angle), np.cos(angle), 0],
                    [0, 0, 1],
                ]
            ]
        ).to(x)
        return x @ R_z



# source: https://github.com/WangYueFt/dgcnn/blob/master/pytorch/data.py
def translate_pointcloud(pointcloud):
    xyz1 = np.random.uniform(low=2./3., high=3./2., size=[3])
    xyz2 = np.random.uniform(low=-0.2, high=0.2, size=[3])

    translated_pointcloud = np.add(np.multiply(pointcloud, xyz1), xyz2).astype('float32')
    return translated_pointcloud

# based on https://github.com/Yochengliu/Relation-Shape-CNN/blob/master/data/data_utils.py#L81
class PointcloudScaleAndTranslate(object):
    def __init__(self, scale_low=2. / 3., scale_high=3. / 2., translate_range=0.2):
        self.scale_low = scale_low
        self.scale_high = scale_high
        self.translate_range = translate_range

    def __call__(self, pc):
        bsize = pc.size()[0]
        dim = pc.size()[-1]

        for i in range(bsize):
            xyz1 = np.random.uniform(low=self.scale_low, high=self.scale_high, size=[dim])
            xyz2 = np.random.uniform(low=-self.translate_range, high=self.translate_range, size=[dim])

            pc[i, :, 0:3] = torch.mul(pc[i, :, 0:3], torch.from_numpy(xyz1).float().cuda()) + torch.from_numpy(
                xyz2).float().cuda()

        return pc