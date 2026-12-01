import random
import sys

import numpy as np
import torch_harmonics as ths
import torch
from knn_cuda import KNN
from lie_learn.representations.SO3.wigner_d import wigner_D_matrix
from pointnet2_ops import pointnet2_utils
from torch import nn
import torch.nn.functional as F
from all_utils import smooth_loss
from pc_utils import scale_to_unit_sphere_torch
sys.path.append("./emd/")
import emd_module as emd

class LearnableAngles(nn.Module):
    def __init__(self, num_samples=1):
        super().__init__()
        self.alphas = nn.Parameter(torch.rand(num_samples) * 0.2 * np.pi)
        self.betas = nn.Parameter(torch.rand(num_samples) * 0.1 * np.pi)
        self.gammas = nn.Parameter(torch.rand(num_samples) * 0.2 * np.pi)

    def get_euler_angles(self):
        return self.alphas, self.betas, self.gammas

    def sample_rotation(self):
        alphas, betas, gammas = self.get_euler_angles()
        return alphas, betas, gammas

class LearnableQuaternion(nn.Module):
    def __init__(self):
        super(LearnableQuaternion, self).__init__()
        self.quaternion = nn.Parameter(torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32))

    def forward(self):
        return self.quaternion

    def normalize_quaternion(self):
        with torch.no_grad():
            self.quaternion /= torch.norm(self.quaternion)


def generate_awd_psmix_data(point_a, point_b, lmax, alpha, beta, gamma, cfg, device):
    grid, flag, origin = convert_pc_to_grid(point_a, lmax=lmax)
    grid_b, flag_b, origin_b = convert_pc_to_grid(point_b, lmax=lmax)
    sht = ths.RealSHT(grid.size(-2), grid.size(-1), grid="equiangular", lmax=lmax).to(device).float()
    isht = ths.InverseRealSHT(grid.size(-2), grid.size(-1), grid="equiangular", lmax=lmax).to(device).float()
    coffes_a = sht(grid)
    coffes_b = sht(grid_b)
    coffes_full_b = expand_coeffs_to_full_optimized(coffes_b)
    coffes_full_b_rot = rotate_complex_sh_coefficients(coffes_full_b, alpha, beta, gamma, device)
    coffes_b_rot = extract_positive_m_coeffs(coffes_full_b_rot)
    # lam = np.random.beta(1, 1)
    mix_coffes, a, b = stratified_sh_mixup(coffes_a, coffes_b_rot, cfg.AUG.TAO)
    # mix_coffes = lam * coffes_a + (1 - lam) * coffes_b_rot
    grid_mix = isht(mix_coffes)
    pc_mix = convert_grid_to_pc(grid_mix, flag, origin, lmax=lmax, num_point=1024)
    pc_mix = scale_to_unit_sphere_torch(pc_mix)
    return pc_mix, a, b

def update_angles(model, loader, angles, angles_optimizer, cfg, steps=1):
    model.eval()
    angles.train()
    # total_loss = 0
    with torch.enable_grad():
        for _ in range(steps):
            for i, data_batch in enumerate(loader):
                points = data_batch['pc'].cuda()
                target = data_batch['label'].cuda()
                device = points.device
                points = scale_to_unit_sphere_torch(points)
                rand_index = torch.randperm(32).cuda()
                points_b = points[rand_index]
                target_a = target
                target_b = target[rand_index]
                alpha, beta, gamma = angles.alphas, angles.betas, angles.gammas
                # pc_mix, w_a, w_b = generate_awd_psmix_data(points, points_b, 50, alpha, beta,
                #                                            gamma, cfg, device)
                lmax = 50
                pc_mix, w_a, w_b = psmix_patch_emd(points, points_b, alpha, beta,
                                                   gamma, lmax, cfg, device)
                logit = model(pc_mix)['logit']
                if cfg.EXP.MODEL_NAME == 'dgcnn':
                    # loss = -smooth_loss(logit, target)
                    loss = -smooth_loss(logit, target_a) * w_a - smooth_loss(logit, target_b) * w_b
                else:
                    # loss = -F.cross_entropy(logit, target)
                    loss = -F.cross_entropy(logit, target_a) * w_a - F.cross_entropy(logit, target_b) * w_b
                angles_optimizer.zero_grad()
                loss.backward()
                # print(angles.alphas.grad, angles.betas.grad, angles.gammas.grad)
                angles_optimizer.step()
                with torch.no_grad():
                    angles.alphas.copy_(torch.remainder(angles.alphas, 2 * np.pi))
                    angles.betas.copy_(torch.remainder(angles.betas,  np.pi))
                    angles.gammas.copy_(torch.remainder(angles.gammas, 2 * np.pi))
    angles.eval()
    return alpha, beta, gamma

def convert_pc_to_grid(pc, lmax):
    device = pc.device
    B,N,C = pc.shape

    # 计算经纬度网格的大小
    nlat = 2*lmax +1
    nlon = 2*lmax +1
    ngrid = nlon * nlat

    # 计算经纬度网格
    grid_lon = torch.linspace(0, 2 * torch.pi, nlon, device=device)
    grid_lat = torch.linspace(-torch.pi / 2, torch.pi / 2, nlat, device=device)

    # 网格的经纬度矩阵
    grid_lon, grid_lat = torch.meshgrid(grid_lon, grid_lat, indexing='xy')
    grid_lon = grid_lon.flatten().unsqueeze(0)
    grid_lat = grid_lat.flatten().unsqueeze(0)

    origin = torch.mean(pc,1,keepdim=True)  # the center of the unit sphere
    pc -= origin  # for looking from the perspective of the origin

    # 点云的 (r, lat, lon)
    pc_r = torch.norm(pc, dim=2, keepdim=True)  # 计算半径
    pc_lat = torch.arctan2(pc[:, :, 2], torch.norm(pc[:, :, :2], dim=2))
    pc_lon = torch.atan2(pc[:, :, 1], pc[:, :, 0])  # 经度

    # 扁平化纬度、经度，并广播至 (B, N, ngrid) 的形状
    pc_lat = pc_lat.view(B, N, 1).expand(-1, -1, ngrid)
    pc_lon = pc_lon.view(B, N, 1).expand(-1, -1, ngrid)

    dist = -torch.cos(grid_lat) * torch.cos(pc_lat) * torch.cos(grid_lon - pc_lon) + torch.sin(grid_lat) * torch.sin(pc_lat)

    # 找到最近的网格点
    argmin = torch.argmin(dist, dim=1)  # 找到纬度上的最小值
    grid_r = pc_r[torch.arange(B)[:, None], argmin, :].view(B, nlat, nlon)

    # 找到经度上的最小值，生成标志矩阵
    argmin_lon = torch.argmin(dist, dim=2)
    flag = torch.zeros((B, ngrid), dtype=torch.bool, device=device)
    flag[torch.arange(B)[:, None], argmin_lon] = True  # 标记有效的网格点

    return grid_r, flag, origin

def convert_grid_to_pc(grid, flag, origin,lmax,num_point):
    """ Function for reconstructing a point cloud from its projection onto the unit sphere. """
    device = grid.device
    B = grid.shape[0]

    nlat = 2 * lmax + 1
    nlon = 2 * lmax + 1

    # 计算经纬度网格
    lon = torch.linspace(0, 2 * torch.pi, nlon, device=device)
    lat = torch.linspace(-torch.pi / 2, torch.pi / 2, nlat, device=device)

    lon, lat = torch.meshgrid(lon, lat, indexing='xy')

    z = torch.sin(lat) * grid
    t = torch.cos(lat) * grid
    x = t * torch.cos(lon)
    y = t * torch.sin(lon)

    pc = torch.stack([x, y, -z], dim=-1)
    pc_flat = pc.view(B, -1, 3)
    valid_points = [pc_flat[i, flag[i]] for i in range(B)]
    pc_all = torch.stack([duplicate_randomly(p, num_point) for p in valid_points], dim=0)
    pc_all += origin
    return pc_all


def patch_analysis(points, num_group, group_size, lmax):
    """封装了从点云到局部SHT系数的全过程"""
    B, N, _ = points.shape
    device = points.device

    # 1. 分块
    neighborhood, centers = group_divider(points, num_group, group_size)

    # 2. 展平，为SHT做准备
    patches_flat = neighborhood.reshape(B * num_group, group_size, 3)

    # 3. 投影到网格
    grid_flat, flags, origins = convert_pc_to_grid(patches_flat, lmax)

    # 4. SHT
    nlat, nlon = grid_flat.shape[-2:]
    sht = ths.RealSHT(nlat, nlon, grid="equiangular", lmax=lmax).to(device)
    coeffs = sht(grid_flat)

    # 5. 恢复维度
    # _, L, M = coeffs_flat.shape
    # coeffs = coeffs_flat.view(B, num_group, *coeffs_flat.shape[1:])

    # 将 [B*G, nlat*nlon] -> [B, G, nlat*nlon]
    # flags = flags_flat.view(B, num_group, -1)
    #
    # # 将 [B*G, 1, 3] -> [B, G, 1, 3]
    # origins = origins_flat.view(B, num_group, 1, 3)

    return coeffs, grid_flat, centers, flags, origins


def patch_synthesis(coeffs, grid, centers, flags, origins, lmax, num_group, group_size):
    """封装了从局部SHT系数重建点云patch的全过程"""
    B, G, L, M = coeffs.shape
    coeffs = coeffs.reshape(B * G, L, M)
    device = coeffs.device

    nlat, nlon = grid.shape[-2:]

    isht = ths.InverseRealSHT(nlat, nlon, grid="equiangular", lmax=lmax).to(device)
    grid_reconstructed = isht(coeffs)

    # 4. 逆投影回点云
    pc_reconstructed = convert_grid_to_pc(grid_reconstructed, flags, origins, lmax, group_size)  # [B*G, num_point_per_patch, 3]
    pc_reconstructed = pc_reconstructed.view(B, num_group, group_size, 3)
    # 5. 恢复全局坐标
    pc_reconstructed = pc_reconstructed + centers.unsqueeze(2)  # [B, G, num_point_per_patch, 3]

    return pc_reconstructed

def batch_patch_spherical_recon(neighborhood, center, lmax, num_point_per_patch):
    """
    neighborhood: [B, G, K, 3]  # patch内点，已中心化
    center: [B, G, 3]           # patch中心
    返回: patch重建点云 [B, G, num_point_per_patch, 3]
    """
    B, G, K, _ = neighborhood.shape
    device = neighborhood.device

    # 1. 合并 batch 和 patch 维度
    patches_flat = neighborhood.reshape(B * G, K, 3)  # [B*G, K, 3]
    origins_flat = center.reshape(B * G, 3)           # [B*G, 3]

    # 2. 投影到球面网格
    grid, flag, origin = convert_pc_to_grid(patches_flat, lmax)  # [B*G, nlat, nlon], [B*G, nlat*nlon], [B*G, 1, 3]

    # 3. SHT与逆SHT
    nlat, nlon = grid.shape[-2:]
    sht = ths.RealSHT(nlat, nlon, grid="equiangular", lmax=lmax).to(device).float()
    isht = ths.InverseRealSHT(nlat, nlon, grid="equiangular", lmax=lmax).to(device).float()
    coffes = sht(grid)
    grid_reconstructed = isht(coffes)

    # 4. 逆投影回点云
    pc_reconstructed = convert_grid_to_pc(grid_reconstructed, flag, origin, lmax, num_point_per_patch)  # [B*G, num_point_per_patch, 3]
    pc_reconstructed = pc_reconstructed.view(B, G, num_point_per_patch, 3)
    # 5. 恢复全局坐标
    pc_reconstructed = pc_reconstructed + center.unsqueeze(2)  # [B, G, num_point_per_patch, 3]
    return pc_reconstructed

def fps(data, number):
    '''
        data B N 3
        number int
    '''
    fps_idx = pointnet2_utils.furthest_point_sample(data, number)
    fps_data = pointnet2_utils.gather_operation(data.transpose(1, 2).contiguous(), fps_idx).transpose(1,2).contiguous()
    return fps_data

def group_divider(xyz, num_group, group_size):
    '''
        input: B N 3
        ---------------------------
        output: B G M 3
        center : B G 3
    '''
    knn = KNN(k=group_size, transpose_mode=True)
    batch_size, num_points, _ = xyz.shape
    # fps the centers out
    center = fps(xyz, num_group)  # B G 3
    # knn to get the neighborhood
    _, idx = knn(xyz, center)  # B G M
    assert idx.size(1) == num_group
    assert idx.size(2) == group_size
    idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)
    neighborhood = xyz.view(batch_size * num_points, -1)[idx, :]
    neighborhood = neighborhood.view(batch_size, num_group, group_size, 3).contiguous()
    # B G K 3
    # normalize
    neighborhood = neighborhood - center.unsqueeze(2)  # B,G,K,3  -   B,G,1,3
    return neighborhood, center

def patch_spherical_reconstruction(points, num_group=16, group_size=128, lmax=50, num_point=1024):
    """
    points: [B, N, 3]
    返回: 重建点云 [B, num_point, 3]
    """
    # 1. 分patch
    neighborhood, center = group_divider(points, num_group, group_size)
    # 2. patch级球面投影与重建
    pc_recon = batch_patch_spherical_recon(neighborhood, center, lmax, group_size)
    # 3. 融合所有patch点，随机采样num_point个点
    B, G, K, _ = pc_recon.shape
    pc_all = pc_recon.reshape(B, G * K, 3)
    idx = torch.randint(0, G * K, (B, num_point), device=pc_all.device)
    idx_expand = idx.unsqueeze(-1).expand(-1, -1, 3)
    pc_sampled = torch.gather(pc_all, 1, idx_expand)
    return pc_sampled  # [B, num_point, 3]

def duplicate_randomly(pc, size):
    """Adjust point cloud to desired size by random sampling or duplication."""
    current_size = pc.shape[0]

    if current_size == 0:
        return torch.zeros((size, 3), device=pc.device)

    if current_size >= size:
        indices = torch.randperm(current_size, device=pc.device)[:size]
        return pc[indices]

    num_duplicates = size - current_size
    indices = torch.randint(0, current_size, (num_duplicates,), device=pc.device)
    return torch.cat([pc, pc[indices]], dim=0)

import open3d as o3d
def save_ply(tensor, path):
    points = tensor.cpu().numpy()
    point_cloud = o3d.geometry.PointCloud()
    # 将 NumPy 数组转换为 Open3D 点云格式
    point_cloud.points = o3d.utility.Vector3dVector(points)
    # 保存为 PLY 文件
    o3d.io.write_point_cloud(path, point_cloud)

def psmix_patch_emd(points_a, points_b, alpha, beta, gamma, lmax, cfg, device):
    B, N, _ = points_a.shape
    device = points_a.device
    num_group = 8
    group_size = 256
    # 1. 分析
    coeffs_a, grid, centers_a, flags_a, origins_a = patch_analysis(points_a, num_group, group_size, lmax)
    coeffs_b, _, centers_b, flags_b, origins_b = patch_analysis(points_b, num_group, group_size, lmax)

    # emd_target_size = 1024
    # padding_size = emd_target_size - num_group
    #
    # padding_coords = torch.tensor([[[1e9, 1e9, 1e9]]], device=device, dtype=torch.float)
    # padding_tensor = padding_coords.expand(B, padding_size, 3)
    #
    # # 创建一个填充张量。一个安全的方式是复制最后一个中心点
    # centers_a_padded = torch.cat([centers_a, padding_tensor], dim=1)
    # centers_b_padded = torch.cat([centers_b, padding_tensor], dim=1)
    #
    # # 2. EMD匹配
    # remd = emd.emdModule()
    # _, match_indices_padded = remd(centers_b_padded, centers_a_padded, 0.005, 50)
    # match_indices = match_indices_padded[:, :num_group].long()
    #
    # # 3. 对齐B的patches
    # def align_data(data, indices):
    #     idx_expand = indices.view(B, num_group, *([1] * (data.dim() - 2))).expand_as(data)
    #     return torch.gather(data, 1, idx_expand)
    #
    # coeffs_b_aligned = align_data(coeffs_b, match_indices)

    coeffs_full_b = expand_coeffs_to_full_optimized(coeffs_b)
    coeffs_full_b_rot = rotate_complex_sh_coefficients(coeffs_full_b, alpha, beta, gamma, device)
    coeffs_b_rot = extract_positive_m_coeffs(coeffs_full_b_rot)

    _, L, M = coeffs_b_rot.shape

    coeffs_a_reshaped = coeffs_a.reshape(B, num_group, L, M)
    coeffs_b_reshaped = coeffs_b_rot.reshape(B, num_group, L, M)

    coeffs_mix, w_a, w_b = stratified_sh_mixup_for_patches(coeffs_a_reshaped, coeffs_b_reshaped, cfg.AUG.TAO)

    # 5. 合成
    mixed_patches = patch_synthesis(coeffs_mix, grid, centers_a, flags_a, origins_a, lmax, num_group, group_size)

    # 6. 融合与采样
    pc_all = mixed_patches.reshape(B, num_group * group_size, 3)
    pc_mix = fps(pc_all, N)
    return pc_mix, w_a, w_b

def random_euler_angles(axis=None):
    alpha, beta, gamma = 0, 0 ,0
    # 随机选择旋转轴（若未指定）
    if axis is None:
        axis_idx = torch.randint(0, 4, (1,)).item()
        axis = ["x", "y", "z", "0"][axis_idx]

    if axis == "0":
        return alpha, beta, gamma

    if axis == "x":
        alpha = np.random.rand(1) * 2 * np.pi
    elif axis == "y":
        beta = np.random.rand(1) * np.pi
    elif axis == "z":
        gamma = np.random.rand(1) * 2 * np.pi

    return alpha, beta, gamma

def stratified_sh_mixup(coffes_a, coffes_b, l_threshold=2, alpha=1.0):
    device = coffes_a.device
    B, L, M = coffes_a.shape

    l_indices = torch.arange(L, device=device).float()  # [L]

    lambda_l = torch.sigmoid(alpha * (l_indices - l_threshold))  # [L]
    b = lambda_l[:l_threshold].mean()
    a = lambda_l[l_threshold:].mean()
    lambda_l = lambda_l.view(1, L, 1).expand(B, -1, M)  # [B, L, M]

    coffes_mix = lambda_l * coffes_a + (1 - lambda_l) * coffes_b
    return coffes_mix, a, b

def stratified_sh_mixup_for_patches(coffes_a, coffes_b, l_threshold=2, alpha=1.0):
    device = coffes_a.device
    B, G, L, M = coffes_a.shape

    l_indices = torch.arange(L, device=device).float()  # [L]

    lambda_l = torch.sigmoid(alpha * (l_indices - l_threshold))  # [L]
    b = lambda_l[:l_threshold].mean()
    a = lambda_l[l_threshold:].mean()

    lambda_l = lambda_l.view(1, 1, L, 1)
    coffes_mix = lambda_l * coffes_a + (1 - lambda_l) * coffes_b
    return coffes_mix, a, b

def expand_coeffs_to_full_optimized(coeffs):
    B, lmax, mmax = coeffs.shape
    full_coeffs = torch.zeros((B, lmax, 2 * lmax + 1), dtype=coeffs.dtype, device=coeffs.device)
    full_coeffs[:, :, lmax:] = coeffs

    m_indices = torch.arange(1, lmax + 1, device=coeffs.device)
    signs = (-1) ** m_indices

    signs = signs.view(1, 1, -1)  # 形状变为(1, 1, lmax)
    neg_m_coeffs = torch.conj(coeffs[:, :, 1:lmax + 1]) * signs

    full_coeffs[:, :, :lmax] = torch.flip(neg_m_coeffs, dims=[-1])

    return full_coeffs

def extract_positive_m_coeffs(full_coeffs):
    B, lmax, full_mmax = full_coeffs.shape
    center_idx = lmax
    pos_coeffs = full_coeffs[:, :, center_idx:]
    return pos_coeffs.cuda()


def compute_wigner_d_matrix(l, D, wigner):
    size = 2 * l + 1
    d_matrix = np.zeros((size, size), dtype=complex)

    for mp in range(-l, l + 1):
        for m in range(-l, l + 1):
            index = wigner.Dindex(l, mp, m)
            d_matrix[mp + l, m + l] = D[index]

    return d_matrix


def rotate_complex_sh_coefficients(coeffs, alpha, beta, gamma, device):
    batch_size, lmax, _ = coeffs.shape
    dtype = coeffs.dtype
    rotated_coeffs = coeffs.clone()

    # D_all = wigner.d(quaternion)

    for l in range(lmax):
        D = wigner_D_matrix(l, alpha, beta, gamma, device, field='complex')
        # D = compute_wigner_d_matrix(l, D_all, wigner)
        # D = torch.tensor(D, dtype=dtype).to(device)
        D = D.to(dtype=torch.complex64, device=device)

        m_start = lmax - l
        m_count = 2 * l + 1

        current_coeffs = coeffs[:, l, m_start:m_start + m_count]
        D_tensor_expanded = D.unsqueeze(0)
        l_coeffs_reshaped = current_coeffs.unsqueeze(-1)

        rotated_l_coeffs = torch.bmm(
            D_tensor_expanded.expand(batch_size, -1, -1),
            l_coeffs_reshaped
        )
        rotated_coeffs[:, l, m_start:m_start + m_count] = rotated_l_coeffs.squeeze(-1)

    return rotated_coeffs


