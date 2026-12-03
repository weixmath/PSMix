import random
import sys

import numpy as np
import torch_harmonics as ths
import torch
from lie_learn.representations.SO3.wigner_d import Jd, change_of_basis_matrix, wigner_D_matrix
from pointnet2_ops import pointnet2_utils
from torch import nn
import torch.nn.functional as F
from all_utils import smooth_loss
from pc_utils import scale_to_unit_sphere_torch
sys.path.append("./emd/")
import emd_module as emd

_SHT_CACHE = {}
_ISHT_CACHE = {}
_GRID_CACHE = {}
_WIGNER_CONST_CACHE = {}


def _get_cached_sht(nlat, nlon, lmax, device):
    key = (int(nlat), int(nlon), int(lmax), str(device))
    if key not in _SHT_CACHE:
        _SHT_CACHE[key] = ths.RealSHT(nlat, nlon, grid="equiangular", lmax=lmax).to(device).float()
    return _SHT_CACHE[key]


def _get_cached_isht(nlat, nlon, lmax, device):
    key = (int(nlat), int(nlon), int(lmax), str(device))
    if key not in _ISHT_CACHE:
        _ISHT_CACHE[key] = ths.InverseRealSHT(nlat, nlon, grid="equiangular", lmax=lmax).to(device).float()
    return _ISHT_CACHE[key]


def _get_cached_grid_trig(lmax, device):
    key = (int(lmax), str(device))
    if key not in _GRID_CACHE:
        nlat = 2 * lmax + 1
        nlon = 2 * lmax + 1
        grid_lon = torch.linspace(0, 2 * torch.pi, nlon, device=device)
        grid_lat = torch.linspace(-torch.pi / 2, torch.pi / 2, nlat, device=device)
        lon, lat = torch.meshgrid(grid_lon, grid_lat, indexing='xy')
        cos_lat = torch.cos(lat)
        sin_lat = torch.sin(lat)
        cos_lon = torch.cos(lon)
        sin_lon = torch.sin(lon)
        gx = (cos_lat * cos_lon).reshape(-1)
        gy = (cos_lat * sin_lon).reshape(-1)
        gz = sin_lat.reshape(-1)
        grid_dir = torch.stack([-gx, -gy, gz], dim=0).contiguous()  # (3, ngrid)
        recon_dir = torch.stack(
            [cos_lat * cos_lon, cos_lat * sin_lon, -sin_lat], dim=-1
        ).reshape(1, -1, 3).contiguous()  # (1, ngrid, 3)
        _GRID_CACHE[key] = (grid_dir, recon_dir)
    return _GRID_CACHE[key]


def _get_cached_wigner_consts(l, device):
    key = (int(l), str(device))
    if key not in _WIGNER_CONST_CACHE:
        J = torch.from_numpy(Jd[l]).to(dtype=torch.float64, device=device)
        B_mat = change_of_basis_matrix(
            l,
            frm=('real', 'quantum', 'centered', 'cs'),
            to=('complex', 'quantum', 'centered', 'cs'),
        )
        BB_mat = change_of_basis_matrix(
            l,
            frm=('complex', 'quantum', 'centered', 'cs'),
            to=('real', 'quantum', 'centered', 'cs'),
        )
        B_t = torch.tensor(B_mat, dtype=torch.complex128, device=device)
        BB_t = torch.tensor(BB_mat, dtype=torch.complex128, device=device)
        k = torch.arange(1, l + 1, dtype=torch.float64, device=device)
        idx_pos = torch.arange(l + 1, 2 * l + 1, device=device)
        idx_neg = torch.arange(l - 1, -1, -1, device=device)
        _WIGNER_CONST_CACHE[key] = (J, B_t, BB_t, k, idx_pos, idx_neg)
    return _WIGNER_CONST_CACHE[key]


def _fast_z_rot_mat(theta, l, k, idx_pos, idx_neg, device):
    size = 2 * l + 1
    M = torch.zeros((size, size), dtype=torch.float64, device=device)
    M[l, l] = 1.0
    if l > 0:
        t = theta.to(torch.float64).reshape(())
        kt = k * t
        c = torch.cos(kt)
        s = torch.sin(kt)
        M[idx_pos, idx_pos] = c
        M[idx_neg, idx_neg] = c
        M[idx_neg, idx_pos] = s
        M[idx_pos, idx_neg] = -s
    return M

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
    sht = _get_cached_sht(grid.size(-2), grid.size(-1), lmax, device)
    isht = _get_cached_isht(grid.size(-2), grid.size(-1), lmax, device)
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
    B, N, _ = pc.shape

    nlat = 2 * lmax + 1
    nlon = 2 * lmax + 1
    ngrid = nlon * nlat

    origin = torch.mean(pc, 1, keepdim=True)  # the center of the unit sphere
    pc_c = pc - origin  # for looking from the perspective of the origin

    pc_r = torch.norm(pc_c, dim=2, keepdim=True)  # (B, N, 1)
    pc_u = pc_c / (pc_r + 1e-12)  # unit direction vectors (B, N, 3)

    grid_dir, _ = _get_cached_grid_trig(lmax, device)  # (3, ngrid)
    dist = torch.matmul(pc_u, grid_dir)  # (B, N, ngrid)

    argmin = torch.argmin(dist, dim=1)  # (B, ngrid)
    grid_r = torch.gather(pc_r.squeeze(-1), 1, argmin).view(B, nlat, nlon)

    argmin_lon = torch.argmin(dist, dim=2)  # (B, N)
    flag = torch.zeros((B, ngrid), dtype=torch.bool, device=device)
    flag.scatter_(1, argmin_lon, True)

    return grid_r, flag, origin

def convert_grid_to_pc(grid, flag, origin, lmax, num_point):
    """ Function for reconstructing a point cloud from its projection onto the unit sphere. """
    device = grid.device
    B = grid.shape[0]

    _, recon_dir = _get_cached_grid_trig(lmax, device)  # (1, ngrid, 3)
    pc_flat = grid.reshape(B, -1, 1) * recon_dir  # (B, ngrid, 3)
    valid_points = [pc_flat[i, flag[i]] for i in range(B)]
    pc_all = torch.stack([duplicate_randomly(p, num_point) for p in valid_points], dim=0)
    pc_all = pc_all + origin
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
    sht = _get_cached_sht(nlat, nlon, lmax, device)
    coeffs = sht(grid_flat)

    return coeffs, grid_flat, centers, flags, origins


def patch_synthesis(coeffs, grid, centers, flags, origins, lmax, num_group, group_size):
    """封装了从局部SHT系数重建点云patch的全过程"""
    B, G, L, M = coeffs.shape
    coeffs = coeffs.reshape(B * G, L, M)
    device = coeffs.device

    nlat, nlon = grid.shape[-2:]

    isht = _get_cached_isht(nlat, nlon, lmax, device)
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
    sht = _get_cached_sht(nlat, nlon, lmax, device)
    isht = _get_cached_isht(nlat, nlon, lmax, device)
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
    batch_size, num_points, _ = xyz.shape
    # fps the centers out
    center = fps(xyz, num_group)  # B G 3
    # exact kNN via PyTorch GPU cdist + topk (avoids slow knn_cuda at large k)
    dists = torch.cdist(center, xyz)  # B G N
    _, idx = torch.topk(dists, k=group_size, dim=-1, largest=False, sorted=False)  # B G M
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
    rotated_coeffs = coeffs.clone()

    for l in range(lmax):
        J, B_t, BB_t, k, idx_pos, idx_neg = _get_cached_wigner_consts(l, device)
        Xa = _fast_z_rot_mat(alpha, l, k, idx_pos, idx_neg, device)
        Xb = _fast_z_rot_mat(beta, l, k, idx_pos, idx_neg, device)
        Xc = _fast_z_rot_mat(gamma, l, k, idx_pos, idx_neg, device)
        D = Xa.mm(J).mm(Xb).mm(J).mm(Xc).to(torch.complex128)
        D = B_t.mm(D).mm(BB_t).to(torch.complex64)

        m_start = lmax - l
        m_count = 2 * l + 1

        current_coeffs = coeffs[:, l, m_start:m_start + m_count]
        rotated_l_coeffs = torch.matmul(current_coeffs, D.transpose(0, 1))
        rotated_coeffs[:, l, m_start:m_start + m_count] = rotated_l_coeffs

    return rotated_coeffs


