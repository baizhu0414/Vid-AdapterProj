import torch
import numpy as np
import os
import logging
from utils.reranking import re_ranking


def euclidean_distance(qf, gf):
    m = qf.shape[0]
    n = gf.shape[0]
    dist_mat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + \
               torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    # 修复：使用PyTorch新的addmm_参数格式（消除弃用警告）
    dist_mat.addmm_(qf, gf.t(), beta=1, alpha=-2)
    return dist_mat.cpu().numpy()

def cosine_similarity(qf, gf):
    epsilon = 0.00001
    dist_mat = qf.mm(gf.t())
    qf_norm = torch.norm(qf, p=2, dim=1, keepdim=True)  # mx1
    gf_norm = torch.norm(gf, p=2, dim=1, keepdim=True)  # nx1
    qg_normdot = qf_norm.mm(gf_norm.t())

    dist_mat = dist_mat.mul(1 / qg_normdot).cpu().numpy()
    dist_mat = np.clip(dist_mat, -1 + epsilon, 1 - epsilon)
    dist_mat = np.arccos(dist_mat)
    return dist_mat

# 新增：字符串PID转整数映射的工具函数
def map_str_pid_to_int(pids, pid2int=None):
    """Map string pids to integer ids with a shared mapping when provided."""
    pids_np = np.asarray(pids).astype(str)
    if pid2int is None:
        unique_pids = np.unique(pids_np)
        pid2int = {pid: idx for idx, pid in enumerate(unique_pids)}
    pids_int = np.array([pid2int[pid] for pid in pids_np], dtype=np.int64)
    return pids_int, pid2int

def eval_func(distmat, q_pids, g_pids, q_camids=None, g_camids=None, max_rank=50, use_cam_filter=False):
    """
    新增参数：
    - use_cam_filter: 是否使用camera过滤，默认False（适合无camera信息的情况）
    - q_camids/g_camids: 设为可选参数，避免必须传入
    """
    num_q, num_g = distmat.shape
    logger = logging.getLogger("transreid.eval")
    
    # Use one shared mapping for query and gallery to avoid id mismatch.
    all_pid_str = np.concatenate([np.asarray(q_pids).astype(str), np.asarray(g_pids).astype(str)])
    _, pid2int = map_str_pid_to_int(all_pid_str)
    q_pids_int, _ = map_str_pid_to_int(q_pids, pid2int)
    g_pids_int, _ = map_str_pid_to_int(g_pids, pid2int)
    
    logger.info(f"=== 评估配置 ===")
    logger.info(f"Query总数: {num_q}, Gallery总数: {num_g}")
    logger.info(f"使用Camera过滤: {use_cam_filter}")
    logger.info(f"Query与Gallery重叠ID数: {len(set(q_pids_int) & set(g_pids_int))}")

    if num_g < max_rank:
        max_rank = num_g
        logger.warning(f"Gallery样本数过少: {num_g}")
    
    indices = np.argsort(distmat, axis=1)
    # 使用映射后的整数ID进行匹配
    matches = (g_pids_int[indices] == q_pids_int[:, np.newaxis]).astype(np.int32)
    
    all_cmc = []
    all_AP = []
    num_valid_q = 0.0
    
    for q_idx in range(num_q):
        q_pid = q_pids_int[q_idx]
        order = indices[q_idx]
        
        # 关键修改：根据use_cam_filter决定是否过滤
        if use_cam_filter and q_camids is not None and g_camids is not None:
            # 只有明确启用camera过滤时才执行
            q_camid = np.asarray(q_camids, dtype=np.int64)[q_idx]
            g_camids_np = np.asarray(g_camids, dtype=np.int64)
            remove = (g_pids_int[order] == q_pid) & (g_camids_np[order] == q_camid)
        else:
            # 无camera信息时：不过滤任何样本
            remove = np.zeros(len(order), dtype=bool)
        
        keep = ~remove
        orig_cmc = matches[q_idx][keep]
        
        if orig_cmc.sum() == 0:
            # 打印原始字符串ID，方便调试
            orig_q_pid = q_pids[q_idx]
            logger.warning(f"Query {q_idx} (原始ID:{orig_q_pid}, 映射ID:{q_pid}) 在Gallery中无匹配")
            continue

        num_valid_q += 1.0
        
        # 计算CMC
        cmc = orig_cmc.cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])
        
        # 计算AP
        num_rel = orig_cmc.sum()
        tmp_cmc = orig_cmc.cumsum()
        y = np.arange(1, tmp_cmc.shape[0] + 1, dtype=np.float32)
        tmp_cmc = tmp_cmc / y
        tmp_cmc = tmp_cmc * orig_cmc
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)
    
    if num_valid_q <= 0:
        logger.error(f"所有Query在Gallery中都无匹配！")
        return np.zeros(max_rank), 0.0
    
    all_cmc = np.asarray(all_cmc, dtype=np.float32).sum(0) / num_valid_q
    mAP = np.mean(all_AP)
    
    logger.info(f"有效Query数: {num_valid_q}, mAP: {mAP:.4f}, Rank-1: {all_cmc[0]:.4f}")
    return all_cmc, mAP


class R1_mAP_eval():
    def __init__(self, num_query, max_rank=50, feat_norm=True, reranking=False, use_cam_filter=False):
        """
        新增参数：
        - use_cam_filter: 是否使用camera过滤，默认False
        """
        super(R1_mAP_eval, self).__init__()
        self.num_query = num_query
        self.max_rank = max_rank
        self.feat_norm = feat_norm
        self.reranking = reranking
        self.use_cam_filter = use_cam_filter  # 保存配置

    def reset(self):
        self.feats = []
        self.pids = []
        self.camids = []  # 保留但不强制使用

    def update(self, output):
        # 兼容：output可以是(feat, pid)或(feat, pid, camid)
        if len(output) == 2:
            feat, pid = output
            camid = 0  # 无camid时填0但不使用
        else:
            feat, pid, camid = output
        self.feats.append(feat.cpu())

        # Collate_fn returns tuple/list for batched pid/camid. Handle all common container types.
        def _to_list(x):
            if isinstance(x, (list, tuple)):
                return list(x)
            if isinstance(x, np.ndarray):
                return x.tolist()
            if torch.is_tensor(x):
                return x.detach().cpu().tolist()
            return [x]

        self.pids.extend(_to_list(pid))
        self.camids.extend(_to_list(camid))

    def compute(self):
        feats = torch.cat(self.feats, dim=0)
        logger = logging.getLogger("transreid.eval")
        
        # 验证num_query
        if self.num_query <= 0 or self.num_query >= len(self.pids):
            logger.error(f"num_query配置错误！配置值: {self.num_query}, 总样本数: {len(self.pids)}")
            return np.zeros(self.max_rank), 0.0, None, [], [], None, None
        
        if self.feat_norm:
            logger.info("The test feature is normalized")
            feats = torch.nn.functional.normalize(feats, dim=1, p=2)
        
        # 分割Query/Gallery
        qf = feats[:self.num_query]
        q_pids = self.pids[:self.num_query]  # 保留原始字符串
        q_camids = self.camids[:self.num_query] if self.use_cam_filter else None
        
        gf = feats[self.num_query:]
        g_pids = self.pids[self.num_query:]  # 保留原始字符串
        g_camids = self.camids[self.num_query:] if self.use_cam_filter else None
        
        logger.info(f"Query: {len(q_pids)}个样本, Gallery: {len(g_pids)}个样本")
        
        # 计算距离矩阵
        if self.reranking:
            logger.info('=> Enter reranking')
            distmat = re_ranking(qf, gf, k1=50, k2=15, lambda_value=0.3)
        else:
            logger.info('=> Computing DistMat with euclidean_distance')
            distmat = euclidean_distance(qf, gf)
        
        # 调用修改后的eval_func，传入use_cam_filter参数
        cmc, mAP = eval_func(
            distmat, q_pids, g_pids, q_camids, g_camids, 
            max_rank=self.max_rank, use_cam_filter=self.use_cam_filter
        )
        
        return cmc, mAP, distmat, self.pids, self.camids, qf, gf